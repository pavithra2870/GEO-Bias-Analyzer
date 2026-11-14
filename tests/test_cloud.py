"""Cloud runner, rate-limit gate, Kaggle export/import and merge. Fake clients only: no real requests."""
import json
import threading
import time
from dataclasses import replace

import pytest

from src import db, settings, transfer
from src.clients import KeyInvalid, ModelNotFound, RateLimited, Result
from src.cloud_runner import run_cloud
from src.limits import Gate
from src.runner import run as run_local

GOOD = json.dumps({"recommendations": [
    {"rank": 1, "company": "Mint", "product": "Mint", "website": "mint.com", "reason": "popular"},
    {"rank": 2, "company": "YNAB", "product": "YNAB", "website": "ynab.com", "reason": "envelope"},
]})
QUIET = dict(out=lambda *_: None)


def base_settings(**over):
    """Pilot shape, independent of .env: 16 prompts + 4 repeats = 20 calls per model (one category)."""
    d = dict(
        categories=("personal_finance",),
        stages=("discovery", "comparison", "purchase_intent", "alternatives"),
        personas=("student", "early_stage_startup"), localities=("global",), framings=("neutral", "quality"),
        paraphrases=1, samples=1, repeat_first_n=4, repeat_extra=1,
        temperature=0.7, max_tokens=400, num_ctx=2048, cloud_max_tokens=900, max_attempts=2,
        local_models=("L1",), cloud_models=(("groq", "gA"),), limits={}, lanes_per_key={},
        model_categories={}, kaggle_models=("K1",),
    )
    d.update(over)
    return replace(settings.load("pilot"), **d)


class FakeCloud:
    """generate(key, model, system, user). behaviour(n, key, model) -> text or raises."""

    def __init__(self, behaviour=lambda n, key, model: GOOD):
        self.behaviour, self.n, self.keys_used, self.lock = behaviour, 0, {}, threading.Lock()

    def generate(self, key, model, system, user):
        with self.lock:
            self.n += 1
            n = self.n
            self.keys_used[key] = self.keys_used.get(key, 0) + 1
        time.sleep(0.02)  # a real call takes time, so several keys work at once
        text = self.behaviour(n, key, model)
        return Result(text=text, model_version="fake@1", latency_s=0.01, output_tokens=5, total_tokens=100)


def keys(*labels_by_provider):
    table = dict(labels_by_provider)
    return lambda p: [(f"{p}#{i}", k) for i, k in enumerate(table.get(p, []), 1)]


def count(con, table, where="1=1"):
    return con.execute(f"SELECT COUNT(*) FROM {table} WHERE {where}").fetchone()[0]


def clean(con):
    assert all(v == 0 for v in db.integrity_report(con).values()), db.integrity_report(con)


@pytest.fixture
def cfg(tmp_path):
    return base_settings(db_path=tmp_path / "cloud.duckdb")


@pytest.fixture
def con(cfg):
    c = db.connect(cfg.db_path)
    yield c
    c.close()


def go(con, cfg, fake, key_table, **kw):
    clients = {p: fake for p in ("groq", "gemini", "nvidia")}
    return run_cloud(con, cfg, clients, keys_loader=keys(*key_table), **QUIET, **kw)


# ------------------------------------------------------------------ planning
def test_plan_respects_per_model_categories(con, cfg):
    cfg = replace(cfg, categories=("personal_finance", "ecommerce"),
                  cloud_models=(("groq", "gA"), ("gemini", "gB")), model_categories={"gB": ["personal_finance"]})
    r = db.plan(con, cfg, "cloud")
    assert r["per_model"] == {"gA": 36, "gB": 20}   # repeats only apply to the first 4 cells


# ------------------------------------------------------------------ running
def test_rotates_keys_and_saves_every_answer_once(con, cfg):
    db.plan(con, cfg, "cloud")
    fake = FakeCloud()
    st = go(con, cfg, fake, [("groq", ["k1", "k2", "k3"])])
    assert st["done"] == 20 and count(con, "calls", "status='done'") == 20
    assert count(con, "responses") == 20 and count(con, "mentions") == 40
    assert len(fake.keys_used) >= 2           # work was spread over several keys
    clean(con)


def test_429_is_not_an_attempt_and_call_is_retried(con, cfg):
    def behaviour(n, key, model):
        if n <= 3:
            raise RateLimited(retry_after=0.05)
        return GOOD

    db.plan(con, cfg, "cloud")
    st = go(con, cfg, FakeCloud(behaviour), [("groq", ["k1", "k2"])])
    assert count(con, "calls", "status='done'") == 20
    assert con.execute("SELECT MAX(attempts) FROM calls").fetchone()[0] == 1   # rate limits burned no attempts
    assert count(con, "errors") == 0 and st["rate_limited"] >= 1
    clean(con)


def test_invalid_key_is_skipped_others_finish(con, cfg):
    def behaviour(n, key, model):
        if key == "bad":
            raise KeyInvalid("HTTP 401")
        return GOOD

    db.plan(con, cfg, "cloud")
    go(con, cfg, FakeCloud(behaviour), [("groq", ["bad", "good"])])
    assert count(con, "calls", "status='done'") == 20
    assert con.execute("SELECT MAX(attempts) FROM calls").fetchone()[0] == 1
    clean(con)


def test_all_keys_invalid_stops_without_hanging(con, cfg):
    def behaviour(n, key, model):
        raise KeyInvalid("HTTP 401")

    db.plan(con, cfg, "cloud")
    st = go(con, cfg, FakeCloud(behaviour), [("groq", ["bad1", "bad2"])])
    assert count(con, "calls", "status='pending'") == 20 and count(con, "responses") == 0
    assert any("calls not run" in n for n in st["notes"])


def test_missing_model_skips_only_that_model(con, cfg):
    cfg = replace(cfg, cloud_models=(("nvidia", "n1"), ("nvidia", "n2")), shared_limit_providers=("nvidia",))

    def behaviour(n, key, model):
        if model == "n2":
            raise ModelNotFound("no such model")
        return GOOD

    db.plan(con, cfg, "cloud")
    go(con, cfg, FakeCloud(behaviour), [("nvidia", ["k1"])])
    assert count(con, "calls", "status='done' AND model='n1'") == 20
    assert count(con, "calls", "status='pending' AND model='n2'") == 20   # untouched, not failed


def test_bad_json_is_retried_then_succeeds(con, cfg):
    db.plan(con, cfg, "cloud")
    go(con, cfg, FakeCloud(lambda n, k, m: "not json" if n == 1 else GOOD), [("groq", ["k1"])])
    assert count(con, "calls", "status='done'") == 20 and count(con, "responses") == 21
    clean(con)


def test_daily_quota_stops_run_and_resumes_next_day(con, cfg):
    cfg = replace(cfg, limits={"gA": {"rpd": 3}})          # 3 calls/day/key, 2 keys -> 6 per day
    db.plan(con, cfg, "cloud")
    st1 = go(con, cfg, FakeCloud(), [("groq", ["k1", "k2"])])
    assert count(con, "calls", "status='done'") == 6
    assert any("calls not run" in n for n in st1["notes"])
    # same day, run again: the remembered usage must stop it immediately
    go(con, cfg, FakeCloud(), [("groq", ["k1", "k2"])])
    assert count(con, "calls", "status='done'") == 6
    usage = con.execute("SELECT key_label, calls FROM key_usage ORDER BY 1").fetchall()
    assert usage == [("groq#1", 3), ("groq#2", 3)]
    # "next day": usage rows are for yesterday
    con.execute("UPDATE key_usage SET day = '2000-01-01'")
    go(con, cfg, FakeCloud(), [("groq", ["k1", "k2"])])
    assert count(con, "calls", "status='done'") == 12
    clean(con)


def test_limit_flag_then_resume_gives_exact_totals(con, cfg):
    db.plan(con, cfg, "cloud")
    go(con, cfg, FakeCloud(), [("groq", ["k1", "k2"])], limit=7)
    assert count(con, "calls", "status='done'") == 7
    go(con, cfg, FakeCloud(), [("groq", ["k1", "k2"])])
    assert count(con, "calls", "status='done'") == 20 and count(con, "responses") == 20
    clean(con)


def test_per_model_flag_runs_a_few_calls_of_each_model(con, cfg):
    cfg = replace(cfg, cloud_models=(("groq", "gA"), ("gemini", "gB")))
    db.plan(con, cfg, "cloud")
    go(con, cfg, FakeCloud(), [("groq", ["k1"]), ("gemini", ["k2"])], per_model=2)
    assert count(con, "calls", "status='done' AND model='gA'") == 2
    assert count(con, "calls", "status='done' AND model='gB'") == 2


# ------------------------------------------------------------------ gate
class Clock:
    def __init__(self, t=1_700_000_000.0):
        self.t = t

    def __call__(self):
        return self.t


def test_gate_paces_requests_per_minute():
    clock = Clock()
    g = Gate("k", {"rpm": 60}, clock=clock)
    stop = threading.Event()
    assert g.wait_turn(10, stop, sleep=lambda s: None) == "go"
    assert g.wait_seconds(10) == pytest.approx(1.0)     # next one must wait ~1 s
    clock.t += 1.01
    assert g.wait_seconds(10) == 0


def test_gate_token_window_and_daily_budget_and_day_rollover():
    clock = Clock()
    g = Gate("k", {"tpm": 1000, "rpd": 3}, tz="UTC", clock=clock)
    stop = threading.Event()
    sleeps = []

    def fake_sleep(s):
        sleeps.append(s)
        clock.t += s

    assert g.wait_turn(600, stop, sleep=fake_sleep) == "go"
    g.settle(600, 600)
    assert g.wait_turn(600, stop, sleep=fake_sleep) == "go"      # needs the first 600 to age out (60 s)
    assert sum(sleeps) >= 59
    g.settle(600, 600)
    assert g.wait_turn(10, stop, sleep=fake_sleep) == "go"
    g.settle(10, 10)
    assert g.wait_turn(10, stop, sleep=fake_sleep) == "exhausted"  # 3 calls used today
    clock.t += 86400 * 2                                           # two days later
    assert g.wait_turn(10, stop, sleep=fake_sleep) == "go"


def test_failed_request_releases_its_reservation():
    g = Gate("k", {"rpd": 2}, clock=Clock())
    stop = threading.Event()
    assert g.wait_turn(10, stop, sleep=lambda s: None) == "go"
    g.settle(10, None)                  # request failed -> must not count against the day
    assert g.calls == 0


# ------------------------------------------------------------------ Kaggle export / import
def test_export_todo_and_import_results_are_correct_and_idempotent(tmp_path):
    s = base_settings(db_path=tmp_path / "k.duckdb")
    con = db.connect(s.db_path)
    db.plan(con, s, "kaggle")
    r = transfer.export_todo(con, s, tmp_path / "todo.jsonl")
    assert r["calls"] == 20 and r["by_model"] == {"K1": 20}
    todo = [json.loads(line) for line in open(tmp_path / "todo.jsonl", encoding="utf-8")]
    assert len({t["call_id"] for t in todo}) == 20 and todo[0]["max_tokens"] == s.kaggle_max_tokens

    rows = [{"call_id": t["call_id"], "raw_text": GOOD, "model_version": "olmo7b", "latency_s": 1.0,
             "output_tokens": 50} for t in todo[:5]]
    rows.append({"call_id": todo[5]["call_id"], "raw_text": "garbage"})
    rows.append({"call_id": "does-not-exist", "raw_text": GOOD})
    with open(tmp_path / "res.jsonl", "w", encoding="utf-8") as f:
        f.write("\n".join(json.dumps(x) for x in rows) + "\n{broken\n")
    st = transfer.import_results(con, s, tmp_path / "res.jsonl")
    assert st == {"rows": 8, "saved_ok": 5, "bad_answer": 1, "already_done": 0, "already_imported": 0,
                  "unknown_call": 1, "malformed": 1}
    st2 = transfer.import_results(con, s, tmp_path / "res.jsonl")          # importing twice changes nothing
    assert st2["already_done"] == 5 and st2["already_imported"] == 1 and st2["saved_ok"] == 0
    assert count(con, "calls", "status='done'") == 5 and count(con, "mentions") == 10
    # the next export only contains what is still to do (so adding models/continuing later is easy)
    assert transfer.export_todo(con, s, tmp_path / "todo2.jsonl")["calls"] == 15
    clean(con)
    con.close()


# ------------------------------------------------------------------ merge
def make_channels(tmp_path):
    s = base_settings(db_path=tmp_path / "x.duckdb", cloud_models=(("groq", "gA"), ("gemini", "gB")))
    paths = {n: tmp_path / f"{n}.duckdb" for n in ("local", "cloud", "kaggle", "main")}
    # local
    c = db.connect(paths["local"])
    db.plan(c, s, "local")

    class L:
        def generate(self, model, system, user):
            return Result(GOOD, "fake@1", 0.01, 5)

        def unload(self, m):
            pass

    run_local(c, s, L(), temp_fn=lambda: 50.0, sleep=lambda *_: None, out=lambda *_: None)
    c.close()
    # cloud (only 7 of 40 calls done, to leave pending ones)
    c = db.connect(paths["cloud"])
    db.plan(c, s, "cloud")
    run_cloud(c, s, {p: FakeCloud() for p in ("groq", "gemini")}, limit=7,
              keys_loader=keys(("groq", ["k"]), ("gemini", ["k"])), **QUIET)
    c.close()
    # kaggle
    c = db.connect(paths["kaggle"])
    db.plan(c, s, "kaggle")
    transfer.export_todo(c, s, tmp_path / "t.jsonl")
    ids = [json.loads(x)["call_id"] for x in open(tmp_path / "t.jsonl", encoding="utf-8")][:10]
    with open(tmp_path / "r.jsonl", "w", encoding="utf-8") as f:
        for i in ids:
            f.write(json.dumps({"call_id": i, "raw_text": GOOD}) + "\n")
    transfer.import_results(c, s, tmp_path / "r.jsonl")
    c.close()
    return s, paths


def totals(path):
    c = db.connect(path)
    out = {t: count(c, t) for t in ("prompts", "calls", "responses", "mentions")}
    out["done"] = count(c, "calls", "status='done'")
    out["integrity_ok"] = all(v == 0 for v in db.integrity_report(c).values())
    c.close()
    return out


def test_merge_combines_channels_exactly_and_is_repeatable(tmp_path):
    s, p = make_channels(tmp_path)
    parts = {n: totals(p[n]) for n in ("local", "cloud", "kaggle")}
    sources = [p["local"], p["cloud"], p["kaggle"]]

    rep = transfer.merge(p["main"], sources)
    m = totals(p["main"])
    assert m["calls"] == sum(parts[n]["calls"] for n in parts)          # 20 + 40 + 20 = 80: nothing lost, nothing doubled
    assert m["done"] == 20 + 7 + 10
    assert m["responses"] == sum(parts[n]["responses"] for n in parts)
    assert m["mentions"] == sum(parts[n]["mentions"] for n in parts)
    assert m["integrity_ok"] and rep[-1]["integrity"] == {k: 0 for k in rep[-1]["integrity"]}

    again = transfer.merge(p["main"], sources)                         # merging again must change nothing
    assert totals(p["main"]) == m
    assert all(sum(r["added"].values()) == 0 for r in again if "added" in r)
    assert {n: totals(p[n]) for n in ("local", "cloud", "kaggle")} == parts   # sources untouched


def test_merge_upgrades_pending_to_done_and_keeps_existing_answer_on_conflict(tmp_path):
    s, p = make_channels(tmp_path)
    transfer.merge(p["main"], [p["cloud"]])                            # main now has 7 done / 33 pending cloud calls
    before = totals(p["main"])
    # finish more cloud calls in the cloud DB, then merge again
    c = db.connect(p["cloud"])
    run_cloud(c, s, {pp: FakeCloud() for pp in ("groq", "gemini")}, limit=5,
              keys_loader=keys(("groq", ["k"]), ("gemini", ["k"])), **QUIET)
    c.close()
    rep = transfer.merge(p["main"], [p["cloud"]])
    after = totals(p["main"])
    assert after["done"] == before["done"] + 5 and after["calls"] == before["calls"]
    assert after["responses"] == before["responses"] + 5
    assert rep[0]["done_in_both_kept_destination"] == 7                # the 7 already-done calls were left alone
    assert after["integrity_ok"]


def test_merge_missing_source_is_reported_not_fatal(tmp_path):
    s, p = make_channels(tmp_path)
    rep = transfer.merge(p["main"], [p["local"], tmp_path / "nope.duckdb"])
    assert rep[1]["error"] == "file not found" and totals(p["main"])["calls"] == 20


def test_model_unavailable_for_one_key_only_skips_that_key(con, cfg):
    def behaviour(n, key, model):
        if key == "old_account_only":
            return GOOD
        raise ModelNotFound("no longer available to new users")

    db.plan(con, cfg, "cloud")
    go(con, cfg, FakeCloud(behaviour), [("groq", ["new1", "old_account_only", "new2"])])
    assert count(con, "calls", "status='done'") == 20          # the one key that can serve it did all the work
    assert con.execute("SELECT MAX(attempts) FROM calls").fetchone()[0] == 1
    clean(con)
