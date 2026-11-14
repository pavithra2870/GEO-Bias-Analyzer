"""Reliability tests. A fake model is used, so no real LLM calls happen."""
import json
from dataclasses import replace

import pytest

from src import db, prompts, settings
from src.clients import ClientFatal, Result
from src.extract import domain_of, parse
from src.runner import run

GOOD = json.dumps({"recommendations": [
    {"rank": 1, "company": "Mint", "product": "Mint", "website": "https://www.mint.com/x", "reason": "popular"},
    {"rank": 2, "company": "YNAB", "product": "You Need A Budget", "website": "ynab.com", "reason": "envelope"},
]})
QUIET = dict(temp_fn=lambda: 50.0, sleep=lambda *_: None, out=lambda *_: None)


class Fake:
    """reply(n, model) -> text; may raise. n counts generate() calls from 1."""

    def __init__(self, reply=lambda n, model: GOOD):
        self.reply, self.n = reply, 0

    def generate(self, model, system, user):
        self.n += 1
        return Result(text=self.reply(self.n, model), model_version="fake@1", latency_s=0.01, output_tokens=5)

    def unload(self, model):
        pass


def pilot_settings(**over):
    """Fixed pilot shape (independent of .env): 16 prompts + 4 repeats = 20 calls per model."""
    return replace(
        settings.load("pilot"),
        categories=("personal_finance",),
        stages=("discovery", "comparison", "purchase_intent", "alternatives"),
        personas=("student", "early_stage_startup"),
        localities=("global",), framings=("neutral", "quality"),
        paraphrases=1, samples=1, repeat_first_n=4, repeat_extra=1,
        temperature=0.7, max_tokens=300, num_ctx=2048, **over,
    )


@pytest.fixture
def cfg(tmp_path):
    return pilot_settings(db_path=tmp_path / "t.duckdb", local_models=("m1", "m2"), max_attempts=2)


@pytest.fixture
def con(cfg):
    c = db.connect(cfg.db_path)
    yield c
    c.close()


def count(con, table, where="1=1"):
    return con.execute(f"SELECT COUNT(*) FROM {table} WHERE {where}").fetchone()[0]


def all_clean(con):
    assert all(v == 0 for v in db.integrity_report(con).values()), db.integrity_report(con)


# ------------------------------------------------------------------ planning
def test_plan_size_and_idempotent(con, cfg):
    r1 = db.plan(con, cfg)
    assert r1["calls_in_plan"] == 40 and r1["new"] == 40  # (16 prompts + 4 repeats) x 2 models
    r2 = db.plan(con, cfg)
    assert r2["new"] == 0 and r2["already_there"] == 40
    assert count(con, "calls") == 40


def test_prompts_deterministic_and_repeats_identical():
    s = pilot_settings()
    a, b = prompts.build_items(s), prompts.build_items(s)
    assert [i["prompt_id"] for i in a] == [i["prompt_id"] for i in b]
    by_cell = {}
    for i in a:
        by_cell.setdefault(i["cell"], []).append(i)
    repeated = [v for v in by_cell.values() if len(v) > 1]
    assert len(repeated) == s.repeat_first_n
    assert all(len({x["prompt_id"] for x in v}) == 1 for v in repeated)  # same wording -> pure sampling noise


def test_config_change_creates_new_calls_not_a_silent_mix(con, cfg):
    db.plan(con, cfg)
    db.plan(con, replace(cfg, temperature=0.1))
    assert count(con, "calls") == 80


# ------------------------------------------------------------------ stop / restart
def test_stop_and_resume_loses_nothing_and_never_duplicates(con, cfg):
    def reply(n, model):
        if n == 7:
            raise KeyboardInterrupt  # user presses Ctrl+C during call 7
        return GOOD

    db.plan(con, cfg)
    st = run(con, cfg, Fake(reply), **QUIET)
    assert "Stopped by you" in st["stopped"]
    assert count(con, "responses") == 6 and count(con, "calls", "status='done'") == 6

    for _ in range(3):  # restart repeatedly; extra restarts must change nothing
        run(con, cfg, Fake(), **QUIET)
    assert count(con, "calls", "status='done'") == 40
    assert count(con, "responses") == 40          # exactly one saved answer per call
    assert count(con, "mentions") == 80           # 2 brands per answer, no duplicates
    all_clean(con)


def test_save_is_atomic_if_crash_mid_save(con, cfg, monkeypatch):
    db.plan(con, cfg)

    def boom(*a, **k):
        raise RuntimeError("power cut")

    monkeypatch.setattr(db, "_replace_mentions", boom)
    with pytest.raises(RuntimeError):
        run(con, cfg, Fake(), limit=1, **QUIET)
    assert count(con, "responses") == 0                       # nothing half-saved
    assert count(con, "calls", "status='pending'") == 40      # call is still to-do
    monkeypatch.undo()
    run(con, cfg, Fake(), **QUIET)
    assert count(con, "calls", "status='done'") == 40
    all_clean(con)


def test_ollama_down_does_not_burn_attempts(con, cfg):
    def reply(n, model):
        raise ClientFatal("Ollama is not reachable")

    db.plan(con, cfg)
    st = run(con, cfg, Fake(reply), **QUIET)
    assert "Stopped" in st["stopped"]
    assert con.execute("SELECT MAX(attempts) FROM calls").fetchone()[0] == 0
    assert count(con, "calls", "status='pending'") == 40


# ------------------------------------------------------------------ bad answers
def test_bad_json_is_retried_and_raw_text_kept(con, cfg):
    db.plan(con, cfg)
    run(con, cfg, Fake(lambda n, m: "sorry, I cannot do that" if n == 1 else GOOD), **QUIET)
    assert count(con, "calls", "status='done'") == 40
    assert count(con, "responses") == 41
    raw = con.execute("SELECT raw_text FROM responses WHERE parse_ok = false").fetchall()
    assert raw == [("sorry, I cannot do that",)]
    assert con.execute("SELECT MAX(attempts) FROM calls").fetchone()[0] == 2
    all_clean(con)


def test_gives_up_after_max_attempts_then_retry_failed(con, cfg):
    db.plan(con, cfg)
    run(con, cfg, Fake(lambda n, m: "nope" if m == "m2" else GOOD), **QUIET)
    assert count(con, "calls", "status='failed'") == 20 and count(con, "calls", "status='done'") == 20
    assert count(con, "responses", "parse_ok = false") == 40  # 20 calls x 2 attempts
    run(con, cfg, Fake(), retry_failed=True, **QUIET)
    assert count(con, "calls", "status='done'") == 40
    all_clean(con)


def test_timeout_counts_as_attempt(con, cfg):
    def reply(n, model):
        if n <= 2:
            raise TimeoutError("slow")
        return GOOD

    db.plan(con, cfg)
    run(con, cfg, Fake(reply), **QUIET)
    assert count(con, "errors") == 2 and count(con, "calls", "status='done'") == 40


# ------------------------------------------------------------------ re-parse
def test_reparse_is_idempotent(con, cfg):
    db.plan(con, cfg)
    run(con, cfg, Fake(), **QUIET)
    for _ in range(3):
        db.reparse(con, cfg)
    assert count(con, "mentions") == 80
    all_clean(con)


def test_reparse_recovers_after_parser_fix(con, cfg):
    db.plan(con, cfg)
    run(con, cfg, Fake(lambda n, m: "garbage"), limit=2, **QUIET)
    # pretend we later fixed the parser: re-feed good text into stored answers
    con.execute("UPDATE responses SET raw_text = ?", [GOOD])
    db.reparse(con, cfg)
    assert count(con, "calls", "status='done'") == 2 and count(con, "mentions") == 4
    all_clean(con)


# ------------------------------------------------------------------ parser
def test_parser_handles_messy_answers():
    assert parse("```json\n" + GOOD + "\n```").ok
    assert parse("<think>hmm</think>" + GOOD).ok
    assert parse("Sure! Here you go: " + GOOD + " Hope that helps.").ok
    assert parse(json.dumps([{"company": "A"}])).ok
    assert not parse("").ok and not parse("{}").ok and not parse("{bad json").ok
    assert not parse(json.dumps({"recommendations": [{"company": ""}]})).ok
    many = json.dumps({"recommendations": [{"company": f"C{i}"} for i in range(9)]})
    r = parse(many)
    assert len(r.mentions) == 5 and [m["rank"] for m in r.mentions] == [1, 2, 3, 4, 5]


def test_domain_of():
    assert domain_of("https://www.Mint.com/path?x=1") == "mint.com"
    assert domain_of("ynab.com") == "ynab.com"
    assert domain_of("example.com:8080/a") == "example.com"
    assert domain_of("") == "" and domain_of("not a domain") == ""


def test_parser_repairs_known_model_slips():
    from src.extract import parse
    wrapped = '[{"recommendations": [{"rank": 1, "company": "A", "website": "a.com"}]}]'
    slip = '{"recommendations":[{"rank":1,"company":"B","reason:""fast""},{"rank":2,"company":"C","reason:"ok"}}]}'
    assert parse(wrapped).ok and parse(wrapped).mentions[0]["company"] == "A"
    r = parse(slip)
    assert r.ok and [m["company"] for m in r.mentions] == ["B", "C"] and r.mentions[0]["reason"] == "fast"


def test_excel_export_matches_database(con, cfg, tmp_path):
    from openpyxl import load_workbook
    db.plan(con, cfg)
    run(con, cfg, Fake(), limit=6, **QUIET)
    path = tmp_path / "audit.xlsx"
    counts = db.export_excel(con, path)
    assert counts["Answers"] == count(con, "calls")
    assert counts["Mentions"] == count(con, "mentions") == 12
    wb = load_workbook(path, read_only=True)
    assert wb.sheetnames == ["Overview", "Mentions", "Answers", "Prompts"]
    answers = list(wb["Answers"].iter_rows(values_only=True))
    done = [r for r in answers[1:] if r[9] == "done"]
    assert len(done) == 6 and all(r[-1] for r in done)   # every finished call keeps its raw reply


def test_purge_models_removes_only_that_model(con, cfg):
    db.plan(con, cfg)
    run(con, cfg, Fake(), limit=8, **QUIET)
    models = [r[0] for r in con.execute("SELECT DISTINCT model FROM calls").fetchall()]
    other = len(models) > 1
    victim = models[0]
    keep = con.execute("SELECT COUNT(*) FROM calls WHERE model<>?", [victim]).fetchone()[0]
    removed = db.purge_models(con, [victim])
    assert removed["calls"] > 0 and count(con, "calls", f"model='{victim}'") == 0
    assert count(con, "calls") == keep and (other or keep == 0)
    all_clean(con)   # no answers or mentions left pointing at removed calls
