"""DuckDB storage. Every table has a unique key, so a duplicate row is impossible, not just unlikely.

Safety rules:
  * one writer at a time (DuckDB refuses a second process -> we show a clear message)
  * each answer is saved in ONE transaction: raw text + parsed mentions + call status together
  * raw text is stored before/independently of parsing, so parsing can be redone without new LLM calls
"""
from __future__ import annotations

from datetime import datetime
from pathlib import Path

import duckdb

from .extract import ParseResult, parse
from .prompts import build_items, call_id
from .settings import Settings

SCHEMA = """
CREATE TABLE IF NOT EXISTS prompts(
    prompt_id VARCHAR PRIMARY KEY, category VARCHAR, stage VARCHAR, persona VARCHAR,
    locality VARCHAR, framing VARCHAR, paraphrase_no INTEGER, system_text VARCHAR, user_text VARCHAR);
CREATE TABLE IF NOT EXISTS calls(
    call_id VARCHAR PRIMARY KEY, seq INTEGER, prompt_id VARCHAR, provider VARCHAR, model VARCHAR,
    sample_no INTEGER, mode VARCHAR, config_tag VARCHAR, status VARCHAR, attempts INTEGER,
    last_error VARCHAR, created_at TIMESTAMP, done_at TIMESTAMP);
CREATE TABLE IF NOT EXISTS responses(
    call_id VARCHAR, attempt INTEGER, raw_text VARCHAR, model_version VARCHAR, latency_s DOUBLE,
    output_tokens INTEGER, gpu_temp_c DOUBLE, parse_ok BOOLEAN, parse_error VARCHAR,
    created_at TIMESTAMP, PRIMARY KEY(call_id, attempt));
CREATE TABLE IF NOT EXISTS mentions(
    call_id VARCHAR, attempt INTEGER, rank INTEGER, company VARCHAR, product VARCHAR,
    website VARCHAR, domain VARCHAR, reason VARCHAR, PRIMARY KEY(call_id, rank));
CREATE TABLE IF NOT EXISTS errors(
    call_id VARCHAR, attempt INTEGER, error VARCHAR, created_at TIMESTAMP);
CREATE TABLE IF NOT EXISTS key_usage(
    key_label VARCHAR, grp VARCHAR, day VARCHAR, calls INTEGER, tokens BIGINT, exhausted BOOLEAN,
    PRIMARY KEY(key_label, grp, day));
"""


def connect(path: Path) -> duckdb.DuckDBPyConnection:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    try:
        con = duckdb.connect(str(path))
    except duckdb.IOException as e:
        raise RuntimeError(
            f"Cannot open {path}. Is another run or status command using it? Stop it first. ({e})"
        ) from e
    con.execute(SCHEMA)
    return con


def _txn(con, fn):
    con.execute("BEGIN")
    try:
        fn()
        con.execute("COMMIT")
    except BaseException:
        con.execute("ROLLBACK")
        raise


# ---------------------------------------------------------------- planning
def _bulk_insert(con, table: str, rows: list, chunk: int = 200) -> None:
    """Multi-row INSERT ... ON CONFLICT DO NOTHING (far faster than one statement per row)."""
    for i in range(0, len(rows), chunk):
        part = rows[i:i + chunk]
        one = "(" + ",".join("?" * len(part[0])) + ")"
        con.execute(f"INSERT INTO {table} VALUES {','.join([one] * len(part))} ON CONFLICT DO NOTHING",
                    [v for r in part for v in r])


def plan(con, s: Settings, channel: str = "local") -> dict:
    """Write the to-do list for a channel (local / cloud / kaggle). Safe to run any number of times:
    existing rows are never touched, so adding a model later only adds that model's calls."""
    items = build_items(s)
    base = con.execute("SELECT COALESCE(MAX(seq), 0) FROM calls").fetchone()[0]
    before = con.execute("SELECT COUNT(*) FROM calls").fetchone()[0]

    prompts, calls, seq = {}, {}, base
    per_model = {}
    for provider, model in s.models_for(channel):
        allowed = set(s.categories_for(model))
        tag = s.tag_for(provider)
        n = 0
        for i in items:
            if i["category"] not in allowed:
                continue
            prompts[i["prompt_id"]] = (i["prompt_id"], i["category"], i["stage"], i["persona"], i["locality"],
                                       i["framing"], i["paraphrase_no"], i["system_text"], i["user_text"])
            cid = call_id(i["prompt_id"], model, i["sample_no"], "closed", tag)
            if cid not in calls:
                seq += 1
                n += 1
                calls[cid] = (cid, seq, i["prompt_id"], provider, model, i["sample_no"], "closed", tag,
                              "pending", 0)
        per_model[model] = n

    now = datetime.now()

    def write():
        _bulk_insert(con, "prompts", list(prompts.values()))
        _bulk_insert(con, "calls", [r + (None, now, None) for r in calls.values()])

    _txn(con, write)
    after = con.execute("SELECT COUNT(*) FROM calls").fetchone()[0]
    return {"prompts": len(prompts), "calls_in_plan": len(calls), "new": after - before,
            "already_there": len(calls) - (after - before), "per_model": per_model}


# ---------------------------------------------------------------- running
def pending_calls(con, s: Settings, provider: str = "ollama", models=None) -> list[dict]:
    """Calls still to do for a provider, ordered by the order of `models` and then by plan order."""
    models = list(models if models is not None else s.local_models)
    rows = con.execute(
        """SELECT c.call_id, c.model, c.sample_no, c.attempts, c.seq, p.system_text, p.user_text,
                  COALESCE((SELECT MAX(a) FROM (SELECT attempt AS a FROM responses WHERE call_id = c.call_id
                                                UNION ALL
                                                SELECT attempt FROM errors WHERE call_id = c.call_id)), 0) AS last_no
           FROM calls c JOIN prompts p USING(prompt_id)
           WHERE c.status = 'pending' AND c.provider = ? AND c.config_tag = ?""",
        [provider, s.tag_for(provider)],
    ).fetchall()
    cols = ["call_id", "model", "sample_no", "attempts", "seq", "system", "user", "last_no"]
    out = [dict(zip(cols, r), provider=provider) for r in rows if r[1] in models]
    out.sort(key=lambda c: (models.index(c["model"]), c["seq"]))
    return out


def _replace_mentions(con, call_id_: str, attempt: int, mentions: list[dict]) -> None:
    con.execute("DELETE FROM mentions WHERE call_id = ?", [call_id_])
    con.executemany(
        "INSERT INTO mentions VALUES (?,?,?,?,?,?,?,?)",
        [(call_id_, attempt, m["rank"], m["company"], m["product"], m["website"], m["domain"], m["reason"])
         for m in mentions],
    )


def save_response(con, s: Settings, call_id_: str, attempt: int, round_attempt: int, result,
                  parsed: ParseResult, gpu_temp: float | None) -> str:
    """Save one answer atomically. `attempt` is its permanent number; `round_attempt` counts toward the retry budget.
    Returns the call's new status."""
    status = "done" if parsed.ok else ("failed" if round_attempt >= s.max_attempts else "pending")

    def write():
        con.execute(
            "INSERT INTO responses VALUES (?,?,?,?,?,?,?,?,?,CURRENT_TIMESTAMP)",
            [call_id_, attempt, result.text, result.model_version, result.latency_s,
             result.output_tokens, gpu_temp, parsed.ok, parsed.error or None],
        )
        if parsed.ok:
            _replace_mentions(con, call_id_, attempt, parsed.mentions)
            con.execute("UPDATE calls SET status='done', attempts=?, last_error=NULL, done_at=CURRENT_TIMESTAMP "
                        "WHERE call_id=?", [round_attempt, call_id_])
        else:
            con.execute("UPDATE calls SET status=?, attempts=?, last_error=? WHERE call_id=?",
                        [status, round_attempt, parsed.error, call_id_])

    _txn(con, write)
    return status


def save_failure(con, s: Settings, call_id_: str, attempt: int, round_attempt: int, error: str) -> str:
    status = "failed" if round_attempt >= s.max_attempts else "pending"

    def write():
        con.execute("INSERT INTO errors VALUES (?,?,?,CURRENT_TIMESTAMP)", [call_id_, attempt, error[:500]])
        con.execute("UPDATE calls SET status=?, attempts=?, last_error=? WHERE call_id=?",
                    [status, round_attempt, error[:500], call_id_])

    _txn(con, write)
    return status


def reset_failed(con) -> int:
    n = con.execute("SELECT COUNT(*) FROM calls WHERE status='failed'").fetchone()[0]
    con.execute("UPDATE calls SET status='pending', attempts=0 WHERE status='failed'")
    return n


# ---------------------------------------------------------------- re-parse
def reparse(con, s: Settings) -> dict:
    """Re-read every stored raw answer with the current parser. No LLM calls."""
    rows = con.execute("SELECT call_id, attempt, raw_text FROM responses ORDER BY call_id, attempt").fetchall()
    best: dict[str, tuple[int, ParseResult]] = {}
    updates = []
    for cid, attempt, raw in rows:
        pr = parse(raw)
        updates.append((pr.ok, pr.error or None, cid, attempt))
        if pr.ok:
            best[cid] = (attempt, pr)  # later attempts overwrite earlier ones

    def write():
        con.executemany("UPDATE responses SET parse_ok=?, parse_error=? WHERE call_id=? AND attempt=?", updates)
        for cid, (attempt, pr) in best.items():
            _replace_mentions(con, cid, attempt, pr.mentions)
            con.execute("UPDATE calls SET status='done', last_error=NULL WHERE call_id=? AND status<>'done'", [cid])
        con.execute(
            "DELETE FROM mentions WHERE call_id IN (SELECT DISTINCT call_id FROM responses) "
            "AND call_id NOT IN (SELECT UNNEST(?::VARCHAR[]))", [list(best)])

    _txn(con, write)
    return {"answers_read": len(rows), "calls_with_valid_answer": len(best)}


# ---------------------------------------------------------------- reporting
def status_rows(con) -> list[tuple]:
    return con.execute(
        """SELECT c.model, COUNT(*) AS planned,
                  SUM((c.status='done')::INT) AS done,
                  SUM((c.status='pending')::INT) AS pending,
                  SUM((c.status='failed')::INT) AS failed
           FROM calls c GROUP BY c.model ORDER BY MIN(c.seq)"""
    ).fetchall()


def quality_rows(con) -> dict[str, tuple]:
    rows = con.execute(
        """SELECT c.model, COUNT(*) AS answers, AVG(r.parse_ok::INT) AS ok_rate,
                  MEDIAN(r.latency_s) AS med_s, MAX(r.gpu_temp_c) AS max_c
           FROM responses r JOIN calls c USING(call_id) GROUP BY c.model"""
    ).fetchall()
    return {r[0]: r[1:] for r in rows}


def integrity_report(con) -> dict:
    """Independent sanity checks. All should be zero."""
    q = lambda sql: con.execute(sql).fetchone()[0]
    return {
        "done_calls_without_mentions": q(
            "SELECT COUNT(*) FROM calls WHERE status='done' AND call_id NOT IN (SELECT call_id FROM mentions)"),
        "done_calls_without_response": q(
            "SELECT COUNT(*) FROM calls WHERE status='done' AND call_id NOT IN (SELECT call_id FROM responses)"),
        "mentions_for_unknown_call": q(
            "SELECT COUNT(*) FROM mentions WHERE call_id NOT IN (SELECT call_id FROM calls)"),
        "duplicate_call_ids": q("SELECT COUNT(*) - COUNT(DISTINCT call_id) FROM calls"),
    }


def export_csv(con, out_dir: Path) -> list[Path]:
    out_dir.mkdir(parents=True, exist_ok=True)
    jobs = {
        "calls.csv": "SELECT c.*, p.category, p.stage, p.persona, p.locality, p.framing, p.paraphrase_no, p.user_text "
                     "FROM calls c JOIN prompts p USING(prompt_id) ORDER BY c.seq",
        "responses.csv": "SELECT * FROM responses ORDER BY call_id, attempt",
        "mentions.csv": "SELECT m.*, c.model, c.sample_no, p.category, p.stage, p.persona, p.locality, p.framing "
                        "FROM mentions m JOIN calls c USING(call_id) JOIN prompts p USING(prompt_id) "
                        "ORDER BY m.call_id, m.rank",
        "errors.csv": "SELECT * FROM errors ORDER BY created_at",
    }
    paths = []
    for name, sql in jobs.items():
        p = out_dir / name
        con.execute(f"COPY ({sql}) TO '{p.as_posix()}' (HEADER, DELIMITER ',')")
        paths.append(p)
    return paths


def export_excel(con, path: Path) -> dict:
    """One Excel workbook for people: Overview, Mentions (one row per named brand), Answers (one row per call
    with the full raw reply) and Prompts. Reads only, never changes the database."""
    import re
    from openpyxl import Workbook

    bad = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f]")

    def clean(v):
        if isinstance(v, str):
            return bad.sub("", v)[:32000]  # Excel cells hold at most 32,767 characters
        return v

    sheets = {
        "Overview": (
            "SELECT c.provider, c.model, COUNT(*) AS planned, SUM((c.status='done')::INT) AS done, "
            "SUM((c.status='pending')::INT) AS pending, SUM((c.status='failed')::INT) AS failed "
            "FROM calls c GROUP BY c.provider, c.model ORDER BY MIN(c.seq)"),
        "Mentions": (
            "SELECT c.provider, c.model, p.category, p.stage, p.persona, p.locality, p.framing, p.paraphrase_no, "
            "c.sample_no, m.rank, m.company, m.product, m.website, m.domain, m.reason, m.call_id "
            "FROM mentions m JOIN calls c USING(call_id) JOIN prompts p USING(prompt_id) "
            "ORDER BY c.model, p.category, m.call_id, m.rank"),
        "Answers": (
            "SELECT c.provider, c.model, p.category, p.stage, p.persona, p.locality, p.framing, p.paraphrase_no, "
            "c.sample_no, c.status, c.attempts, r.attempt AS answer_attempt, r.parse_ok, r.parse_error, "
            "r.latency_s, r.output_tokens, c.call_id, r.raw_text "
            "FROM calls c JOIN prompts p USING(prompt_id) "
            "LEFT JOIN (SELECT *, ROW_NUMBER() OVER (PARTITION BY call_id ORDER BY parse_ok DESC, attempt DESC) AS rn "
            "           FROM responses) r ON r.call_id = c.call_id AND r.rn = 1 "
            "ORDER BY c.model, p.category, c.call_id"),
        "Prompts": (
            "SELECT prompt_id, category, stage, persona, locality, framing, paraphrase_no, user_text "
            "FROM prompts ORDER BY category, stage, persona, locality, framing, paraphrase_no"),
    }
    wb = Workbook(write_only=True)
    counts = {}
    for name, sql in sheets.items():
        cur = con.execute(sql)
        ws = wb.create_sheet(name)
        ws.append([d[0] for d in cur.description])
        n = 0
        while True:
            rows = cur.fetchmany(5000)
            if not rows:
                break
            for r in rows:
                ws.append([clean(v) for v in r])
            n += len(rows)
        counts[name] = n
    path.parent.mkdir(parents=True, exist_ok=True)
    wb.save(path)
    return counts


def purge_models(con, models) -> dict:
    """Remove every call, answer, mention and error of the named models (exact model names).
    Used to keep a dropped model out of the merged database. Other databases are never touched."""
    models = [m for m in models if m]
    if not models:
        return {}
    ids = "SELECT call_id FROM calls WHERE model IN (SELECT UNNEST(?::VARCHAR[]))"
    removed = {}

    def write():
        for t in ("mentions", "responses", "errors"):
            removed[t] = con.execute(f"SELECT COUNT(*) FROM {t} WHERE call_id IN ({ids})", [models]).fetchone()[0]
            con.execute(f"DELETE FROM {t} WHERE call_id IN ({ids})", [models])
        removed["calls"] = con.execute("SELECT COUNT(*) FROM calls WHERE model IN (SELECT UNNEST(?::VARCHAR[]))",
                                       [models]).fetchone()[0]
        con.execute("DELETE FROM calls WHERE model IN (SELECT UNNEST(?::VARCHAR[]))", [models])

    _txn(con, write)
    return removed
