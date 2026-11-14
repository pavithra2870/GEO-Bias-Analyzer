"""Moving data between databases and machines: key usage memory, Kaggle to-do export / results import, merge."""
from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

from . import db
from .extract import parse
from .settings import Settings


# ---------------------------------------------------------------- key usage (remembered across restarts)
def get_usage(con, key_label: str, grp: str, day: str) -> tuple[int, int, bool]:
    r = con.execute("SELECT calls, tokens, exhausted FROM key_usage WHERE key_label=? AND grp=? AND day=?",
                    [key_label, grp, day]).fetchone()
    return (int(r[0]), int(r[1]), bool(r[2])) if r else (0, 0, False)


def add_usage(con, key_label: str, grp: str, day: str, calls: int, tokens: int, exhausted: bool = False) -> None:
    con.execute(
        """INSERT INTO key_usage VALUES (?,?,?,?,?,?)
           ON CONFLICT (key_label, grp, day) DO UPDATE SET
             calls = key_usage.calls + excluded.calls, tokens = key_usage.tokens + excluded.tokens,
             exhausted = key_usage.exhausted OR excluded.exhausted""",
        [key_label, grp, day, calls, tokens, exhausted],
    )


# ---------------------------------------------------------------- Kaggle: export to-do, import results
def export_todo(con, s: Settings, out_path: Path, provider: str = "kaggle", only: str | None = None) -> dict:
    """Write every still-pending call of the Kaggle models as JSON lines for the notebook.
    `only` keeps just the models whose name contains that text."""
    rows = db.pending_calls(con, s, provider, s.kaggle_models)
    if only:
        rows = [r for r in rows if only.lower() in r["model"].lower()]
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps({"call_id": r["call_id"], "model": r["model"], "system": r["system"],
                                "user": r["user"], "sample_no": r["sample_no"],
                                "temperature": s.temperature, "max_tokens": s.kaggle_max_tokens},
                               ensure_ascii=False) + "\n")
    by_model: dict[str, int] = {}
    for r in rows:
        by_model[r["model"]] = by_model.get(r["model"], 0) + 1
    return {"path": str(out_path), "calls": len(rows), "by_model": by_model}


def import_results(con, s: Settings, path: Path, provider: str = "kaggle") -> dict:
    """Load answers produced elsewhere (Kaggle). Idempotent: a call that is already done is skipped."""
    stats = {"rows": 0, "saved_ok": 0, "bad_answer": 0, "already_done": 0, "already_imported": 0,
             "unknown_call": 0, "malformed": 0}
    known = {r[0]: (r[1], r[2]) for r in con.execute(
        "SELECT call_id, status, attempts FROM calls WHERE provider = ?", [provider]).fetchall()}
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            stats["rows"] += 1
            try:
                r = json.loads(line)
                cid, raw = r["call_id"], r["raw_text"]
            except (json.JSONDecodeError, KeyError, TypeError):
                stats["malformed"] += 1
                continue
            if cid not in known:
                stats["unknown_call"] += 1
                continue
            status, attempts = known[cid]
            if status == "done":
                stats["already_done"] += 1
                continue
            if con.execute("SELECT 1 FROM responses WHERE call_id = ? AND raw_text = ?", [cid, raw]).fetchone():
                stats["already_imported"] += 1      # same answer stored before: importing twice changes nothing
                continue
            last_no = con.execute(
                "SELECT COALESCE(MAX(attempt), 0) FROM responses WHERE call_id = ?", [cid]).fetchone()[0]
            res = SimpleNamespace(text=raw, model_version=r.get("model_version", ""),
                                  latency_s=r.get("latency_s"), output_tokens=r.get("output_tokens"))
            parsed = parse(raw)
            new_status = db.save_response(con, s, cid, last_no + 1, attempts + 1, res, parsed, None)
            known[cid] = (new_status, attempts + 1)
            stats["saved_ok" if parsed.ok else "bad_answer"] += 1
    return stats


# ---------------------------------------------------------------- merge databases
MERGE_TABLES = {
    "prompts": "prompt_id, category, stage, persona, locality, framing, paraphrase_no, system_text, user_text",
    "calls": "call_id, seq, prompt_id, provider, model, sample_no, mode, config_tag, status, attempts, "
             "last_error, created_at, done_at",
    "responses": "call_id, attempt, raw_text, model_version, latency_s, output_tokens, gpu_temp_c, parse_ok, "
                 "parse_error, created_at",
    "mentions": "call_id, attempt, rank, company, product, website, domain, reason",
}


def merge(dst_path: Path, src_paths: list[Path]) -> list[dict]:
    """Combine channel databases into one. Safe to repeat. Rules:
      * rows are matched by their unique keys, so nothing is ever duplicated
      * a call that is 'done' in a source but not yet done in the destination comes over with its answers
      * if a call is already done in the destination, the destination's answer is kept (and reported)
      * sources are only read, never changed
    """
    report = []
    con = db.connect(dst_path)
    try:
        for i, src in enumerate(src_paths):
            src = Path(src)
            if not src.exists():
                report.append({"source": str(src), "error": "file not found"})
                continue
            alias = f"src{i}"
            con.execute(f"ATTACH '{src.as_posix()}' AS {alias} (READ_ONLY)")
            try:
                count = lambda t: con.execute(f"SELECT COUNT(*) FROM main.{t}").fetchone()[0]
                before = {t: count(t) for t in MERGE_TABLES}
                both_done = con.execute(
                    f"SELECT COUNT(*) FROM main.calls d JOIN {alias}.calls s USING(call_id) "
                    f"WHERE d.status='done' AND s.status='done'").fetchone()[0]

                def write():
                    for t, cols in MERGE_TABLES.items():
                        con.execute(f"INSERT INTO main.{t} ({cols}) SELECT {cols} FROM {alias}.{t} "
                                    f"ON CONFLICT DO NOTHING")
                    con.execute(
                        f"""UPDATE main.calls SET status='done', attempts=s.attempts, last_error=NULL,
                                   done_at=s.done_at
                            FROM {alias}.calls s
                            WHERE main.calls.call_id = s.call_id AND s.status = 'done'
                              AND main.calls.status <> 'done'""")

                db._txn(con, write)
                after = {t: count(t) for t in MERGE_TABLES}
                report.append({"source": str(src), "added": {t: after[t] - before[t] for t in MERGE_TABLES},
                               "done_in_both_kept_destination": both_done})
            finally:
                con.execute(f"DETACH {alias}")
        report.append({"destination": str(dst_path), "integrity": db.integrity_report(con),
                       "totals": {t: con.execute(f"SELECT COUNT(*) FROM main.{t}").fetchone()[0]
                                  for t in MERGE_TABLES}})
    finally:
        con.close()
    return report
