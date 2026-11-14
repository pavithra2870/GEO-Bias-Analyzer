"""Runs pending calls one at a time. Safe to stop (Ctrl+C, crash, power cut) and restart at any moment."""
from __future__ import annotations

import subprocess
import time

from . import db
from .clients import ClientFatal
from .extract import parse
from .settings import Settings


def gpu_temp() -> float | None:
    """GPU temperature in C via nvidia-smi, or None if unavailable."""
    try:
        out = subprocess.run(
            ["nvidia-smi", "--query-gpu=temperature.gpu", "--format=csv,noheader,nounits"],
            capture_output=True, text=True, timeout=5,
        )
        return float(out.stdout.strip().splitlines()[0])
    except Exception:
        return None


def wait_if_hot(s: Settings, temp_fn=gpu_temp, sleep=time.sleep, out=print) -> None:
    t = temp_fn()
    if t is None or t < s.heat_pause_c:
        return
    out(f"  GPU at {t:.0f}C (limit {s.heat_pause_c:.0f}). Pausing until below {s.heat_resume_c:.0f}C ...")
    while t is not None and t > s.heat_resume_c:
        sleep(s.heat_poll_seconds)
        t = temp_fn()
    out("  Cooled down, resuming.")


def run(con, s: Settings, client, limit: int | None = None, retry_failed: bool = False,
        temp_fn=gpu_temp, sleep=time.sleep, out=print) -> dict:
    if retry_failed:
        out(f"Reset {db.reset_failed(con)} failed calls to pending.")

    stats = {"attempted": 0, "done": 0, "retry_later": 0, "failed": 0, "stopped": ""}
    total_todo = len(db.pending_calls(con, s))
    if limit:
        total_todo = min(total_todo, limit)
    if total_todo == 0:
        out("Nothing to do: no pending calls. (Did you run 'plan'?)")
        return stats
    out(f"{total_todo} calls to run. Ctrl+C is safe: progress is saved after every answer.")

    last_model = None
    try:
        while True:  # extra passes pick up calls that need a retry
            todo = db.pending_calls(con, s)
            if limit:
                todo = todo[: max(0, limit - stats["attempted"])]
            if not todo:
                break
            for c in todo:
                if c["model"] != last_model:
                    if last_model:
                        client.unload(last_model)
                    last_model = c["model"]
                    out(f"\n== {last_model} ==")
                wait_if_hot(s, temp_fn, sleep, out)

                attempt = c["last_no"] + 1          # permanent number of this try
                round_attempt = c["attempts"] + 1   # counts toward MAX_ATTEMPTS
                stats["attempted"] += 1
                label = f"[{stats['attempted']}/{total_todo}] sample {c['sample_no']} try {round_attempt}"
                try:
                    res = client.generate(c["model"], c["system"], c["user"])
                except (KeyboardInterrupt, ClientFatal):
                    raise
                except Exception as e:  # timeouts, HTTP 500 ... count as an attempt
                    status = db.save_failure(con, s, c["call_id"], attempt, round_attempt, f"{type(e).__name__}: {e}")
                    stats["failed" if status == "failed" else "retry_later"] += 1
                    out(f"{label}  ERROR ({status}): {str(e)[:120]}")
                    continue

                parsed = parse(res.text)
                temp = temp_fn()
                status = db.save_response(con, s, c["call_id"], attempt, round_attempt, res, parsed, temp)
                tinfo = f"  {temp:.0f}C" if temp is not None else ""
                if status == "done":
                    stats["done"] += 1
                    out(f"{label}  ok {len(parsed.mentions)} brands  {res.latency_s:.1f}s{tinfo}")
                else:
                    stats["failed" if status == "failed" else "retry_later"] += 1
                    out(f"{label}  BAD ANSWER ({status}): {parsed.error}  {res.latency_s:.1f}s{tinfo}")
                if limit and stats["attempted"] >= limit:
                    break
            if limit and stats["attempted"] >= limit:
                break
    except KeyboardInterrupt:
        stats["stopped"] = "Stopped by you. Everything finished so far is saved; run again to continue."
    except ClientFatal as e:
        stats["stopped"] = f"Stopped: {e}"
    finally:
        if last_model:
            client.unload(last_model)
    if stats["stopped"]:
        out("\n" + stats["stopped"])
    out(f"Run summary: {stats['done']} saved, {stats['retry_later']} to retry, {stats['failed']} failed.")
    return stats
