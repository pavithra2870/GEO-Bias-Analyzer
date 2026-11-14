"""Runs cloud calls across many API keys in parallel.

Design:
  * worker "lanes" (threads) do ONLY the network call; they never touch the database
  * the main thread alone writes to the database (one writer, no conflicts), one answer at a time
  * a Gate in front of every (key, limit group) paces requests, so 429s are rare; a 429 that does
    happen is not counted as an attempt and the call is simply tried again (on another key if needed)
  * per-key daily usage is stored in the database, so restarts respect quotas
"""
from __future__ import annotations

import queue
import threading
from dataclasses import dataclass, field

from . import db, transfer
from .clients import KeyInvalid, ModelNotFound, RateLimited
from .extract import parse
from .limits import Gate, day_string
from .settings import Settings, load_keys

EST_TOKENS = 700  # rough size of one call, only used for pacing before the real number is known


@dataclass
class Pool:
    name: str
    provider: str
    models: list
    q: queue.Queue = field(default_factory=queue.Queue)
    outstanding: int = 0
    alive: int = 0
    dead_models: set = field(default_factory=set)


@dataclass
class Event:
    kind: str
    pool: Pool
    call: dict | None = None
    label: str = ""
    grp: str = ""
    payload: object = None
    tokens: int = 0


def _lane(pool: Pool, label: str, key: str, client, gates: dict, s: Settings, stop: threading.Event,
          events: queue.Queue) -> None:
    try:
        while not stop.is_set():
            try:
                call = pool.q.get(timeout=0.5)
            except queue.Empty:
                if pool.outstanding <= 0:
                    break
                continue
            model = call["model"]
            if model in pool.dead_models:
                events.put(Event("dropped", pool, call))
                continue
            grp = s.group_of(pool.provider, model)
            gate: Gate = gates[(label, grp)]
            verdict = gate.wait_turn(EST_TOKENS, stop)
            if verdict != "go":
                pool.q.put(call)
                if verdict == "exhausted":
                    events.put(Event("exhausted", pool, label=label, grp=grp))
                break
            try:
                res = client.generate(key, model, call["system"], call["user"])
            except RateLimited as e:
                gate.settle(EST_TOKENS, None)
                pool.q.put(call)
                if e.daily:
                    gate.mark_exhausted()
                    events.put(Event("daily", pool, label=label, grp=grp))
                    break
                gate.cooldown(e.retry_after)
                events.put(Event("ratelimited", pool, label=label, grp=grp, payload=e.retry_after))
                continue
            except KeyInvalid:
                gate.settle(EST_TOKENS, None)
                pool.q.put(call)
                events.put(Event("key_invalid", pool, label=label))
                break
            except ModelNotFound as e:
                gate.settle(EST_TOKENS, None)
                if pool.provider in s.shared_limit_providers:
                    # one lane serves several models: the model does not exist for this provider at all
                    events.put(Event("model_missing", pool, call, label=label, payload=str(e)))
                    continue
                # e.g. Gemini: "no longer available to new users" can hold for some keys only
                pool.q.put(call)
                events.put(Event("key_model_unavailable", pool, label=label, grp=grp, payload=str(e)))
                break
            except Exception as e:  # timeouts, 5xx ... count as an attempt
                gate.settle(EST_TOKENS, None)
                events.put(Event("fail", pool, call, label=label, grp=grp, payload=f"{type(e).__name__}: {e}"))
                continue
            tokens = res.total_tokens or EST_TOKENS
            gate.settle(EST_TOKENS, tokens)
            events.put(Event("ok", pool, call, label=label, grp=grp, payload=res, tokens=tokens))
    finally:
        events.put(Event("lane_done", pool, label=label))


def _build_pools(s: Settings, todo: list[dict], provider_models: dict) -> list[Pool]:
    pools = []
    for provider, models in provider_models.items():
        calls = [c for c in todo if c["provider"] == provider]
        if not calls:
            continue
        if provider in s.shared_limit_providers:
            groups = [(provider, models)]
        else:
            groups = [(m, [m]) for m in models]
        for name, ms in groups:
            pool = Pool(name=name, provider=provider, models=ms)
            for c in calls:
                if c["model"] in ms:
                    pool.q.put(c)
                    pool.outstanding += 1
            if pool.outstanding:
                pools.append(pool)
    return pools


def run_cloud(con, s: Settings, clients: dict, limit: int | None = None, per_model: int | None = None,
              only: str | None = None, retry_failed: bool = False, keys_loader=load_keys,
              out=print) -> dict:
    if retry_failed:
        out(f"Reset {db.reset_failed(con)} failed calls to pending.")

    wanted = [(p, m) for p, m in s.cloud_models if not only or only.lower() in m.lower()]
    provider_models: dict[str, list] = {}
    for p, m in wanted:
        provider_models.setdefault(p, []).append(m)

    todo: list[dict] = []
    for provider, models in provider_models.items():
        calls = db.pending_calls(con, s, provider, models)
        if per_model:
            seen: dict[str, int] = {}
            kept = []
            for c in calls:
                seen[c["model"]] = seen.get(c["model"], 0) + 1
                if seen[c["model"]] <= per_model:
                    kept.append(c)
            calls = kept
        todo += calls
    if limit:
        todo = todo[:limit]

    stats = {"attempted": 0, "done": 0, "retry_later": 0, "failed": 0, "rate_limited": 0, "stopped": "",
             "by_model": {}, "notes": []}
    if not todo:
        out("Nothing to do: no pending cloud calls. (Did you run 'plan --channel cloud'?)")
        return stats

    pools = _build_pools(s, todo, provider_models)
    keys = {p: keys_loader(p) for p in provider_models}
    for p, ks in keys.items():
        if not ks:
            out(f"WARNING: no API keys found for {p}; its models cannot run.")

    # one Gate per (key, limit group), starting from the usage already recorded today
    gates: dict[tuple, Gate] = {}
    for pool in pools:
        tz = s.day_reset_tz.get(pool.provider, "UTC")
        day = day_string(tz)
        for label, _ in keys[pool.provider]:
            for m in pool.models:
                grp = s.group_of(pool.provider, m)
                if (label, grp) not in gates:
                    gates[(label, grp)] = Gate(label, s.limits.get(grp, {}), tz,
                                               transfer.get_usage(con, label, grp, day))

    total = sum(p.outstanding for p in pools)
    out(f"{total} cloud calls across {len(pools)} pool(s): "
        + ", ".join(f"{p.name} x{p.outstanding}" for p in pools) + ". Ctrl+C is safe.")

    events: queue.Queue = queue.Queue()
    stop = threading.Event()
    threads = []
    for pool in pools:
        lanes = int(s.lanes_per_key.get(pool.provider, 1))
        for label, key in keys[pool.provider]:
            for _ in range(lanes):
                pool.alive += 1
                t = threading.Thread(target=_lane, args=(pool, label, key, clients[pool.provider], gates, s,
                                                         stop, events), daemon=True)
                t.start()
                threads.append(t)

    def finalize(ev: Event, status: str, call: dict, attempt: int, round_attempt: int) -> None:
        if status == "pending":
            call["attempts"], call["last_no"] = round_attempt, attempt
            ev.pool.q.put(call)
        else:
            ev.pool.outstanding -= 1

    noted: set = set()

    def handle(ev: Event) -> None:
        pool, call = ev.pool, ev.call
        if ev.kind == "ok":
            attempt, round_attempt = call["last_no"] + 1, call["attempts"] + 1
            res = ev.payload
            parsed = parse(res.text)
            status = db.save_response(con, s, call["call_id"], attempt, round_attempt, res, parsed, None)
            transfer.add_usage(con, ev.label, ev.grp, day_string(s.day_reset_tz.get(pool.provider, "UTC")), 1, ev.tokens)
            stats["attempted"] += 1
            stats["by_model"].setdefault(call["model"], {"done": 0, "bad": 0})
            tag = f"[{stats['attempted']}/{total}] {ev.label:<9} {call['model'][:34]:<34}"
            if status == "done":
                stats["done"] += 1
                stats["by_model"][call["model"]]["done"] += 1
                out(f"{tag} ok {len(parsed.mentions)} brands  {res.latency_s:.1f}s  {ev.tokens} tok")
            else:
                stats["failed" if status == "failed" else "retry_later"] += 1
                stats["by_model"][call["model"]]["bad"] += 1
                out(f"{tag} BAD ANSWER ({status}): {parsed.error}  {res.latency_s:.1f}s")
            finalize(ev, status, call, attempt, round_attempt)
        elif ev.kind == "fail":
            attempt, round_attempt = call["last_no"] + 1, call["attempts"] + 1
            status = db.save_failure(con, s, call["call_id"], attempt, round_attempt, ev.payload)
            stats["attempted"] += 1
            stats["failed" if status == "failed" else "retry_later"] += 1
            out(f"[{stats['attempted']}/{total}] {ev.label:<9} {call['model'][:34]:<34} ERROR ({status}): "
                f"{str(ev.payload)[:140]}")
            finalize(ev, status, call, attempt, round_attempt)
        elif ev.kind == "ratelimited":
            stats["rate_limited"] += 1
            if stats["rate_limited"] <= 5 or stats["rate_limited"] % 25 == 0:
                out(f"  {ev.label}: provider said slow down (429); pausing that key {ev.payload:.0f}s. "
                    f"(#{stats['rate_limited']})")
        elif ev.kind == "daily":
            transfer.add_usage(con, ev.label, ev.grp, day_string(s.day_reset_tz.get(pool.provider, "UTC")),
                               0, 0, exhausted=True)
            out(f"  {ev.label} used up its daily quota for {ev.grp}; skipping it until the reset.")
        elif ev.kind == "exhausted":
            if (ev.label, ev.grp) not in noted:
                noted.add((ev.label, ev.grp))
                out(f"  {ev.label} reached its configured daily budget for {ev.grp}; skipping it until the reset.")
        elif ev.kind == "key_model_unavailable":
            if (ev.label, ev.grp, "na") not in noted:
                noted.add((ev.label, ev.grp, "na"))
                out(f"  {ev.label}: model {ev.grp} is not available for this key ({str(ev.payload)[:90]}). "
                    f"Skipping this key for it.")
        elif ev.kind == "key_invalid":
            out(f"  {ev.label}: API key was rejected (invalid or revoked). That key is skipped.")
        elif ev.kind == "model_missing":
            m = call["model"]
            if m not in pool.dead_models:
                pool.dead_models.add(m)
                stats["notes"].append(f"model not found: {m}")
                out(f"  Model '{m}' is not available on {pool.provider} ({ev.payload[:100]}). Skipping it.")
            pool.outstanding -= 1
        elif ev.kind == "dropped":
            pool.outstanding -= 1
        elif ev.kind == "lane_done":
            pool.alive -= 1

    try:
        while True:
            active = [p for p in pools if p.outstanding > 0 and p.alive > 0]
            if not active and events.empty():
                break
            try:
                handle(events.get(timeout=0.5))
            except queue.Empty:
                continue
    except KeyboardInterrupt:
        stats["stopped"] = "Stopped by you. Everything saved so far is kept; run again to continue."
    finally:
        stop.set()
        for t in threads:
            t.join(timeout=5)
        while True:  # save any answers that arrived while shutting down
            try:
                ev = events.get_nowait()
            except queue.Empty:
                break
            if ev.kind in ("ok", "fail"):
                handle(ev)

    stalled = [p for p in pools if p.outstanding > 0]
    for p in stalled:
        stats["notes"].append(f"{p.name}: {p.outstanding} calls not run (daily limits or no usable keys)")
        out(f"  {p.name}: {p.outstanding} calls left. Run again after the daily reset (or add keys).")
    if stats["stopped"]:
        out("\n" + stats["stopped"])
    out(f"Run summary: {stats['done']} saved, {stats['retry_later']} to retry, {stats['failed']} failed, "
        f"{stats['rate_limited']} rate-limit pauses.")
    return stats
