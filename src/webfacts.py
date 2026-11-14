"""Company facts (year founded, employees, listed, parent) for the most-mentioned brands, from web search (Exa).

For each brand Exa returns several pages (Wikipedia, LinkedIn, Crunchbase, the company's own site ...), each summarised into the same four fields.
We keep every page's answer with its link, and combine them: year = the most common value, employees = the middle value (it is always rough),
listed = a majority of at least two pages, parent = the most common name. How many pages agree is stored, so weak facts can be told from strong ones.
Results go to a JSON-lines file as they arrive; a stopped run resumes.
"""
from __future__ import annotations

import json
import os
import re
import statistics
import threading
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime
from pathlib import Path

from .lookup import Throttle

EXA = "https://api.exa.ai/search"
SCHEMA = {"type": "object", "properties": {"founded_year": {"type": "integer"}, "employees": {"type": "integer"},
                                           "publicly_listed": {"type": "boolean"}, "parent_company": {"type": "string"}}}
TABLE = """CREATE TABLE IF NOT EXISTS brand_webfacts(
    final_id VARCHAR PRIMARY KEY, founded_year INTEGER, founded_votes INTEGER, employees INTEGER, employees_sources INTEGER, listed BOOLEAN,
    listed_votes VARCHAR, parent VARCHAR, parent_votes INTEGER, n_pages INTEGER, links VARCHAR, checked_at TIMESTAMP)"""


def exa_search(name: str, site: str, key: str, post=None) -> list[dict]:
    import requests
    post = post or requests.post
    q = f"{name} ({site}) company: year founded, number of employees, publicly listed or private, parent company"
    r = post(EXA, headers={"x-api-key": key, "Content-Type": "application/json"}, timeout=60,
             json={"query": q, "numResults": 5, "type": "auto",
                   "contents": {"summary": {"query": "year founded, employee count, publicly listed, parent or owner company", "schema": SCHEMA}}})
    if r.status_code in (429, 503):
        raise RuntimeError(f"busy ({r.status_code})")
    r.raise_for_status()
    pages = []
    for x in r.json().get("results", []):
        try:
            s = json.loads(x.get("summary") or "{}")
        except ValueError:
            s = {}
        pages.append({"url": x.get("url", ""), **{k: s.get(k) for k in SCHEMA["properties"]}})
    return pages


def _key(parent: str) -> str:
    return re.sub(r"[^a-z0-9]+", " ", re.sub(r",?\s*(inc|llc|ltd|corp|corporation|limited)\.?$", "", (parent or "").lower())).strip()


def combine(pages: list[dict]) -> dict:
    years = [p["founded_year"] for p in pages if isinstance(p.get("founded_year"), int) and 1800 < p["founded_year"] <= datetime.now().year]
    emps = [p["employees"] for p in pages if isinstance(p.get("employees"), int) and p["employees"] > 0]
    lst = [p["publicly_listed"] for p in pages if isinstance(p.get("publicly_listed"), bool)]
    par = [p["parent_company"] for p in pages if isinstance(p.get("parent_company"), str) and p["parent_company"].strip()
           and p["parent_company"].strip().lower() not in ("none", "n/a", "unknown")]
    out = {"n_pages": len(pages), "links": " ".join(p["url"] for p in pages)}
    y = Counter(years).most_common(1)
    out["founded_year"], out["founded_votes"] = (y[0][0], y[0][1]) if y else (None, 0)
    out["employees"] = int(statistics.median(emps)) if emps else None
    out["employees_sources"] = len(emps)
    yes, no = lst.count(True), lst.count(False)
    out["listed"] = (yes > no) if (yes >= 2 or no >= 2) and yes != no else None
    out["listed_votes"] = f"{yes} yes / {no} no"
    pc = Counter(_key(p) for p in par)
    top = pc.most_common(1)
    if top:
        out["parent"] = next(p for p in par if _key(p) == top[0][0])
        out["parent_votes"] = top[0][1]
    else:
        out["parent"], out["parent_votes"] = None, 0
    return out


def run(items: list[dict], out_path: Path, key: str, workers: int = 2, interval: float = 0.5, post=None, progress=None) -> dict:
    """items: {final_id, name, site}."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    done = set()
    if out_path.exists():
        for line in out_path.read_text(encoding="utf-8").splitlines():
            try:
                done.add(json.loads(line)["final_id"])
            except Exception:       # noqa: BLE001
                pass
    todo = [i for i in items if i["final_id"] not in done]
    throttle, lock, failed = Throttle(interval), threading.Lock(), 0

    def job(i):
        throttle.wait()
        pages = exa_search(i["name"], i["site"], key, post)
        return {"final_id": i["final_id"], "name": i["name"], "checked_at": datetime.now().isoformat(timespec="seconds"),
                **combine(pages), "pages": pages}

    with open(out_path, "a", encoding="utf-8") as f, ThreadPoolExecutor(max_workers=workers) as pool:
        futs = [pool.submit(job, i) for i in todo]
        for n, fut in enumerate(as_completed(futs), 1):
            try:
                row = fut.result()
            except Exception:       # noqa: BLE001 - not saved; the next run tries again
                failed += 1
                continue
            with lock:
                f.write(json.dumps(row, ensure_ascii=False) + "\n")
                f.flush()
            if progress and n % 25 == 0:
                progress(n, len(todo))
    return {"already_done": len(done), "looked_up_now": len(todo) - failed, "failed_will_retry_next_run": failed}


def import_rows(con, out_path: Path) -> dict:
    con.execute(TABLE)
    rows = {}
    for line in out_path.read_text(encoding="utf-8").splitlines():
        try:
            r = json.loads(line)
            rows[r["final_id"]] = r
        except Exception:           # noqa: BLE001
            pass
    for r in rows.values():
        con.execute("INSERT OR REPLACE INTO brand_webfacts VALUES (?,?,?,?,?,?,?,?,?,?,?,?)",
                    [r["final_id"], r["founded_year"], r["founded_votes"], r["employees"], r["employees_sources"], r["listed"], r["listed_votes"],
                     r["parent"], r["parent_votes"], r["n_pages"], r["links"], r["checked_at"]])
    return {"brands": len(rows), "with_year": sum(1 for r in rows.values() if r["founded_year"]),
            "with_employees": sum(1 for r in rows.values() if r["employees"]), "with_parent": sum(1 for r in rows.values() if r["parent"])}
