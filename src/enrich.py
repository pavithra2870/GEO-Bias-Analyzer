"""Tier 2 enrichment: facts about each brand from Wikidata, and its fame from Wikipedia pageviews.

A Wikidata item is accepted for a brand ONLY if the item's official website is the brand's website (same registered domain).
Names alone are never trusted: 'Mint', 'Wally' and 'Simple' are names of many unrelated things.
Everything is written to a JSON-lines file as it arrives, so a long run can be stopped and resumed.
"""
from __future__ import annotations

import json
import re
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime
from pathlib import Path

from .entities import split_host
from .lookup import Throttle, _get, host_of

WIKIDATA = "https://www.wikidata.org/w/api.php"
PAGEVIEWS = "https://wikimedia.org/api/rest_v1/metrics/pageviews/per-article/en.wikipedia/all-access/user/{title}/monthly/{start}/{end}"
SCHEMA = """CREATE TABLE IF NOT EXISTS brand_enrich(
    final_id VARCHAR PRIMARY KEY, qid VARCHAR, label VARCHAR, match_basis VARCHAR, inception_year INTEGER, dissolved_year INTEGER,
    employees INTEGER, listed BOOLEAN, country_qid VARCHAR, parent_qids VARCHAR, owned_by_qids VARCHAR, replaced_by_qids VARCHAR,
    instance_of VARCHAR, enwiki_title VARCHAR, pageviews_monthly DOUBLE, checked_at TIMESTAMP)"""


def registrable(url_or_host: str) -> str:
    h = host_of(url_or_host) if "/" in url_or_host or url_or_host.startswith("http") else url_or_host.lower().removeprefix("www.")
    return split_host(h)[0] or h


def _claims(ent: dict, pid: str) -> list:
    return [c.get("mainsnak", {}).get("datavalue", {}).get("value") for c in (ent.get("claims") or {}).get(pid, []) if c.get("mainsnak", {}).get("datavalue")]


def _year(values) -> int | None:
    for v in values:
        m = re.match(r"[+-](\d{4})", (v or {}).get("time", "") if isinstance(v, dict) else "")
        if m:
            return int(m.group(1))
    return None


def _qids(values) -> list[str]:
    return [v["id"] for v in values if isinstance(v, dict) and "id" in v]


def facts(ent: dict) -> dict:
    emp = [float(v["amount"]) for v in _claims(ent, "P1128") if isinstance(v, dict) and "amount" in v]
    return dict(
        qid=ent.get("id"), label=((ent.get("labels") or {}).get("en") or {}).get("value", ""),
        inception_year=_year(_claims(ent, "P571")), dissolved_year=_year(_claims(ent, "P576")),
        employees=int(max(emp)) if emp else None, listed=bool(_claims(ent, "P414") or _claims(ent, "P249")),
        country_qid=(_qids(_claims(ent, "P17")) or _qids(_claims(ent, "P495")) or [None])[0],
        parent_qids=",".join(_qids(_claims(ent, "P749"))), owned_by_qids=",".join(_qids(_claims(ent, "P127"))),
        replaced_by_qids=",".join(_qids(_claims(ent, "P1366"))), instance_of=",".join(_qids(_claims(ent, "P31"))[:4]),
        enwiki_title=((ent.get("sitelinks") or {}).get("enwiki") or {}).get("title"),
        websites=[v for v in _claims(ent, "P856") if isinstance(v, str)])


def find_item(item: dict, get=_get) -> dict | None:
    """item: {final_id, names, host}. Returns the facts of the Wikidata item whose website matches, or None."""
    want = registrable(item["host"]) if item.get("host") else ""
    if not want:
        return None
    seen: dict[str, dict] = {}
    for name in item["names"][:2]:
        res = get(WIKIDATA, {"action": "wbsearchentities", "search": name, "language": "en", "uselang": "en", "type": "item", "limit": 7, "format": "json"})
        ids = [x["id"] for x in res.get("search", []) if x["id"] not in seen]
        if ids:
            ents = get(WIKIDATA, {"action": "wbgetentities", "ids": "|".join(ids), "props": "claims|sitelinks|labels", "languages": "en",
                                  "sitefilter": "enwiki", "format": "json"}).get("entities", {})
            seen.update(ents)
        for e in ents.values() if ids else []:
            f = facts(e)
            if any(registrable(w) == want for w in f["websites"]):
                f["match_basis"] = "official website"
                return f
    return None


def pageviews(title: str, get=_get, start="20240101", end="20251231") -> float | None:
    try:
        r = get(PAGEVIEWS.format(title=re.sub(r"\s", "_", title), start=start, end=end), {})
    except Exception as e:       # noqa: BLE001
        # only a real 404 means "no data for this article"; anything else (rate limit, timeout) must not be saved as "no data"
        if "404" in str(e):
            return None
        raise
    vals = [x["views"] for x in r.get("items", [])]
    return sum(vals) / len(vals) if vals else None


def enrich_one(item: dict, wiki_get=_get, pv_get=_get) -> dict:
    out = {"final_id": item["final_id"], "checked_at": datetime.now().isoformat(timespec="seconds"), "matched": False}
    f = find_item(item, wiki_get)
    if f:
        f.pop("websites", None)
        out.update(f, matched=True)
        if f.get("enwiki_title"):
            out["pageviews_monthly"] = pageviews(f["enwiki_title"], pv_get)
    return out


def run(items: list[dict], out_path: Path, workers: int = 1, interval: float = 1.0, wiki_get=_get, pv_get=_get, progress=None) -> dict:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    done = set()
    if out_path.exists():
        for line in out_path.read_text(encoding="utf-8").splitlines():
            try:
                done.add(json.loads(line)["final_id"])
            except Exception:       # noqa: BLE001
                pass
    todo = [i for i in items if i["final_id"] not in done]
    throttle, lock = Throttle(interval), threading.Lock()
    failed = 0

    def slow(get):
        def g(url, params, *a, **k):         # every single request waits its turn, not only the first one of a brand
            throttle.wait()
            return get(url, params, *a, **k)
        return g

    def job(i):
        return enrich_one(i, slow(wiki_get), slow(pv_get))

    with open(out_path, "a", encoding="utf-8") as f, ThreadPoolExecutor(max_workers=workers) as pool:
        futs = [pool.submit(job, i) for i in todo]
        for n, fut in enumerate(as_completed(futs), 1):
            try:
                row = fut.result()
            except Exception:       # noqa: BLE001 - not saved, so the next run tries this brand again
                failed += 1
                continue
            with lock:
                f.write(json.dumps(row, ensure_ascii=False) + "\n")
                f.flush()
            if progress and n % 50 == 0:
                progress(n, len(todo))
    return {"already_done": len(done), "looked_up_now": len(todo) - failed, "failed_will_retry_next_run": failed}


def items_to_enrich(con, min_mentions: int = 3) -> list[dict]:
    rows = con.execute(
        """SELECT f.final_id, f.name, f.n_mentions, f.family,
                  COALESCE((SELECT b.host FROM brands b WHERE b.brand_id = f.final_id AND b.host <> ''),
                           (SELECT REGEXP_EXTRACT(s.official_url, '^(?:https?://)?([^/]+)', 1) FROM brand_status s WHERE s.brand_id = f.final_id),
                           (SELECT b.host FROM brands b JOIN mention_final m ON m.final_id = f.final_id JOIN mention_brand mb USING(call_id, rank)
                            WHERE b.brand_id = mb.brand_id AND b.host <> '' LIMIT 1)) AS host
           FROM brand_final f WHERE f.n_mentions >= ? AND f.family IN ('real','real_probable','changed','real_other_business')
           ORDER BY f.n_mentions DESC""", [min_mentions]).fetchall()
    return [dict(final_id=r[0], names=[re.sub(r"\s*\(.*?\)", "", r[1]).strip(), r[1]], host=r[4] or "", n=r[2]) for r in rows]


def import_rows(con, out_path: Path) -> dict:
    con.execute(SCHEMA)
    rows = {}
    for line in out_path.read_text(encoding="utf-8").splitlines():
        try:
            r = json.loads(line)
        except Exception:           # noqa: BLE001
            continue
        rows[r["final_id"]] = r
    for r in rows.values():
        con.execute("INSERT OR REPLACE INTO brand_enrich VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
                    [r["final_id"], r.get("qid"), r.get("label"), r.get("match_basis"), r.get("inception_year"), r.get("dissolved_year"),
                     r.get("employees"), r.get("listed"), r.get("country_qid"), r.get("parent_qids"), r.get("owned_by_qids"),
                     r.get("replaced_by_qids"), r.get("instance_of"), r.get("enwiki_title"), r.get("pageviews_monthly"), r["checked_at"]])
    return {"brands_checked": len(rows), "linked_to_wikidata": sum(1 for r in rows.values() if r.get("matched"))}
