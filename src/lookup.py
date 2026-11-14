"""Brand verification, tier 2: find the real brand behind a name that failed tier 1.

Looks each brand up in two public sources and stores what it found as a PROPOSAL with its evidence. Nothing here
changes how brands are grouped; a later step decides which proposals to apply.

  Wikidata       companies and well-known brands: real name, official website, founding year
  App Store      apps: real app name, developer, developer website (the search tolerates misspellings)

Levels: strong (name nearly identical and the source gives a real site or app), possible (similar name),
none (nothing close). A real brand under a misspelled name shows up as a strong match with a different spelling.
"""
from __future__ import annotations

import difflib
import json
import re
import threading
import time
import unicodedata
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime
from pathlib import Path

USER_AGENT = "brand-verifier/1.0 (research script)"
WIKIDATA = "https://www.wikidata.org/w/api.php"
ITUNES = "https://itunes.apple.com/search"
STRONG, POSSIBLE = 0.98, 0.78      # strong = the name is (almost) identical; a misspelling is only ever 'possible'
GOOD_WORDS = ("company", "software", "application", "app", "bank", "brand", "service", "platform", "commerce",
              "startup", "corporation", "website", "fintech", "retailer", "marketplace", "payment", "tool", "crm",
              "accounting", "budget", "finance", "online", "mobile")
BAD_WORDS = ("film", "album", "song", "episode", "human", "footballer", "politician", "novel", "character", "village",
             "river", "singer", "actor", "television", "band", "species", "mountain", "city in")

SCHEMA = """CREATE TABLE IF NOT EXISTS brand_lookup(
    brand_id VARCHAR, source VARCHAR, query VARCHAR, cand_name VARCHAR, cand_id VARCHAR, cand_url VARCHAR,
    cand_desc VARCHAR, sim DOUBLE, level VARCHAR, evidence VARCHAR, checked_at TIMESTAMP,
    PRIMARY KEY(brand_id, source))"""


def squash(s: str) -> str:
    return re.sub(r"[^a-z0-9]+", "", unicodedata.normalize("NFKD", s or "").encode("ascii", "ignore").decode().lower())


def similarity(names: list[str], label: str) -> float:
    """How alike a brand name and a candidate's name are. App titles carry a subtitle ("Monefy: Budget Tracker"),
    so the part before the first colon or dash is compared as well as the whole title."""
    labels = [label] + [h for h in [re.split(r"\s[-–—|]\s|:\s", label or "", maxsplit=1)[0]] if h and h != label]
    best = 0.0
    for n in names:
        s = squash(n)
        for lab in labels:
            q = squash(lab)
            if s and q:
                best = max(best, 1.0 if s == q else difflib.SequenceMatcher(None, s, q).ratio())
    return round(best, 3)


def host_of(url: str) -> str:
    u = re.sub(r"^[a-z][a-z0-9+.-]*://", "", (url or "").strip().lower())
    return re.split(r"[/?#:]", u, maxsplit=1)[0].removeprefix("www.")


APP_GENRES = {"finance", "business", "shopping", "productivity"}    # the kinds of app these brands can be
_GOOD = re.compile(r"(" + "|".join(GOOD_WORDS) + r")")
_BAD = re.compile(r"(" + "|".join(re.escape(w) for w in BAD_WORDS) + r")")


def grade(sim: float, source: str, desc: str, url: str, brand_host: str, genre: str = "") -> str:
    """Strong needs a near-identical name AND a reason to believe it is the right kind of thing: an app must sit in
    a fitting store category, and a Wikidata item must be described as a company, service or similar."""
    d = (desc or "").lower()
    same_site = bool(url) and host_of(url) == brand_host
    if _BAD.search(d) and not same_site:
        return "possible" if sim >= POSSIBLE else "none"
    if same_site and sim >= POSSIBLE:
        return "strong"
    if sim >= STRONG:
        if source == "itunes" and (genre or "").lower() in APP_GENRES:
            return "strong"
        if source == "wikidata" and (_GOOD.search(d) or bool(url)):
            return "strong"
    return "possible" if sim >= POSSIBLE else "none"


# ---------------------------------------------------------------- the two sources
class Throttle:
    """At most one call per `interval` seconds across all threads."""

    def __init__(self, interval: float):
        self.interval, self.lock, self.next = interval, threading.Lock(), 0.0

    def wait(self):
        with self.lock:
            now = time.time()
            delay = max(0.0, self.next - now)
            self.next = max(now, self.next) + self.interval
        if delay:
            time.sleep(delay)


def _get(url: str, params: dict, timeout=40, tries: int = 3):
    """GET with retries: public APIs are sometimes slow or briefly refuse. A rate-limit answer on the App Store is
    raised at once so the caller can stop; other trouble is retried with a growing pause."""
    import requests
    last = None
    for attempt in range(tries):
        try:
            r = requests.get(url, params=params, timeout=timeout, headers={"User-Agent": USER_AGENT})
        except (requests.exceptions.Timeout, requests.exceptions.ConnectionError) as e:
            last = e
            time.sleep(2 ** attempt)
            continue
        if r.status_code in (403, 429):
            if "itunes" in url:
                raise RuntimeError(f"rate limited ({r.status_code})")
            last = RuntimeError(f"rate limited ({r.status_code})")
            time.sleep(5 * (attempt + 1))
            continue
        if r.status_code >= 500:
            last = RuntimeError(f"server error {r.status_code}")
            time.sleep(2 ** attempt)
            continue
        r.raise_for_status()
        return r.json()
    raise RuntimeError(f"gave up after {tries} tries: {type(last).__name__}")


def wikidata_candidates(name: str, get=_get) -> list[dict]:
    found = get(WIKIDATA, {"action": "wbsearchentities", "search": name, "language": "en", "uselang": "en",
                           "type": "item", "limit": 5, "format": "json"}).get("search", [])
    if not found:
        return []
    ids = "|".join(x["id"] for x in found)
    ents = get(WIKIDATA, {"action": "wbgetentities", "ids": ids, "props": "claims", "format": "json"}).get("entities", {})
    out = []
    for x in found:
        claims = (ents.get(x["id"]) or {}).get("claims", {})
        site = ""
        for c in claims.get("P856", []):
            site = ((c.get("mainsnak") or {}).get("datavalue") or {}).get("value", "") or site
        year = ""
        for c in claims.get("P571", []):
            t = ((c.get("mainsnak") or {}).get("datavalue") or {}).get("value", {}).get("time", "")
            m = re.match(r"[+-](\d{4})", t or "")
            year = m.group(1) if m else year
        out.append(dict(name=x.get("label", ""), id=x["id"], url=site, desc=x.get("description", ""),
                        extra=f"founded {year}" if year else ""))
    return out


def itunes_candidates(name: str, get=_get, country: str = "us") -> list[dict]:
    res = get(ITUNES, {"term": name, "entity": "software", "limit": 5, "country": country}).get("results", [])
    return [dict(name=r.get("trackName", ""), id=str(r.get("trackId", "")), url=r.get("sellerUrl", "") or "",
                 genre=r.get("primaryGenreName", ""),
                 desc=f"{r.get('primaryGenreName', '')} app by {r.get('sellerName', '')}".strip(),
                 extra=f"genre: {r.get('primaryGenreName', '')}; {r.get('trackViewUrl', '')}") for r in res]


def best_candidate(item: dict, source: str, cands: list[dict]) -> dict:
    """The brand's own name counts fully; its other name variants count a little less, so a stray variant such as
    'Wallet' cannot confirm the wrong app. When several different candidates carry the name equally well the result
    is at most 'possible' and says so, because picking one would be a guess."""
    names = item["names"]
    scored = []
    for c in cands:
        sim = max(similarity(names[:1], c["name"]), 0.9 * similarity(names[1:], c["name"]))
        if c.get("url") and host_of(c["url"]) == item["host"]:
            sim = max(sim, 0.95)               # the candidate's own website is the one the model gave
        scored.append((sim, c))
    if not scored:
        return {"level": "none", "sim": 0.0}
    rivals = {c["id"] for sim, c in scored if sim >= STRONG}
    best = None
    for sim, c in scored:
        lvl = grade(sim, source, c.get("desc", ""), c.get("url", ""), item["host"], c.get("genre", ""))
        same_site = bool(c.get("url")) and host_of(c["url"]) == item["host"]
        extra = c.get("extra", "")
        if lvl == "strong" and not same_site and len(rivals) >= 2:
            lvl, extra = "possible", f"ambiguous: {len(rivals)} candidates share this name; " + extra
        rank = ({"strong": 2, "possible": 1, "none": 0}[lvl], sim)
        if best is None or rank > best[0]:
            best = (rank, dict(c, sim=round(sim, 3), level=lvl, extra=extra))
    return best[1]


# ---------------------------------------------------------------- running
def brands_to_look_up(con, min_failed: int = 2, min_blocked: int = 5) -> list[dict]:
    rows = con.execute(
        """SELECT b.brand_id, b.host, b.name, b.n_mentions, v.status,
                  (SELECT list(alias ORDER BY n_mentions DESC) FROM
                     (SELECT alias, n_mentions FROM brand_aliases a WHERE a.brand_id = b.brand_id AND a.kind='name'
                      ORDER BY n_mentions DESC LIMIT 3)) AS names
           FROM brands b JOIN brand_verification v USING(brand_id)
           WHERE (v.status IN ('dead','mismatch','unreachable','weak','error_page','parked') AND b.n_mentions >= ?)
              OR (v.status = 'blocked' AND b.n_mentions >= ?)
           ORDER BY b.n_mentions DESC""", [min_failed, min_blocked]).fetchall()
    out = []
    for bid, host, name, n, status, names in rows:
        all_names = [name] + [a for a in (names or []) if squash(a) != squash(name)]
        out.append(dict(brand_id=bid, host=host, names=all_names[:2], n=n, status=status))
    return out


def look_up_one(item: dict, source: str, fetcher) -> dict:
    cands, errors = [], ""
    for name in item["names"]:
        try:
            cands += fetcher(name)
        except Exception as e:      # noqa: BLE001
            errors = str(e)[:100]
            if "rate limited" in errors:
                raise
    best = best_candidate(item, source, cands)
    return {"brand_id": item["brand_id"], "source": source, "query": " | ".join(item["names"]),
            "best": best, "n_candidates": len(cands), "error": errors,
            "checked_at": datetime.now().isoformat(timespec="seconds")}


def run_lookup(items: list[dict], out_path: Path, wiki_fetch=wikidata_candidates, itunes_fetch=itunes_candidates,
               itunes_interval: float = 3.0, wiki_interval: float = 0.4, workers: int = 3, progress=None, sources=("wikidata", "itunes")) -> dict:
    """Look up every brand not yet in out_path. Wikidata runs in parallel; the app store runs one call at a time
    (it throttles at about 20 a minute) and stops early if it starts refusing."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    done = set()
    if out_path.exists():
        for line in out_path.read_text(encoding="utf-8").splitlines():
            try:
                r = json.loads(line)
                done.add((r["brand_id"], r["source"]))
            except Exception:       # noqa: BLE001
                pass
    lock = threading.Lock()
    counts = {"wikidata": 0, "itunes": 0}
    failed = {"wikidata": 0, "itunes": 0}
    wiki_throttle = Throttle(wiki_interval)
    stop_itunes = threading.Event()
    throttle = Throttle(itunes_interval)

    def save(f, row):
        with lock:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
            f.flush()

    def wiki_job(i):
        wiki_throttle.wait()
        return look_up_one(i, "wikidata", wiki_fetch)

    def itunes_loop(f):
        failures = 0
        for i in items:
            if stop_itunes.is_set() or ("itunes" not in sources):
                return
            if (i["brand_id"], "itunes") in done or i["status"] == "blocked":     # blocked sites are real: skip apps
                continue
            throttle.wait()
            try:
                row = look_up_one(i, "itunes", lambda n: itunes_fetch(n))
                failures = 0
            except Exception as e:      # noqa: BLE001
                failed["itunes"] += 1
                failures += 1
                if failures >= 3:
                    save(f, {"brand_id": i["brand_id"], "source": "itunes", "query": "", "best": {"level": "none", "sim": 0.0},
                             "n_candidates": 0, "error": "stopped: " + str(e)[:80], "checked_at": datetime.now().isoformat()})
                    stop_itunes.set()
                    return
                time.sleep(30)
                continue
            save(f, row)
            counts["itunes"] += 1

    with open(out_path, "a", encoding="utf-8") as f:
        t = threading.Thread(target=itunes_loop, args=(f,), daemon=True)
        t.start()
        if "wikidata" in sources:
            todo = [i for i in items if (i["brand_id"], "wikidata") not in done]
            with ThreadPoolExecutor(max_workers=workers) as pool:
                futs = {pool.submit(wiki_job, i): i for i in todo}
                for n, fut in enumerate(as_completed(futs), 1):
                    try:
                        save(f, fut.result())
                        counts["wikidata"] += 1
                    except Exception:   # noqa: BLE001
                        failed["wikidata"] += 1     # nothing is saved, so the next run tries this brand again
                    if progress and n % 50 == 0:
                        progress(n, len(todo), counts)
        t.join()
    return {"already_done": len(done), "looked_up_now": dict(counts), "failed_will_retry_next_run": dict(failed),
            "app_store_stopped_early": stop_itunes.is_set()}


def import_lookup(con, out_path: Path) -> dict:
    con.execute(SCHEMA)
    rows = {}
    for line in out_path.read_text(encoding="utf-8").splitlines():
        try:
            r = json.loads(line)
        except Exception:           # noqa: BLE001
            continue
        if str(r.get("error", "")).startswith("stopped"):
            continue
        rows[(r["brand_id"], r["source"])] = r
    for (bid, src), r in rows.items():
        b = r["best"]
        con.execute("INSERT OR REPLACE INTO brand_lookup VALUES (?,?,?,?,?,?,?,?,?,?,?)",
                    [bid, src, r["query"], b.get("name", ""), b.get("id", ""), b.get("url", ""), b.get("desc", ""),
                     b.get("sim", 0.0), b.get("level", "none"), b.get("extra", ""), r["checked_at"]])
    return {"lookups_in_table": con.execute("SELECT COUNT(*) FROM brand_lookup").fetchone()[0]}


def report(con, path: Path | None = None) -> dict:
    con.execute(SCHEMA)
    rows = con.execute(
        """SELECT b.name, b.host, b.n_mentions, v.status, l.source, l.cand_name, l.cand_url, l.sim, l.level,
                  l.cand_desc, l.evidence, l.cand_id
           FROM brand_lookup l JOIN brands b USING(brand_id) JOIN brand_verification v USING(brand_id)
           ORDER BY b.n_mentions DESC, l.sim DESC""").fetchall()
    best = {}
    for r in rows:
        key = (r[0], r[1])
        rank = ({"strong": 2, "possible": 1, "none": 0}[r[8]], r[7])
        if key not in best or rank > best[key][0]:
            best[key] = (rank, r)
    picks = [v[1] for v in best.values()]
    by_level = {}
    for r in picks:
        d = by_level.setdefault(r[8], {"brands": 0, "mentions": 0})
        d["brands"] += 1
        d["mentions"] += r[2]
    summary = {"brands_looked_up": len(picks), "by_best_level": by_level}
    if path:
        from openpyxl import Workbook
        wb = Workbook(write_only=True)
        ws = wb.create_sheet("Proposals")
        ws.append(["brand", "website_we_have", "mentions", "site_check", "found_in", "proposed_name", "proposed_website",
                   "name_similarity", "level", "description", "evidence", "source_id", "decision", "note"])
        for r in sorted(picks, key=lambda r: -r[2]):
            ws.append([re.sub(r"[\x00-\x08\x0b\x0c\x0e-\x1f]", "", str(v))[:500] if isinstance(v, str) else v for v in r] + ["", ""])
        path.parent.mkdir(parents=True, exist_ok=True)
        wb.save(path)
    return summary
