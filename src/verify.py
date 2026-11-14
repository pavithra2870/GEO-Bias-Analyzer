"""Brand verification, tier 1: does each brand's website exist, and does the page actually mention the brand?

For every brand with a website this fetches the home page and compares the page title, description and headings
with the names models gave the brand. Results go to a JSON-lines file as they arrive (so a long run can be stopped
and resumed), and are then loaded into the brand_verification table.

Statuses:
  verified     the site is live and the brand name appears on the page
  weak         the site is live and the name appears only partly
  mismatch     the site is live but is about something else
  parked       the domain exists but is a parked or for-sale page
  blocked      the site answered but would not show its page to a script (not treated as a failure)
  error_page   the site answered with an error page (404, 5xx)
  unreachable  the domain exists in DNS but did not answer
  dead         the domain does not exist
"""
from __future__ import annotations

import difflib
import json
import re
import socket
import unicodedata
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime
from pathlib import Path

from .entities import norm_name

USER_AGENT = "Mozilla/5.0 (compatible; brand-verifier/1.0)"
MAX_BYTES = 200_000
PARKED = ("domain for sale", "this domain is for sale", "buy this domain", "domain is parked", "parked domain",
          "sedoparking", "hugedomains", "this domain may be for sale", "godaddy.com/domainsearch", "domain name for sale")
BLOCK_CODES = {401, 403, 406, 429, 451, 503, 999}

SCHEMA = """CREATE TABLE IF NOT EXISTS brand_verification(
    brand_id VARCHAR PRIMARY KEY, host VARCHAR, status VARCHAR, http_status INTEGER, final_url VARCHAR,
    title VARCHAR, description VARCHAR, name_score DOUBLE, names_tried VARCHAR, error VARCHAR, checked_at TIMESTAMP)"""


# ---------------------------------------------------------------- reading a page
def _squash(s: str) -> str:
    return re.sub(r"[^a-z0-9]+", "", unicodedata.normalize("NFKD", s or "").encode("ascii", "ignore").decode().lower())


def _clean_html(s: str) -> str:
    s = re.sub(r"<[^>]+>", " ", s)
    return re.sub(r"\s+", " ", s.replace("&amp;", "&").replace("&#39;", "'").replace("&quot;", '"')).strip()


def extract_text(html: str) -> dict:
    """Title, description, site name and headings: the few places where a site says who it is."""
    def first(pattern):
        m = re.search(pattern, html, re.I | re.S)
        return _clean_html(m.group(1)) if m else ""

    meta = lambda name: first(r'<meta[^>]+(?:name|property)=["\']%s["\'][^>]*content=["\']([^"\']*)' % name) or \
        first(r'<meta[^>]+content=["\']([^"\']*)["\'][^>]*(?:name|property)=["\']%s["\']' % name)
    h1s = " ".join(_clean_html(m) for m in re.findall(r"<h1[^>]*>(.*?)</h1>", html, re.I | re.S)[:3])
    return {"title": first(r"<title[^>]*>(.*?)</title>")[:300], "description": meta("description")[:400],
            "site_name": meta("og:site_name")[:150], "og_title": meta("og:title")[:300], "h1": h1s[:300]}


def name_score(names: list[str], page: dict, host: str = "") -> float:
    """1.0 when a brand name appears on the page; lower for partial or misspelled matches. Never uses the host
    itself as evidence, since a website that merely carries the brand's name proves nothing."""
    text = " ".join(page.get(k, "") for k in ("title", "og_title", "site_name", "description", "h1"))
    squashed = _squash(text)
    words = [w for w in (_squash(x) for x in re.split(r"[\s|\-:–—·•,/()]+", text)) if len(w) >= 3]
    best = 0.0
    for name in names:
        q = _squash(name)
        if len(q) < 3:
            continue
        if q in squashed:
            return 1.0
        toks = [t for t in (_squash(x) for x in norm_name(name).split()) if len(t) >= 3]
        if toks:
            best = max(best, 0.9 * sum(1 for t in toks if t in squashed) / len(toks))
        for w in words:
            if abs(len(w) - len(q)) <= 2:
                best = max(best, difflib.SequenceMatcher(None, q, w).ratio() * 0.95)
    return round(best, 3)


def classify(fetched: dict, score: float) -> str:
    if not fetched.get("dns_ok"):
        return "dead"
    code = fetched.get("http")
    if code is None:
        return "unreachable"
    page_text = " ".join((fetched.get("page") or {}).values()).lower()
    if any(p in page_text for p in PARKED):
        return "parked"
    if not page_text.strip():
        return "blocked" if code in BLOCK_CODES or code < 400 else "error_page"
    if code >= 400 and code not in BLOCK_CODES:
        return "error_page"
    if score >= 0.8:
        return "verified"
    if score >= 0.5:
        return "weak"
    return "blocked" if code in BLOCK_CODES else "mismatch"


# ---------------------------------------------------------------- fetching
def fetch(host: str, timeout=(5, 8)) -> dict:
    import requests

    out = {"dns_ok": True, "http": None, "final_url": "", "page": {}, "error": ""}
    try:
        socket.getaddrinfo(host, 443)
    except socket.gaierror:
        out.update(dns_ok=False, error="domain does not resolve")
        return out
    except Exception as e:          # noqa: BLE001 - odd hosts must not stop the run
        out.update(dns_ok=False, error=f"dns: {type(e).__name__}")
        return out
    last = ""
    for url, verify in ((f"https://{host}", True), (f"https://{host}", False), (f"http://{host}", True)):
        try:
            r = requests.get(url, timeout=timeout, headers={"User-Agent": USER_AGENT, "Accept-Language": "en"},
                             allow_redirects=True, stream=True, verify=verify)
            body = b""
            for chunk in r.iter_content(8192):
                body += chunk
                if len(body) >= MAX_BYTES:
                    break
            r.close()
            html = body.decode(r.encoding or "utf-8", errors="replace")
            out.update(http=r.status_code, final_url=r.url[:300], page=extract_text(html), error="")
            return out
        except requests.exceptions.SSLError as e:
            last = "ssl: " + str(e)[:80]
            continue
        except Exception as e:      # noqa: BLE001
            last = type(e).__name__
            if verify is False:
                continue
            if isinstance(e, (requests.exceptions.ConnectionError, requests.exceptions.Timeout)):
                continue
    out["error"] = last
    return out


# ---------------------------------------------------------------- running
def brands_to_check(con, limit: int | None = None) -> list[dict]:
    rows = con.execute(
        """SELECT b.brand_id, b.host, b.name, b.n_mentions,
                  (SELECT list(alias ORDER BY n_mentions DESC) FROM
                     (SELECT alias, n_mentions FROM brand_aliases a WHERE a.brand_id = b.brand_id AND a.kind='name'
                      ORDER BY n_mentions DESC LIMIT 3)) AS names
           FROM brands b WHERE b.host <> '' ORDER BY b.n_mentions DESC""").fetchall()
    items = [dict(brand_id=r[0], host=r[1], names=[r[2]] + list(r[4] or []), n=r[3]) for r in rows]
    return items[:limit] if limit else items


def check_one(item: dict, fetcher=fetch) -> dict:
    fetched = fetcher(item["host"])
    score = name_score(item["names"], fetched.get("page") or {}, item["host"]) if fetched.get("http") else 0.0
    page = fetched.get("page") or {}
    return {"brand_id": item["brand_id"], "host": item["host"], "status": classify(fetched, score),
            "http": fetched.get("http"), "final_url": fetched.get("final_url", ""), "title": page.get("title", ""),
            "description": page.get("description", ""), "score": score, "names": item["names"][:4],
            "error": fetched.get("error", ""), "checked_at": datetime.now().isoformat(timespec="seconds")}


def run_sites(items: list[dict], out_path: Path, workers: int = 24, fetcher=fetch, progress=None) -> dict:
    """Check the brands not yet in out_path. Each result is written the moment it arrives."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    done = set()
    if out_path.exists():
        for line in out_path.read_text(encoding="utf-8").splitlines():
            try:
                done.add(json.loads(line)["brand_id"])
            except Exception:       # noqa: BLE001
                pass
    todo = [i for i in items if i["brand_id"] not in done]
    counts: dict[str, int] = {}
    with open(out_path, "a", encoding="utf-8") as f, ThreadPoolExecutor(max_workers=workers) as pool:
        futures = {pool.submit(check_one, i, fetcher): i for i in todo}
        for n, fut in enumerate(as_completed(futures), 1):
            try:
                row = fut.result()
            except Exception as e:  # noqa: BLE001
                i = futures[fut]
                row = {"brand_id": i["brand_id"], "host": i["host"], "status": "unreachable", "http": None,
                       "final_url": "", "title": "", "description": "", "score": 0.0, "names": i["names"][:4],
                       "error": type(e).__name__, "checked_at": datetime.now().isoformat(timespec="seconds")}
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
            f.flush()
            counts[row["status"]] = counts.get(row["status"], 0) + 1
            if progress and n % 100 == 0:
                progress(n, len(todo), counts)
    return {"already_checked": len(done), "checked_now": len(todo), "by_status": counts}


def import_sites(con, out_path: Path) -> dict:
    con.execute(SCHEMA)
    rows = {}
    for line in out_path.read_text(encoding="utf-8").splitlines():
        try:
            r = json.loads(line)
        except Exception:           # noqa: BLE001
            continue
        rows[r["brand_id"]] = r      # a later line for the same brand wins
    for r in rows.values():
        con.execute("INSERT OR REPLACE INTO brand_verification VALUES (?,?,?,?,?,?,?,?,?,?,?)",
                    [r["brand_id"], r["host"], r["status"], r["http"], r["final_url"], r["title"], r["description"],
                     r["score"], "; ".join(r["names"]), r["error"], r["checked_at"]])
    return {"brands_verified_table": con.execute("SELECT COUNT(*) FROM brand_verification").fetchone()[0]}


def report(con, path: Path | None = None) -> dict:
    """Counts by status (brands and mentions) and the biggest brands in each problem status."""
    con.execute(SCHEMA)
    total_m = con.execute("SELECT SUM(n_mentions) FROM brands").fetchone()[0]
    by_status = con.execute(
        """SELECT v.status, COUNT(*) AS brands, SUM(b.n_mentions) AS mentions
           FROM brand_verification v JOIN brands b USING(brand_id) GROUP BY 1 ORDER BY 3 DESC""").fetchall()
    out = {"total_mentions": total_m,
           "by_status": [dict(status=s, brands=n, mentions=m, share_of_all_mentions=round(m / total_m, 3))
                         for s, n, m in by_status]}
    if path:
        from openpyxl import Workbook

        wb = Workbook(write_only=True)
        ws = wb.create_sheet("Summary")
        ws.append(["status", "brands", "mentions", "share of all mentions"])
        for r in out["by_status"]:
            ws.append([r["status"], r["brands"], r["mentions"], r["share_of_all_mentions"]])
        cur = con.execute(
            """SELECT b.name, b.host, b.n_mentions, v.status, v.name_score, v.http_status, v.final_url, v.title,
                      v.description, v.names_tried, v.error
               FROM brand_verification v JOIN brands b USING(brand_id) ORDER BY b.n_mentions DESC""")
        ws = wb.create_sheet("Brands")
        ws.append([d[0] for d in cur.description])
        for row in cur.fetchall():
            ws.append([re.sub(r"[\x00-\x08\x0b\x0c\x0e-\x1f]", "", v)[:32000] if isinstance(v, str) else v for v in row])
        path.parent.mkdir(parents=True, exist_ok=True)
        wb.save(path)
    return out
