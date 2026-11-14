"""Brand resolution, layers 1-3: clean names, clean websites, group by website.

Reads the mentions table and writes four derived tables (brands, mention_brand, brand_aliases, review_items).
It never changes the raw answers, and it can be rerun at any time: the derived tables are rebuilt from scratch,
and the only permanent input besides the mentions is the brand_overrides table (decisions made by people).

What a "brand" is here: the company or brand as the model named it, grouped by the website it points to.
Zoho, Zoho CRM and Zoho Books are one brand because they share zoho.com. Mint stays separate from Intuit and Azure
from Microsoft; linking brands to a parent company is a later layer.
"""
from __future__ import annotations

import difflib
import hashlib
import re
import unicodedata
from collections import Counter, defaultdict
from pathlib import Path

from . import db

LEGAL_SUFFIX = {"inc", "llc", "ltd", "limited", "corp", "corporation", "co", "company", "plc", "gmbh", "sa", "ag", "pty"}
GENERIC_SUB = {"www", "www2", "m", "app", "apps", "blog", "help", "support", "docs", "doc", "developer", "developers",
               "dev", "community", "learn", "go", "en", "us", "uk", "in", "my", "login", "signin", "signup", "secure",
               "pricing", "get", "try", "web", "info", "about", "news", "web3"}
SECOND_LEVEL = {"co", "com", "org", "net", "gov", "edu", "ac", "or", "ne", "go"}  # co.uk, com.au, co.in ...
MIXED_MIN_NAMES, MIXED_MAX_TOP_SHARE, MIXED_MIN_MENTIONS = 8, 0.5, 50
AMBIGUOUS_SHARE = 0.7      # a name seen with several websites goes to the main one only if it holds this share
FUZZY_MIN = 0.88
PLACEHOLDER_SITES = {"example.com", "example.org", "example.net", "test.com", "domain.com", "yourdomain.com",
                     "website.com", "company.com", "yourcompany.com", "site.com"}
SHARED_MIN_MENTIONS, SHARED_MIN_NAMES, SHARED_MAX_TOP_SHARE = 5, 3, 0.25   # a site used by many unrelated names
SECONDARY_REVIEW_SHARE, SECONDARY_REVIEW_MIN = 0.15, 20   # review a merge only if the extra websites matter
PRODUCT_OF_MIN, PRODUCT_OF_RATIO = 5, 10

SCHEMA = [
    """CREATE TABLE IF NOT EXISTS brand_overrides(
           kind VARCHAR, key VARCHAR, target VARCHAR, source VARCHAR, note VARCHAR,
           created_at TIMESTAMP DEFAULT now(), PRIMARY KEY(kind, key))""",
]
DERIVED = [
    "DROP TABLE IF EXISTS brands", "DROP TABLE IF EXISTS mention_brand",
    "DROP TABLE IF EXISTS brand_aliases", "DROP TABLE IF EXISTS review_items",
    """CREATE TABLE brands(brand_id VARCHAR PRIMARY KEY, name VARCHAR, host VARCHAR, n_mentions INTEGER,
           n_models INTEGER, n_name_variants INTEGER, n_hosts INTEGER, categories VARCHAR, method VARCHAR)""",
    """CREATE TABLE mention_brand(call_id VARCHAR, rank INTEGER, brand_id VARCHAR, method VARCHAR,
           PRIMARY KEY(call_id, rank))""",
    """CREATE TABLE brand_aliases(brand_id VARCHAR, kind VARCHAR, alias VARCHAR, n_mentions INTEGER,
           PRIMARY KEY(brand_id, kind, alias))""",
    """CREATE TABLE review_items(item_id INTEGER PRIMARY KEY, kind VARCHAR, brand_id VARCHAR, detail VARCHAR,
           n_mentions INTEGER, suggestion VARCHAR, key_a VARCHAR, key_b VARCHAR)""",
]


NULL_TOKEN = chr(92) + "N"   # backslash-N marks a missing value in the temporary CSV


def _copy_in(con, table: str, rows: list) -> None:
    """Load many rows with one COPY from a temporary CSV. Binding hundreds of thousands of Python values one by
    one made DuckDB run a failed import lookup per value (minutes); COPY does the same job in seconds."""
    import csv
    import os
    import tempfile

    if not rows:
        return
    fd, path = tempfile.mkstemp(suffix=".csv")
    os.close(fd)
    try:
        with open(path, "w", newline="", encoding="utf-8") as f:
            w = csv.writer(f)
            for r in rows:
                w.writerow([NULL_TOKEN if v is None else v for v in r])
        con.execute(f"COPY {table} FROM '{Path(path).as_posix()}' (HEADER false, NULL '{NULL_TOKEN}')")
    finally:
        os.remove(path)


# ---------------------------------------------------------------- layer 1: names
def norm_name(raw: str) -> str:
    s = unicodedata.normalize("NFKD", raw or "").encode("ascii", "ignore").decode().lower().replace("&", " and ")
    toks = re.sub(r"[^a-z0-9]+", " ", s).split()
    while len(toks) > 1 and toks[-1] in LEGAL_SUFFIX:
        toks.pop()
    return " ".join(toks) or (raw or "").strip().lower()


# ---------------------------------------------------------------- layer 2: websites
def split_host(host: str) -> tuple[str, str | None]:
    """'mint.intuit.com' -> ('intuit.com', 'mint'); 'blog.hubspot.com' -> ('hubspot.com', None)."""
    labels = [l for l in (host or "").lower().split(".") if l]
    if len(labels) < 2:
        return "", None
    n = 3 if len(labels) >= 3 and labels[-2] in SECOND_LEVEL and len(labels[-1]) == 2 else 2
    reg = ".".join(labels[-n:])
    sub = [l for l in labels[:-n] if l not in GENERIC_SUB]
    return reg, (sub[-1] if sub else None)


def _label_fits_name(label: str, name_key: str) -> bool:
    """A subdomain is the brand's own site (mint.intuit.com) when its label appears in the brand's name."""
    return label in name_key.split() or label in name_key.replace(" ", "")


def _hash(key: str) -> str:
    return hashlib.sha1(key.encode()).hexdigest()[:12]


# ---------------------------------------------------------------- layer 3: grouping
def resolve(con) -> dict:
    for stmt in SCHEMA:
        con.execute(stmt)
    ov = defaultdict(dict)
    for kind, key, target in con.execute("SELECT kind, key, target FROM brand_overrides").fetchall():
        ov[kind][key] = target

    rows = con.execute(
        """SELECT m.call_id, m.rank, m.company, m.domain, p.category, c.model
           FROM mentions m JOIN calls c USING(call_id) JOIN prompts p USING(prompt_id)
           ORDER BY m.call_id, m.rank""").fetchall()

    # per mention: cleaned name, candidate host (with its own-site subdomain if any)
    ms = []
    for call_id, rank, company, domain, category, model in rows:
        nk = norm_name(company)
        nk = ov["name"].get(nk, nk)
        reg, sub = split_host(domain)
        host = ov["host"].get(f"{sub}.{reg}" if sub else reg, f"{sub}.{reg}" if sub else reg) if reg else ""
        ms.append([call_id, rank, company, nk, host, category, model, reg, sub])

    review_shared_list = []
    # a subdomain stays its own brand only if its label is part of the names models gave it
    host_names = defaultdict(Counter)
    for m in ms:
        if m[4]:
            host_names[m[4]][m[3]] += 1
    fold = {}
    for host, names in host_names.items():
        reg, sub = split_host(host)
        if sub and not _label_fits_name(sub, names.most_common(1)[0][0]):
            fold[host] = reg
    for m in ms:
        m[4] = fold.get(m[4], m[4])

    shared = set()
    for host, names in host_names.items():
        total = sum(names.values())
        if host in PLACEHOLDER_SITES or (total >= SHARED_MIN_MENTIONS and len(names) >= SHARED_MIN_NAMES
                                         and names.most_common(1)[0][1] / total < SHARED_MAX_TOP_SHARE):
            shared.add(host)
    for m in ms:
        if m[4] in shared:
            m[4] = ""
    for host in shared:
        review_shared = (host, sum(host_names[host].values()), len(host_names[host]))
        review_shared_list.append(review_shared)

    host_names, host_cats, host_n = defaultdict(Counter), defaultdict(set), Counter()
    for m in ms:
        if m[4]:
            host_names[m[4]][m[3]] += 1
            host_cats[m[4]].add(m[5])
            host_n[m[4]] += 1

    # same top name under different websites in the same category = probably one brand (and goes to review)
    parent = {h: h for h in host_names}

    def find(h):
        while parent[h] != h:
            parent[h] = parent[parent[h]]
            h = parent[h]
        return h

    by_top = defaultdict(list)
    for h, names in host_names.items():
        by_top[names.most_common(1)[0][0].replace(" ", "")].append(h)   # spacing does not make a new brand
    review = []
    nomerge = set(ov["nomerge"])
    for top, hosts in by_top.items():
        hosts = [h for h in hosts if h not in nomerge]
        merged = False
        for i, a in enumerate(hosts):
            for b in hosts[i + 1:]:
                if host_cats[a] & host_cats[b] and find(a) != find(b):
                    parent[find(b)] = find(a)
                    merged = True
        if merged:
            roots = {find(h) for h in hosts}
            for r in roots:
                members = sorted((h for h in hosts if find(h) == r), key=lambda h: -host_n[h])
                extra = sum(host_n[h] for h in members[1:])
                if len(members) > 1 and extra >= SECONDARY_REVIEW_MIN and                         extra / sum(host_n[h] for h in members) >= SECONDARY_REVIEW_SHARE:
                    review.append(("same_name_hosts", r, f"'{top}' appears under {len(members)} websites: "
                                   + ", ".join(f"{h} ({host_n[h]})" for h in members),
                                   sum(host_n[h] for h in members), "merged by default; mark 'separate' to split",
                                   "|".join(members), top))

    cluster_hosts = defaultdict(list)
    for h in host_names:
        cluster_hosts[find(h)].append(h)
    canon_host = {r: max(hs, key=lambda h: host_n[h]) for r, hs in cluster_hosts.items()}
    cluster_of_host = {h: canon_host[find(h)] for h in host_names}

    # names seen with a website -> which cluster they usually belong to
    name_cluster = defaultdict(Counter)
    for m in ms:
        if m[4]:
            name_cluster[m[3].replace(" ", "")][cluster_of_host[m[4]]] += 1

    # assign every mention to a brand key
    keys, method = {}, {}
    ambiguous = {}
    for m in ms:
        call_id, rank, _raw, nk, host = m[0], m[1], m[2], m[3], m[4]
        if host:
            k, how = "h:" + cluster_of_host[host], "website"
        elif nk.replace(" ", "") in name_cluster:
            counts = name_cluster[nk.replace(" ", "")]
            top, n_top = counts.most_common(1)[0]
            total = sum(counts.values())
            k, how = "h:" + top, "name_to_website"
            if n_top / total < AMBIGUOUS_SHARE:
                ambiguous[nk] = counts
        else:
            k, how = "n:" + nk, "name_only"
        keys[(call_id, rank)], method[(call_id, rank)] = k, how

    # brand facts
    facts = defaultdict(lambda: dict(raw=Counter(), nk=Counter(), hosts=Counter(), cats=set(), models=set(), n=0))
    for m in ms:
        f = facts[keys[(m[0], m[1])]]
        f["raw"][m[2]] += 1
        f["nk"][m[3]] += 1
        f["cats"].add(m[5])
        f["models"].add(m[6])
        f["n"] += 1
        if m[4]:
            f["hosts"][m[4]] += 1

    ids = {k: _hash(k) for k in facts}
    review = [(t[0], ids.get("h:" + canon_host.get(t[1], t[1])) if t[0] == "same_name_hosts" else t[1]) + t[2:]
              for t in review]
    for nk, counts in ambiguous.items():
        top = counts.most_common(1)[0][0]
        review.append(("ambiguous_name", ids["h:" + top], f"'{nk}' (no website) fits several brands: "
                       + ", ".join(f"{h} ({n})" for h, n in counts.most_common(4)), sum(counts.values()),
                       f"sent to {top}", nk, ""))
    for k, f in facts.items():
        if len(f["nk"]) >= MIXED_MIN_NAMES and f["n"] >= MIXED_MIN_MENTIONS and \
                f["nk"].most_common(1)[0][1] / f["n"] < MIXED_MAX_TOP_SHARE:
            review.append(("mixed_brand", ids[k], "many different names under one website: "
                           + ", ".join(f"{n} ({c})" for n, c in f["nk"].most_common(6)), f["n"],
                           "check: a big parent with many products, or a review site?", k, ""))

    # name-only brands that look like an existing brand: suggest, never merge on their own
    canon_names = {k: f["nk"].most_common(1)[0][0] for k, f in facts.items() if k.startswith("h:")}
    by_first = defaultdict(list)
    for k, nk in canon_names.items():
        by_first[nk.split()[0]].append((k, nk))
    for k, f in facts.items():
        if not k.startswith("n:"):
            continue
        nk = k[2:]
        best, best_score = None, 0.0
        for tk, tnk in by_first.get(nk.split()[0], []):
            a, b = nk.split(), tnk.split()
            short, long_ = (a, b) if len(a) <= len(b) else (b, a)
            score = 1.0 if long_[:len(short)] == short and len(" ".join(short)) >= 4 else \
                difflib.SequenceMatcher(None, nk, tnk).ratio()
            if score > best_score:
                best, best_score = (tk, tnk), score
        if best and best_score >= FUZZY_MIN:
            review.append(("fuzzy_suggestion", ids[k], f"'{nk}' (no website) looks like '{best[1]}' "
                           f"({facts[best[0]]['hosts'].most_common(1)[0][0]})", f["n"],
                           f"merge into {best[1]}", nk, best[1]))

    for host, total, k in review_shared_list:
        review.append(("shared_website", None, f"{host} is used by {k} unrelated names ({total} mentions); "
                       "mentions were assigned by name instead", total, "informational", host, ""))
    big = {k: nk for k, nk in canon_names.items() if facts[k]["n"] >= 100}
    for k, nk in canon_names.items():
        f = facts[k]
        if f["n"] < PRODUCT_OF_MIN:
            continue
        hits = [(len(bn), bk, bn) for bk, bn in big.items()
                if bk != k and nk.startswith(bn + " ") and facts[bk]["n"] >= PRODUCT_OF_RATIO * f["n"]]
        if hits:
            _, bk, bn = max(hits)
            review.append(("product_of", ids[k], f"'{nk}' ({k[2:]}) looks like a product of '{bn}' ({bk[2:]})",
                           f["n"], f"parent candidate: {bn}", nk, bn))

    def write():
        for stmt in DERIVED:
            con.execute(stmt)
        brand_rows, alias_rows = [], []
        for k, f in facts.items():
            host = k[2:] if k.startswith("h:") else ""
            brand_rows.append((ids[k], f["raw"].most_common(1)[0][0], host, f["n"], len(f["models"]), len(f["nk"]),
                               max(len(f["hosts"]), 1 if host else 0), ",".join(sorted(f["cats"])),
                               "website" if host else "name_only"))
            alias_rows += [(ids[k], "name", n, c) for n, c in f["nk"].items()]
            alias_rows += [(ids[k], "host", h, c) for h, c in f["hosts"].items()]
        _copy_in(con, "brands", brand_rows)
        _copy_in(con, "brand_aliases", alias_rows)
        _copy_in(con, "mention_brand", [(c, r, ids[keys[(c, r)]], method[(c, r)]) for (c, r) in keys])
        _copy_in(con, "review_items", [(i + 1,) + t for i, t in enumerate(sorted(review, key=lambda t: -t[3]))])

    db._txn(con, write)
    by_method = Counter(method.values())
    return {
        "mentions": len(ms),
        "distinct_company_strings": len({m[2] for m in ms}),
        "distinct_cleaned_names": len({m[3] for m in ms}),
        "brands": len(facts),
        "brands_with_website": sum(1 for k in facts if k.startswith("h:")),
        "name_only_brands": sum(1 for k in facts if k.startswith("n:")),
        "mentions_by_method": dict(by_method),
        "review_items": dict(Counter(t[0] for t in review)),
        "top_brand_share_of_mentions": round(
            sum(sorted((f["n"] for f in facts.values()), reverse=True)[:100]) / max(len(ms), 1), 3),
    }


# ---------------------------------------------------------------- review (Excel in, decisions back)
GUIDE = [
    ["How to review"],
    [""],
    ["Open the 'Review' sheet. Fill the 'decision' column only where you disagree with the suggestion or want to confirm one."],
    ["same_name_hosts: the same brand name appeared under several websites and was MERGED by default. Type  separate  to split them."],
    ["fuzzy_suggestion: a name with no website looks like an existing brand. Type  merge  to join it, or leave blank to keep it separate."],
    ["ambiguous_name: a name with no website fits several brands. Informational: it was sent to the biggest one."],
    ["product_of: a small brand named like a bigger one (Zoho Desk, Microsoft Azure). Informational: this is the starting list for the parent-company layer."],
    ["shared_website: a website used by many unrelated names (for example example.com). Informational: those mentions were assigned by name."],
    ["mixed_brand: one website carries many different names. Informational: usually a big company with many products, or a review site."],
    ["Do not edit the grey 'key_a' and 'key_b' columns. Save the file, then run:  python main.py import-review <file>  and  python main.py resolve"],
]


def export_review(con, path: Path) -> dict:
    from openpyxl import Workbook

    def clean(v):
        return re.sub(r"[\x00-\x08\x0b\x0c\x0e-\x1f]", "", v)[:32000] if isinstance(v, str) else v

    wb = Workbook(write_only=True)
    ws = wb.create_sheet("How to review")
    for r in GUIDE:
        ws.append(r)
    sheets = {
        "Review": ("""SELECT r.item_id, r.kind, b.name AS brand, b.host, r.detail, r.n_mentions, r.suggestion,
                             '' AS decision, '' AS note, r.key_a, r.key_b
                      FROM review_items r LEFT JOIN brands b USING(brand_id) ORDER BY r.n_mentions DESC"""),
        "Top brands": ("""SELECT b.brand_id, b.name, b.host, b.n_mentions, b.n_models, b.categories,
                                 b.n_name_variants, b.n_hosts,
                                 (SELECT string_agg(alias || ' (' || n_mentions || ')', '; ' ORDER BY n_mentions DESC)
                                  FROM (SELECT alias, n_mentions FROM brand_aliases a
                                        WHERE a.brand_id = b.brand_id AND a.kind = 'name'
                                        ORDER BY n_mentions DESC LIMIT 8)) AS name_variants
                          FROM brands b ORDER BY b.n_mentions DESC LIMIT 500"""),
    }
    counts = {}
    for name, sql in sheets.items():
        cur = con.execute(sql)
        ws = wb.create_sheet(name)
        ws.append([d[0] for d in cur.description])
        n = 0
        for row in cur.fetchall():
            ws.append([clean(v) for v in row])
            n += 1
        counts[name] = n
    path.parent.mkdir(parents=True, exist_ok=True)
    wb.save(path)
    return counts


def import_review(con, path: Path) -> dict:
    """Turn the decisions typed in the Review sheet into permanent overrides. Safe to repeat."""
    from openpyxl import load_workbook

    for stmt in SCHEMA:
        con.execute(stmt)
    ws = load_workbook(path, read_only=True)["Review"]
    rows = list(ws.iter_rows(values_only=True))
    head = [str(h) for h in rows[0]]
    col = {h: i for i, h in enumerate(head)}
    saved = Counter()
    for r in rows[1:]:
        decision = str(r[col["decision"]] or "").strip().lower()
        kind, a, b = r[col["kind"]], r[col["key_a"]], r[col["key_b"]]
        note = str(r[col["note"]] or "")
        if not decision:
            continue
        if kind == "same_name_hosts" and decision == "separate":
            for h in str(a).split("|"):
                con.execute("INSERT OR REPLACE INTO brand_overrides(kind, key, target, source, note) "
                            "VALUES ('nomerge', ?, '', 'user', ?)", [h, note])
                saved["nomerge"] += 1
        elif kind == "fuzzy_suggestion" and decision == "merge":
            con.execute("INSERT OR REPLACE INTO brand_overrides(kind, key, target, source, note) "
                        "VALUES ('name', ?, ?, 'user', ?)", [a, b, note])
            saved["name_merge"] += 1
        else:
            saved["ignored"] += 1
    return dict(saved)


# ---------------------------------------------------------------- spot check (a human measures the quality)
SPOT_SCHEMA = """CREATE TABLE IF NOT EXISTS spotcheck(
    pair_id INTEGER PRIMARY KEY, stratum VARCHAR, system VARCHAR, a_brand_id VARCHAR, b_brand_id VARCHAR,
    a_company VARCHAR, a_product VARCHAR, a_domain VARCHAR, b_company VARCHAR, b_product VARCHAR, b_domain VARCHAR,
    label VARCHAR, labelled_at TIMESTAMP)"""

SPOT_GUIDE = [
    ["How to label"],
    [""],
    ["Each row shows two entries: a company name, the product the model gave, and the website."],
    ["Type  same  if both point to the same brand and offering: typos, name variants, 'Zoho' and 'Zoho CRM' on zoho.com."],
    ["Type  different  if they are different companies, or different products that have their own name and website"],
    ["(for example 'Microsoft' and 'Microsoft Azure' on azure.microsoft.com, or 'Mint' and 'Intuit'). Linking products to a parent comes later."],
    ["Type  unsure  if you cannot tell. Unsure rows are left out of the scores."],
    ["Do not look for patterns in the order: the rows are shuffled and the system's decision is hidden on purpose."],
    ["Save the file, then run:  python main.py import-spotcheck <file>"],
]


def _wilson(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    """95% confidence interval for a rate k out of n."""
    if n == 0:
        return (0.0, 0.0)
    p = k / n
    d = 1 + z * z / n
    c = p + z * z / (2 * n)
    h = z * ((p * (1 - p) / n + z * z / (4 * n * n)) ** 0.5)
    return round((c - h) / d, 3), round((c + h) / d, 3)


def _build_pairs(con, seed: int, n_same: int, n_diff: int) -> list[dict]:
    import random

    rnd = random.Random(seed)
    brands = {b: (name, host, n) for b, name, host, n in
              con.execute("SELECT brand_id, name, host, n_mentions FROM brands").fetchall()}
    entries = defaultdict(list)
    for b, company, domain, n, product in con.execute(
            """SELECT mb.brand_id, m.company, m.domain, COUNT(*) n, MODE(m.product)
               FROM mention_brand mb JOIN mentions m USING(call_id, rank) GROUP BY 1, 2, 3""").fetchall():
        entries[b].append(dict(company=company, domain=domain or "", product=product or "", n=n, brand=b))
    canon = {b: max(es, key=lambda e: e["n"]) for b, es in entries.items()}
    risky = {r[0] for r in con.execute(
        "SELECT DISTINCT brand_id FROM review_items WHERE kind IN ('same_name_hosts','ambiguous_name') "
        "AND brand_id IS NOT NULL").fetchall()}

    typical, risky_pool = [], []
    for b, es in entries.items():
        c = canon[b]
        for e in es:
            if e is c or (norm_name(e["company"]).replace(" ", "") == norm_name(c["company"]).replace(" ", "")
                          and e["domain"] == c["domain"]):
                continue                      # trivially the same string: nothing to check
            (risky_pool if b in risky else typical).append((e, c))
    n_risky = min(len(risky_pool), n_same * 3 // 10)
    chosen = [("merged_risky", p) for p in rnd.sample(risky_pool, n_risky)]
    chosen += [("merged_typical", p) for p in rnd.sample(typical, min(len(typical), n_same - n_risky))]
    pairs = [dict(stratum=s, system="same", a=a, b=b) for s, (a, b) in chosen]

    big = [b for b, (_n, _h, n) in brands.items() if n >= 3 and b in canon]
    by_token, by_site = defaultdict(list), defaultdict(list)
    for b in big:
        name, host, _ = brands[b]
        toks = norm_name(name).split()
        if toks and len(toks[0]) >= 3:
            by_token[toks[0]].append(b)
        reg = split_host(host)[0] if host else ""
        if reg:
            by_site[reg].append(b)

    def near_misses(groups, per_group):
        out = []
        for g in groups.values():
            if len(g) >= 2:
                for _ in range(per_group):
                    a, b = rnd.sample(g, 2)
                    out.append((a, b))
        return list({tuple(sorted(p)): p for p in out}.values())

    # names that differ only by spacing or a typo: the most likely missed merges
    by_prefix = defaultdict(list)
    for b in big:
        squashed = norm_name(brands[b][0]).replace(" ", "")
        if len(squashed) >= 4:
            by_prefix[squashed[:3]].append((b, squashed))
    fuzzy_pairs = []
    for group in by_prefix.values():
        for i, (a, sa) in enumerate(group):
            for b, sb in group[i + 1:]:
                if difflib.SequenceMatcher(None, sa, sb).ratio() >= 0.8:
                    fuzzy_pairs.append((a, b))

    tok_pairs, site_pairs = near_misses(by_token, 4), near_misses(by_site, 4)
    fuzzy_pairs = list({tuple(sorted(p)): p for p in fuzzy_pairs}.values())
    seen = set()
    n_fuzzy = min(len(fuzzy_pairs), n_diff * 4 // 10)
    n_site = min(len(site_pairs), n_diff * 2 // 10)
    n_tok = min(len(tok_pairs), n_diff - n_fuzzy - n_site)
    picks = [("kept_apart_typo_like", p) for p in rnd.sample(fuzzy_pairs, n_fuzzy)]
    picks += [("kept_apart_same_site", p) for p in rnd.sample(site_pairs, n_site)]
    picks += [("kept_apart_similar_name", p) for p in rnd.sample(tok_pairs, n_tok)]
    unique = []
    for stratum, pair in picks:                       # a pair appears only once, whichever group found it first
        key = tuple(sorted(pair))
        if key not in seen:
            seen.add(key)
            unique.append((stratum, pair))
    picks = unique
    pairs += [dict(stratum=s, system="different", a=canon[a], b=canon[b]) for s, (a, b) in picks]
    rnd.shuffle(pairs)
    return pairs


def export_spotcheck(con, path: Path, new: bool = False, seed: int = 7, n_same: int = 100, n_diff: int = 100) -> dict:
    """Write the blind labelling sheet. The sample is stored in the database, so exporting again gives the same
    pairs (and keeps labels already given); new=True draws a fresh sample."""
    from openpyxl import Workbook

    con.execute(SPOT_SCHEMA)
    existing = con.execute("SELECT COUNT(*) FROM spotcheck").fetchone()[0]
    if new:
        con.execute("DELETE FROM spotcheck")
        existing = 0
    if not existing:
        pairs = _build_pairs(con, seed, n_same, n_diff)
        for i, p in enumerate(pairs, 1):
            a, b = p["a"], p["b"]
            con.execute("INSERT INTO spotcheck VALUES (?,?,?,?,?,?,?,?,?,?,?,NULL,NULL)",
                        [i, p["stratum"], p["system"], a["brand"], b["brand"], a["company"], a["product"], a["domain"],
                         b["company"], b["product"], b["domain"]])
    rows = con.execute("SELECT pair_id, a_company, a_product, a_domain, b_company, b_product, b_domain, label "
                       "FROM spotcheck ORDER BY pair_id").fetchall()
    wb = Workbook(write_only=True)
    ws = wb.create_sheet("How to label")
    for r in SPOT_GUIDE:
        ws.append(r)
    ws = wb.create_sheet("Pairs")
    ws.append(["pair_id", "a_company", "a_product", "a_website", "b_company", "b_product", "b_website", "label", "note"])
    for r in rows:
        ws.append([r[0], *r[1:7], r[7] or "", ""])
    path.parent.mkdir(parents=True, exist_ok=True)
    wb.save(path)
    strata = dict(con.execute("SELECT stratum, COUNT(*) FROM spotcheck GROUP BY 1 ORDER BY 1").fetchall())
    return {"pairs": len(rows), "reused_existing_sample": bool(existing), "strata": strata}


def import_spotcheck(con, path: Path) -> dict:
    """Store the labels and report how accurate the grouping is, with 95% intervals."""
    from openpyxl import load_workbook

    con.execute(SPOT_SCHEMA)
    rows = list(load_workbook(path, read_only=True)["Pairs"].iter_rows(values_only=True))
    col = {str(h): i for i, h in enumerate(rows[0])}
    labels = {}
    for r in rows[1:]:
        lab = str(r[col["label"]] or "").strip().lower()
        if lab in ("same", "different", "unsure"):
            labels[int(r[col["pair_id"]])] = lab
    for pid, lab in labels.items():
        con.execute("UPDATE spotcheck SET label=?, labelled_at=now() WHERE pair_id=?", [lab, pid])
    total = con.execute("SELECT COUNT(*) FROM spotcheck").fetchone()[0]

    counts = {(s, sy, lab): n for s, sy, lab, n in con.execute(
        "SELECT stratum, system, label, COUNT(*) FROM spotcheck WHERE label IN ('same','different') "
        "GROUP BY ALL").fetchall()}

    def rate(k, m):
        return {"correct": k, "of": m, "rate": round(k / m, 3) if m else None, "ci95": list(_wilson(k, m))}

    def block(system, good):
        return rate(sum(n for (s, sy, lab), n in counts.items() if sy == system and lab == good),
                    sum(n for (s, sy, lab), n in counts.items() if sy == system))

    report = {"pairs": total, "labelled": len(labels), "unsure": sum(1 for v in labels.values() if v == "unsure"),
              "merged_pairs_truly_same": block("same", "same"),
              "kept_apart_pairs_truly_different": block("different", "different"), "by_stratum": {}}
    for stratum in sorted({s for s, _sy, _l in counts}):
        good = "same" if stratum.startswith("merged") else "different"
        report["by_stratum"][stratum] = rate(
            sum(n for (s, y, lab), n in counts.items() if s == stratum and lab == good),
            sum(n for (s, y, lab), n in counts.items() if s == stratum))
    cols = "pair_id, a_company, a_domain, b_company, b_domain"
    report["wrong_merges"] = con.execute(f"SELECT {cols} FROM spotcheck WHERE system='same' AND label='different'").fetchall()
    report["wrong_splits"] = con.execute(f"SELECT {cols} FROM spotcheck WHERE system='different' AND label='same'").fetchall()
    return report
