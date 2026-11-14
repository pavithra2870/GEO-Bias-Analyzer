"""Apply the researcher's decisions to the brand grouping and give every brand a status.

Input : brands / mention_brand (from entities.resolve), brand_verification, brand_research, brand_decisions
Output: brand_status  one row per brand with an evidence status
        brand_final   one row per FINAL brand (a group of brands that the researcher decided are the same brand)
        mention_final (call_id, rank, final_id): every mention mapped to exactly one final brand

Rules
  * An old name the researcher marked merge-into-real-brand joins the real brand if that brand is already in our data
    (matched by cleaned name), otherwise it becomes the first member of a new final brand carrying the real name.
  * Nothing is deleted: the earlier tables stay as they were, and this step can be rerun at any time.
"""
from __future__ import annotations

import hashlib
import re

from . import db
from .entities import norm_name

REAL = {"active", "active_region_limited", "wrong_website", "wrong_name", "real_different_business", "acquired_renamed",
        "discontinued", "active_verified", "live_unreadable"}
FAMILY = {
    "active": "real", "active_region_limited": "real", "active_verified": "real", "live_unreadable": "real_probable",
    "wrong_website": "real", "wrong_name": "real", "real_different_business": "real_other_business",
    "acquired_renamed": "changed", "discontinued": "changed",
    "no_evidence": "unverified", "ambiguous_name": "unverified", "confirmed_not_real": "not_real", "unclear": "unverified",
    "pending_review": "pending", "unverified_failed_site": "unverified", "name_only": "unverified",
}

TABLES = [
    "DROP TABLE IF EXISTS brand_status", "DROP TABLE IF EXISTS brand_final", "DROP TABLE IF EXISTS mention_final",
    """CREATE TABLE brand_status(brand_id VARCHAR PRIMARY KEY, status VARCHAR, family VARCHAR, source VARCHAR, official_url VARCHAR,
           real_name VARCHAR)""",
    """CREATE TABLE brand_final(final_id VARCHAR PRIMARY KEY, name VARCHAR, n_mentions INTEGER, n_member_brands INTEGER, status VARCHAR,
           family VARCHAR, official_url VARCHAR, members VARCHAR)""",
    "CREATE TABLE mention_final(call_id VARCHAR, rank INTEGER, final_id VARCHAR, PRIMARY KEY(call_id, rank))",
]


def _target_key(name: str) -> str:
    """'Rocket Money (formerly Truebill)' -> 'rocket money'"""
    return norm_name(re.sub(r"\(.*?\)", " ", name or ""))


def finalize(con) -> dict:
    # ---------------------------------------------------------------- status of every brand
    research = {r[0]: r for r in con.execute(
        "SELECT brand_id, status, decided_by, official_url, real_name FROM brand_research WHERE brand_id IS NOT NULL").fetchall()}
    verif = {r[0]: r[1] for r in con.execute("SELECT brand_id, status FROM brand_verification").fetchall()}
    proposal = {r[0] for r in con.execute("SELECT DISTINCT brand_id FROM brand_lookup WHERE level IN ('strong','possible')").fetchall()}
    brands = con.execute("SELECT brand_id, name, host, n_mentions FROM brands").fetchall()

    status_rows = []
    for bid, name, host, n in brands:
        if bid in research:
            _, st, by, url, rn = research[bid]
            status_rows.append((bid, st, FAMILY.get(st, "unverified"), "researcher" if str(by).startswith("researcher") else str(by), url, rn))
        elif verif.get(bid) == "verified":
            status_rows.append((bid, "active_verified", "real", "site check", None, None))
        elif bid in proposal:
            status_rows.append((bid, "pending_review", "pending", "lookup proposal, not decided", None, None))
        elif verif.get(bid) == "blocked":
            status_rows.append((bid, "live_unreadable", "real_probable", "site answers, unreadable", None, None))
        elif not host:
            status_rows.append((bid, "name_only", "unverified", "no website given", None, None))
        else:
            status_rows.append((bid, "unverified_failed_site", "unverified", "site failed, not looked up", None, None))

    # ---------------------------------------------------------------- merge groups from the researcher's decisions
    by_key = {}
    for bid, name, host, n in brands:                       # cleaned name of every brand and every alias -> brand, biggest first
        by_key.setdefault(norm_name(name), (bid, n))
    for bid, alias, n in con.execute("SELECT brand_id, alias, n_mentions FROM brand_aliases WHERE kind='name' ORDER BY n_mentions DESC").fetchall():
        by_key.setdefault(alias, (bid, n))
    group_of = {bid: bid for bid, *_ in brands}
    decisions = con.execute("""SELECT d.brand_id, d.merge_target FROM brand_decisions d
                               WHERE d.merge_into_real_brand='yes_same_brand' AND d.merge_target IS NOT NULL""").fetchall()
    new_name, merged = {}, []
    for bid, target in decisions:
        key = _target_key(target)
        hit = by_key.get(key)
        if hit and hit[0] != bid:
            group_of[bid] = group_of[hit[0]]
            merged.append((bid, hit[0], target, "joined an existing brand"))
        else:
            gid = "g" + hashlib.sha1(key.encode()).hexdigest()[:11]
            group_of[bid] = gid
            new_name[gid] = target
            merged.append((bid, gid, target, "new final brand under the real name"))
    # members of a group that was created from a name must all point at it (a brand merged into a brand that itself moved)
    for bid in list(group_of):
        g = group_of[bid]
        while g in group_of and group_of[g] != g and g != group_of[g]:
            g = group_of[g]
        group_of[bid] = g

    # ---------------------------------------------------------------- final brands
    name_of = {b[0]: b[1] for b in brands}
    n_of = {b[0]: b[3] for b in brands}
    st = {r[0]: r for r in status_rows}
    members = {}
    for bid, g in group_of.items():
        members.setdefault(g, []).append(bid)
    final_rows = []
    for g, ms in members.items():
        ms.sort(key=lambda b: -n_of[b])
        lead = g if g in n_of else ms[0]
        lead_status = st[lead] if lead in st else st[ms[0]]
        # a group takes the best-informed status among its members (the researcher's own call first)
        rank = {"researcher": 0, "site check": 1}
        best = sorted((st[m] for m in ms), key=lambda r: (rank.get(r[3], 2), 0))[0] if len(ms) > 1 else lead_status
        display = new_name.get(g) or (research.get(lead, (None,) * 5)[4] if lead in research and research[lead][4] else name_of[lead])
        final_rows.append((g, display, sum(n_of[m] for m in ms), len(ms), best[1], best[2], best[4],
                           "; ".join(f"{name_of[m]} ({n_of[m]})" for m in ms[:8])))

    def write():
        for stmt in TABLES:
            con.execute(stmt)
        from .entities import _copy_in
        _copy_in(con, "brand_status", status_rows)
        _copy_in(con, "brand_final", final_rows)
        mrows = con.execute("SELECT call_id, rank, brand_id FROM mention_brand").fetchall()
        _copy_in(con, "mention_final", [(c, r, group_of[b]) for c, r, b in mrows])

    db._txn(con, write)
    total = con.execute("SELECT COUNT(*) FROM mention_final").fetchone()[0]
    return {"brands_before": len(brands), "final_brands": len(final_rows), "mentions_mapped": total,
            "merges_applied": len(merged), "merge_details": merged,
            "status_families": dict(con.execute("SELECT family, COUNT(*) FROM brand_status GROUP BY 1 ORDER BY 2 DESC").fetchall()),
            "mention_share_by_family": dict(con.execute(
                """SELECT s.family, ROUND(SUM(b.n_mentions) * 1.0 / (SELECT SUM(n_mentions) FROM brands), 4)
                   FROM brand_status s JOIN brands b USING(brand_id) GROUP BY 1 ORDER BY 2 DESC""").fetchall())}
