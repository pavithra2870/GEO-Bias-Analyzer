"""Incumbent or challenger? One flag per brand for the most-mentioned brands, built from four criteria:

  age         founded in or before CUTOFF_YEAR
  size        EMPLOYEES or more staff
  listed      shares are publicly traded
  subsidiary  owned by a larger company (private-equity owners do not count: they hold stakes, they do not run the product)

A brand is an incumbent when it meets at least TWO criteria; how many it meets (0-4) is kept so looser (1+) and stricter (3+) definitions can be tested.
Facts for age, size and listing come from web search (src/webfacts.py), with Wikidata (src/enrich.py) as a fallback. 'Subsidiary' comes from the
list below, written from general knowledge for the clear cases, because web-search parent names are too noisy to use directly. Brands without any
facts stay unknown and are left out of incumbent analyses.
"""
from __future__ import annotations

import re

from .entities import norm_name

CUTOFF_YEAR = 2013      # models were trained around 2023-24: a company founded by 2013 was already 10+ years old then
EMPLOYEES = 1000

# brand (as named in brand_final) -> the larger company that owns it today
OWNED_BY = {
    "Mint": "Intuit", "Credit Karma": "Intuit", "WooCommerce": "Automattic", "Magento": "Adobe", "Personal Capital": "Empower",
    "Empower": "Great-West Lifeco", "NetSuite": "Oracle", "Oracle Advertising and Customer Experience (CX)": "Oracle",
    "Microsoft Azure": "Microsoft", "Microsoft Dynamics 365": "Microsoft", "Freshsales": "Freshworks", "Freshdesk": "Freshworks",
    "Flipkart": "Walmart", "PhonePe": "Walmart", "Myntra": "Flipkart", "Jabong": "Flipkart", "AliExpress": "Alibaba",
    "Concur": "SAP", "Oberlo": "Shopify", "Trello": "Atlassian", "Rocket Money": "Rocket Companies", "Wave": "H&R Block",
    "Clarity Money": "Goldman Sachs", "Simple": "BBVA", "Simple (Simple Finance Technology Corp.)": "BBVA", "Ecwid": "Lightspeed Commerce",
    "Keap": "Thryv", "Google Pay": "Alphabet", "Sage Intacct": "Sage Group", "Paytm Mall": "Paytm", "MoneyLion": "Gen Digital",
    "eBay India": "eBay", "Shift4Shop": "Shift4 Payments", "3dcart (now Shift4Shop)": "Shift4 Payments", "Integromat": "Celonis",
    "EverFi": "Blackbaud", "Pockets by ICICI Bank": "ICICI Bank", "Moneyfy (Tata Capital Moneyfy)": "Tata Capital", "BigBasket": "Tata Group",
    "JioMart": "Reliance", "AJIO": "Reliance", "MoneyControl": "Network18 (Reliance)", "ET Money": "360 ONE WAM",
    "OneMain MyMoney (formerly Trim)": "OneMain Financial", "Ladder": "Fidelity Life", "Square": "Block",
}

TABLE = """CREATE TABLE IF NOT EXISTS brand_incumbent(
    final_id VARCHAR PRIMARY KEY, name VARCHAR, n_mentions INTEGER, founded_year INTEGER, employees INTEGER, listed BOOLEAN, owned_by VARCHAR,
    is_old BOOLEAN, is_big BOOLEAN, is_listed BOOLEAN, is_subsidiary BOOLEAN, criteria_met INTEGER, incumbent BOOLEAN, facts_from VARCHAR)"""


def build(con, cutoff: int = CUTOFF_YEAR, employees: int = EMPLOYEES) -> dict:
    con.execute("DROP TABLE IF EXISTS brand_incumbent")
    con.execute(TABLE)
    rows = con.execute("""SELECT f.final_id, f.name, f.n_mentions, w.founded_year, w.employees, w.listed, e.inception_year, e.employees, e.listed
                          FROM brand_final f LEFT JOIN brand_webfacts w USING(final_id) LEFT JOIN brand_enrich e USING(final_id)
                          WHERE w.final_id IS NOT NULL OR e.final_id IS NOT NULL""").fetchall()
    owned = {norm_name(k): v for k, v in OWNED_BY.items()}
    n = 0
    for fid, name, nm, wy, we, wl, ey, ee, el in rows:
        year = wy or ey
        emp = we or ee
        listed = wl if wl is not None else el
        own = owned.get(norm_name(name))
        old, big, lst, sub = (year is not None and year <= cutoff), (emp is not None and emp >= employees), bool(listed), own is not None
        known = year is not None or emp is not None or listed is not None or sub
        if not known:
            continue
        met = sum([old, big, lst, sub])
        src = "web search" if wy or we else "wikidata"
        con.execute("INSERT INTO brand_incumbent VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
                    [fid, name, nm, year, emp, listed, own, old, big, lst, sub, met, met >= 2, src])
        n += 1
    return {"brands_with_flag": n, "incumbents": con.execute("SELECT COUNT(*) FROM brand_incumbent WHERE incumbent").fetchone()[0]}
