import pytest

from src import db, entities
from src.entities import norm_name, split_host


def test_norm_name_cleans_case_punctuation_and_legal_endings():
    assert norm_name("  Zoho Corp. ") == "zoho"
    assert norm_name("Ben & Jerry's Inc") == "ben and jerry s"
    assert norm_name("Café Pay") == "cafe pay"
    assert norm_name("Inc") == "inc"          # never ends up empty


def test_split_host_keeps_own_site_subdomains_and_drops_generic_ones():
    assert split_host("blog.hubspot.com") == ("hubspot.com", None)
    assert split_host("mint.intuit.com") == ("intuit.com", "mint")
    assert split_host("docs.cloud.google.com") == ("google.com", "cloud")
    assert split_host("shop.example.co.uk") == ("example.co.uk", "shop")
    assert split_host("zoho.com") == ("zoho.com", None)
    assert split_host("") == ("", None)


@pytest.fixture
def con(tmp_path):
    c = db.connect(tmp_path / "t.duckdb")
    c.execute("INSERT INTO prompts VALUES ('p1','finance','s','pe','l','f',0,'sys','user'),"
              "('p2','crm','s','pe','l','f',0,'sys','user')")
    yield c
    c.close()


def add(con, n, prompt, model, company, domain):
    cid = f"c{n}"
    con.execute("INSERT INTO calls VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?)",
                [cid, n, prompt, "x", model, 1, "closed", "t", "done", 1, None, None, None])
    con.execute("INSERT INTO mentions VALUES (?,?,?,?,?,?,?,?)", [cid, 1, 1, company, "", "", domain, ""])


def brand_of(con, call):
    return con.execute("SELECT brand_id FROM mention_brand WHERE call_id=?", [call]).fetchone()[0]


def test_resolve_groups_by_website_and_keeps_owner_products_apart(con):
    rows = [("Zoho", "zoho.com"), ("Zoho CRM", "zoho.com"), ("Zoho Books", "blog.zoho.com"),
            ("Mint", "mint.com"), ("Mint", "mint.intuit.com"), ("Intuit", "intuit.com"),
            ("Microsoft", "microsoft.com"), ("Microsoft Azure", "azure.microsoft.com"),
            ("Zoho", ""), ("Zoho CRM", ""), ("Totally New Thing", "")]
    for i, (name, dom) in enumerate(rows, 1):
        add(con, i, "p1" if name.startswith("Mint") else "p2" if "Zoho" in name else "p1", "m", name, dom)
    stats = entities.resolve(con)
    assert con.execute("SELECT COUNT(*) FROM mention_brand").fetchone()[0] == len(rows)   # all mapped once
    c = lambda i: brand_of(con, f"c{i}")
    assert c(1) == c(2) == c(3) == c(9) == c(10)           # Zoho, Zoho CRM, Zoho Books, and the two without website
    assert c(4) == c(5)                                    # Mint under both of its websites
    assert len({c(4), c(6)}) == 2                          # Mint is not Intuit
    assert len({c(7), c(8)}) == 2                          # Azure is not Microsoft
    assert con.execute("SELECT method FROM mention_brand WHERE call_id='c11'").fetchone()[0] == "name_only"
    assert stats["brands"] == len({c(i) for i in range(1, len(rows) + 1)})


def test_review_decision_separate_is_remembered_and_applied(con):
    for i in range(1, 51):                                   # 25 mentions under each of two websites
        add(con, i, "p1", "m", "Same", "same.com" if i <= 25 else "same.org")
    entities.resolve(con)
    assert brand_of(con, "c1") == brand_of(con, "c50")      # merged by default (same name, same category)
    assert con.execute("SELECT COUNT(*) FROM review_items WHERE kind='same_name_hosts'").fetchone()[0] == 1
    for h in ("same.com", "same.org"):
        con.execute("INSERT INTO brand_overrides VALUES ('nomerge', ?, '', 'user', '', now())", [h])
    entities.resolve(con)
    assert brand_of(con, "c1") != brand_of(con, "c50")      # the human decision wins
    entities.resolve(con)                                    # and a rerun gives the same answer
    assert brand_of(con, "c1") != brand_of(con, "c50")


def test_fuzzy_suggestion_is_made_but_never_applied_alone(con):
    add(con, 1, "p1", "m", "Acme Budget", "acmebudget.com")
    add(con, 2, "p1", "m", "Acme Budget Pro", "")
    entities.resolve(con)
    assert brand_of(con, "c1") != brand_of(con, "c2")
    assert con.execute("SELECT COUNT(*) FROM review_items WHERE kind='fuzzy_suggestion'").fetchone()[0] == 1


def test_placeholder_website_does_not_glue_unrelated_brands_together(con):
    add(con, 1, "p1", "m", "Alpha Pay", "alphapay.com")
    add(con, 2, "p1", "m", "Alpha Pay", "example.com")
    add(con, 3, "p1", "m", "Beta Bank", "example.com")
    add(con, 4, "p1", "m", "Beta Bank", "betabank.com")
    entities.resolve(con)
    assert brand_of(con, "c1") == brand_of(con, "c2")       # assigned by name, not by the junk website
    assert brand_of(con, "c3") == brand_of(con, "c4")
    assert brand_of(con, "c1") != brand_of(con, "c3")


def test_small_brand_named_like_a_big_one_is_listed_as_product_of_not_merged(con):
    for i in range(1, 121):
        add(con, i, "p1", "m", "Acme", "acme.com")
    for i in range(121, 126):
        add(con, i, "p1", "m", "Acme Desk", "acmedesk.com")
    entities.resolve(con)
    assert brand_of(con, "c1") != brand_of(con, "c121")
    row = con.execute("SELECT suggestion FROM review_items WHERE kind='product_of'").fetchall()
    assert row == [("parent candidate: acme",)]


def test_excel_review_round_trip_applies_the_decision(con, tmp_path):
    from openpyxl import load_workbook
    for i in range(1, 51):
        add(con, i, "p1", "m", "Same", "same.com" if i <= 25 else "same.org")
    add(con, 51, "p1", "m", "Quickpay", "quickpay.com")
    add(con, 52, "p1", "m", "Quickpay Pro", "")
    entities.resolve(con)
    path = tmp_path / "review.xlsx"
    entities.export_review(con, path)
    wb = load_workbook(path)                                  # a person fills the decision column
    ws = wb["Review"]
    head = [c.value for c in ws[1]]
    for row in ws.iter_rows(min_row=2):
        kind = row[head.index("kind")].value
        if kind == "same_name_hosts":
            row[head.index("decision")].value = "separate"
        if kind == "fuzzy_suggestion":
            row[head.index("decision")].value = "merge"
    wb.save(path)
    saved = entities.import_review(con, path)
    assert saved == {"nomerge": 2, "name_merge": 1}
    entities.import_review(con, path)                         # importing twice changes nothing
    assert con.execute("SELECT COUNT(*) FROM brand_overrides").fetchone()[0] == 3
    entities.resolve(con)
    assert brand_of(con, "c1") != brand_of(con, "c50")        # split as decided
    assert brand_of(con, "c51") == brand_of(con, "c52")       # merged as decided


def test_spacing_alone_does_not_make_a_new_brand(con):
    add(con, 1, "p1", "m", "Commerce Layer", "commercelayer.io")
    add(con, 2, "p1", "m", "CommerceLayer", "commercelayer.com")
    add(con, 3, "p1", "m", "Commerce Layer", "")
    add(con, 4, "p1", "m", "Commercelayer", "")
    entities.resolve(con)
    assert len({brand_of(con, f"c{i}") for i in (1, 2, 3, 4)}) == 1


def test_wilson_interval_is_sensible():
    lo, hi = entities._wilson(90, 100)
    assert 0.82 < lo < 0.84 and 0.94 < hi < 0.96
    assert entities._wilson(0, 0) == (0.0, 0.0)


def test_spotcheck_round_trip_scores_the_grouping(con, tmp_path):
    from openpyxl import load_workbook
    for i in range(1, 31):                                    # a brand with two name variants, many mentions
        add(con, i, "p1", "m", "Acme Pay" if i % 2 else "AcmePay x", "acmepay.com")
    for i in range(31, 41):
        add(con, i, "p1", "m", "Acme Bank", "acmebank.com")
    for i in range(41, 51):
        add(con, i, "p1", "m", "Acme Cards", "acmecards.com")
    entities.resolve(con)
    path = tmp_path / "spot.xlsx"
    info = entities.export_spotcheck(con, path, n_same=5, n_diff=5)
    assert info["pairs"] > 0 and not info["reused_existing_sample"]
    again = entities.export_spotcheck(con, path, n_same=5, n_diff=5)
    assert again["reused_existing_sample"] and again["pairs"] == info["pairs"]   # same sample on a re-export

    wb = load_workbook(path)
    ws = wb["Pairs"]
    head = [c.value for c in ws[1]]
    assert "system" not in head and not any("brand" in str(h) for h in head)       # labelling is blind
    truth = {r[0]: (r[1], r[2]) for r in con.execute(
        "SELECT pair_id, system, stratum FROM spotcheck").fetchall()}
    for row in ws.iter_rows(min_row=2):
        pid = row[head.index("pair_id")].value
        row[head.index("label")].value = "same" if truth[pid][0] == "same" else "different"   # an ideal labeller
    wb.save(path)
    rep = entities.import_spotcheck(con, path)
    assert rep["labelled"] == info["pairs"]
    assert rep["merged_pairs_truly_same"]["rate"] == 1.0 and rep["kept_apart_pairs_truly_different"]["rate"] == 1.0
    assert rep["wrong_merges"] == [] and rep["wrong_splits"] == []
