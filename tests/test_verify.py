import json

import pytest

from src import db, entities, verify

PAGE = ("<html><head><title>Monefy - Expense Tracker &amp; Budget</title>"
        '<meta name="description" content="Monefy is a simple money manager app"></head>'
        "<body><h1>Track your spending</h1></body></html>")


def test_extract_text_reads_title_description_and_headings():
    p = verify.extract_text(PAGE)
    assert p["title"] == "Monefy - Expense Tracker & Budget"
    assert p["description"].startswith("Monefy is a simple")
    assert p["h1"] == "Track your spending"


def test_name_score_exact_misspelled_and_unrelated():
    page = verify.extract_text(PAGE)
    assert verify.name_score(["Monefy"], page) == 1.0
    assert 0.8 <= verify.name_score(["Moneyfy"], page) < 1.0        # one-letter slip still scores high
    assert verify.name_score(["Budgetito"], page) < 0.5            # a different name does not match
    assert verify.name_score(["ab"], page) == 0.0                   # too short to mean anything


def test_status_rules():
    ok = {"dns_ok": True, "http": 200, "page": {"title": "Acme Pay"}}
    assert verify.classify({"dns_ok": False}, 0) == "dead"
    assert verify.classify({"dns_ok": True, "http": None, "page": {}}, 0) == "unreachable"
    assert verify.classify(ok, 1.0) == "verified"
    assert verify.classify(ok, 0.6) == "weak"
    assert verify.classify(ok, 0.1) == "mismatch"
    assert verify.classify({"dns_ok": True, "http": 200, "page": {"title": "buy this domain today"}}, 0) == "parked"
    assert verify.classify({"dns_ok": True, "http": 403, "page": {}}, 0) == "blocked"   # bot wall is not a failure
    assert verify.classify({"dns_ok": True, "http": 404, "page": {"title": "Not found"}}, 0) == "error_page"


def fake_fetcher(host):
    if host == "gone.example":
        return {"dns_ok": False, "http": None, "final_url": "", "page": {}, "error": "domain does not resolve"}
    if host == "wall.example":
        return {"dns_ok": True, "http": 403, "final_url": "", "page": {}, "error": ""}
    title = {"acme.com": "Acme Pay - payments", "other.com": "Totally Different Co"}.get(host, "x")
    return {"dns_ok": True, "http": 200, "final_url": f"https://{host}/", "page": {"title": title}, "error": ""}


def items():
    return [dict(brand_id=f"b{i}", host=h, names=[n], n=10 - i)
            for i, (h, n) in enumerate([("acme.com", "Acme Pay"), ("other.com", "Acme Pay"),
                                        ("gone.example", "Ghost"), ("wall.example", "Wall")])]


def test_run_is_resumable_and_records_each_status(tmp_path):
    out = tmp_path / "v.jsonl"
    r = verify.run_sites(items(), out, workers=2, fetcher=fake_fetcher)
    assert r["checked_now"] == 4
    assert r["by_status"] == {"verified": 1, "mismatch": 1, "dead": 1, "blocked": 1}
    again = verify.run_sites(items(), out, workers=2, fetcher=fake_fetcher)
    assert again["checked_now"] == 0 and again["already_checked"] == 4          # nothing repeated
    assert len(out.read_text(encoding="utf-8").splitlines()) == 4


def test_a_crashing_check_is_recorded_not_fatal(tmp_path):
    def boom(host):
        raise RuntimeError("network on fire")
    out = tmp_path / "v.jsonl"
    r = verify.run_sites(items()[:2], out, workers=2, fetcher=boom)
    assert r["by_status"] == {"unreachable": 2}


@pytest.fixture
def con(tmp_path):
    c = db.connect(tmp_path / "t.duckdb")
    c.execute("INSERT INTO prompts VALUES ('p1','finance','s','pe','l','f',0,'sys','user')")
    names = ["Acme Pay"] * 3 + ["Ghost"] * 2 + ["Wall"]
    hosts = ["acme.com"] * 3 + ["gone.example"] * 2 + ["wall.example"]
    for i in range(1, 7):
        c.execute("INSERT INTO calls VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?)",
                  [f"c{i}", i, "p1", "x", "m", 1, "closed", "t", "done", 1, None, None, None])
        c.execute("INSERT INTO mentions VALUES (?,?,?,?,?,?,?,?)", [f"c{i}", 1, 1, names[i - 1], "", "", hosts[i - 1], ""])
    entities.resolve(c)
    yield c
    c.close()


def test_import_and_report_weigh_statuses_by_mentions(con, tmp_path):
    out = tmp_path / "v.jsonl"
    todo = verify.brands_to_check(con)
    assert [i["host"] for i in todo] == ["acme.com", "gone.example", "wall.example"]   # biggest brand first
    verify.run_sites(todo, out, workers=2, fetcher=fake_fetcher)
    assert verify.import_sites(con, out)["brands_verified_table"] == 3
    verify.import_sites(con, out)                                                       # importing twice is harmless
    rep = verify.report(con, tmp_path / "v.xlsx")
    by = {r["status"]: r for r in rep["by_status"]}
    assert by["verified"]["mentions"] == 3 and by["dead"]["mentions"] == 2 and by["blocked"]["mentions"] == 1
    assert rep["total_mentions"] == 6 and abs(by["verified"]["share_of_all_mentions"] - 0.5) < 1e-9
    assert (tmp_path / "v.xlsx").exists()
