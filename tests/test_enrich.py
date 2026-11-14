import json

from src import enrich


def ent(qid, label, site, year=2010, emp=500, title=None):
    claims = {"P856": [{"mainsnak": {"datavalue": {"value": site}}}],
              "P571": [{"mainsnak": {"datavalue": {"value": {"time": f"+{year}-00-00T00:00:00Z"}}}}],
              "P1128": [{"mainsnak": {"datavalue": {"value": {"amount": f"+{emp}"}}}}],
              "P414": [{"mainsnak": {"datavalue": {"value": {"id": "Q13677"}}}}],
              "P749": [{"mainsnak": {"datavalue": {"value": {"id": "Q999"}}}}]}
    e = {"id": qid, "labels": {"en": {"value": label}}, "claims": claims}
    if title:
        e["sitelinks"] = {"enwiki": {"title": title}}
    return e


def fake_get(url, params):
    if params.get("action") == "wbsearchentities":
        return {"search": [{"id": "Q1"}, {"id": "Q2"}]}
    if params.get("action") == "wbgetentities":
        return {"entities": {"Q1": ent("Q1", "Mint (herb)", "https://herbs.example", 1500, 0),
                             "Q2": ent("Q2", "Rocket Money", "https://www.rocketmoney.com/", 2015, 300, "Rocket Money")}}
    return {"items": [{"views": 1000}, {"views": 3000}]}                 # pageviews


def test_only_the_item_with_the_matching_website_is_accepted():
    f = enrich.find_item(dict(final_id="x", names=["Mint"], host="rocketmoney.com"), fake_get)
    assert f["qid"] == "Q2" and f["inception_year"] == 2015 and f["employees"] == 300 and f["listed"] and f["parent_qids"] == "Q999"
    assert enrich.find_item(dict(final_id="x", names=["Mint"], host="mint.com"), fake_get) is None      # same name, other website: rejected
    assert enrich.find_item(dict(final_id="x", names=["Mint"], host=""), fake_get) is None             # nothing to check against


def test_subdomains_and_www_still_count_as_the_same_site():
    assert enrich.registrable("https://www.rocketmoney.com/path") == enrich.registrable("app.rocketmoney.com") == "rocketmoney.com"


def test_pageviews_are_a_monthly_average():
    assert enrich.pageviews("Rocket Money", fake_get) == 2000


def test_run_resumes_and_import_is_repeatable(tmp_path):
    from src import db
    items = [dict(final_id="a", names=["Rocket Money"], host="rocketmoney.com"), dict(final_id="b", names=["Nobody"], host="nobody.example")]
    out = tmp_path / "e.jsonl"
    r = enrich.run(items, out, workers=2, interval=0, wiki_get=fake_get, pv_get=fake_get)
    assert r["looked_up_now"] == 2
    assert enrich.run(items, out, workers=2, interval=0, wiki_get=fake_get, pv_get=fake_get)["looked_up_now"] == 0
    con = db.connect(tmp_path / "t.duckdb")
    assert enrich.import_rows(con, out) == {"brands_checked": 2, "linked_to_wikidata": 1}
    enrich.import_rows(con, out)
    row = con.execute("SELECT qid, pageviews_monthly, inception_year FROM brand_enrich WHERE final_id='a'").fetchone()
    assert row == ("Q2", 2000.0, 2015)


def test_a_rate_limit_is_not_saved_as_no_data_but_a_404_is():
    import pytest

    def limited(url, params):
        raise RuntimeError("rate limited (429)")

    def missing(url, params):
        raise RuntimeError("404 Client Error")
    with pytest.raises(RuntimeError):
        enrich.pageviews("X", limited)
    assert enrich.pageviews("X", missing) is None
