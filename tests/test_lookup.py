import pytest

from src import db, entities, lookup, verify


def test_similarity_and_host():
    assert lookup.similarity(["Monefy"], "Monefy") == 1.0
    assert lookup.similarity(["Moneyfy"], "Monefy") > 0.8
    assert lookup.similarity(["Budgetito"], "Mint") < 0.4
    assert lookup.host_of("https://www.Monefy.com/en/") == "monefy.com"


def test_grading_needs_a_good_name_and_the_right_kind_of_thing():
    g = lookup.grade
    assert g(1.0, "wikidata", "Indian fintech company", "https://x.com", "y.com") == "strong"
    assert g(1.0, "itunes", "Finance app by Acme", "", "y.com", "Finance") == "strong"
    assert g(1.0, "itunes", "Lifestyle app by Acme", "", "y.com", "Lifestyle") == "possible"   # right name, wrong kind of app
    assert g(1.0, "itunes", "Health app", "", "y.com", "Health & Fitness") == "possible"
    assert g(0.95, "wikidata", "a happening in 1999", "", "y.com") == "possible"             # 'app' inside a word is not 'app'
    assert g(0.95, "wikidata", "2009 film", "", "y.com") == "possible"                   # a film is not a company
    assert g(1.0, "wikidata", "2009 film", "https://y.com", "y.com") == "strong"        # unless it owns the given site
    assert g(0.95, "wikidata", "", "", "y.com") == "possible"                            # no evidence of what it is
    assert g(0.5, "itunes", "Finance app", "", "y.com") == "none"


def fake_get(url, params):
    if params.get("action") == "wbsearchentities":
        if params["search"].lower() == "monefy":
            return {"search": [{"id": "Q1", "label": "Monefy", "description": "expense tracker mobile app"},
                               {"id": "Q2", "label": "Monefy (film)", "description": "2001 film"}]}
        return {"search": []}
    if params.get("action") == "wbgetentities":
        return {"entities": {"Q1": {"claims": {
            "P856": [{"mainsnak": {"datavalue": {"value": "https://monefy.me"}}}],
            "P571": [{"mainsnak": {"datavalue": {"value": {"time": "+2012-00-00T00:00:00Z"}}}}]}}, "Q2": {"claims": {}}}}
    return {"results": [{"trackName": "Monefy: Budget Tracker", "trackId": 7, "sellerUrl": "https://monefy.me",
                         "sellerName": "Monefy Team", "primaryGenreName": "Finance", "trackViewUrl": "https://apps/7"}]}


def test_wikidata_and_itunes_parsing():
    w = lookup.wikidata_candidates("Monefy", get=fake_get)
    assert w[0]["name"] == "Monefy" and w[0]["url"] == "https://monefy.me" and w[0]["extra"] == "founded 2012"
    assert lookup.wikidata_candidates("nothing", get=fake_get) == []
    i = lookup.itunes_candidates("Monefy", get=fake_get)
    assert i[0]["name"].startswith("Monefy") and i[0]["url"] == "https://monefy.me"


def test_a_misspelled_name_finds_the_real_brand_but_a_stranger_does_not():
    item = dict(brand_id="b1", host="moneyfy.in", names=["Moneyfy"], n=5)
    cands = lookup.itunes_candidates("Moneyfy", get=fake_get)
    b = lookup.best_candidate(item, "itunes", cands)
    assert b["name"].startswith("Monefy") and b["level"] in ("possible", "strong")
    stranger = lookup.best_candidate(dict(brand_id="b2", host="x.com", names=["Zzzzqq"], n=1), "itunes", cands)
    assert stranger["level"] == "none"


ITEMS = [dict(brand_id=f"b{i}", host=f"h{i}.com", names=[n], n=10 - i, status=s)
         for i, (n, s) in enumerate([("Monefy", "dead"), ("Nobody", "dead"), ("Amazon", "blocked")])]


def test_run_resumes_skips_apps_for_blocked_sites_and_saves_each_result(tmp_path):
    out = tmp_path / "l.jsonl"
    wiki = lambda n: lookup.wikidata_candidates(n, get=fake_get)
    app = lambda n: lookup.itunes_candidates(n, get=fake_get)
    r = lookup.run_lookup(ITEMS, out, wiki_fetch=wiki, itunes_fetch=app, itunes_interval=0, wiki_interval=0, workers=2)
    assert r["looked_up_now"] == {"wikidata": 3, "itunes": 2}          # no app lookup for the blocked (real) site
    again = lookup.run_lookup(ITEMS, out, wiki_fetch=wiki, itunes_fetch=app, itunes_interval=0, wiki_interval=0, workers=2)
    assert again["looked_up_now"] == {"wikidata": 0, "itunes": 0}


def test_app_store_rate_limit_stops_the_loop_instead_of_hammering(tmp_path, monkeypatch):
    monkeypatch.setattr(lookup.time, "sleep", lambda s: None)
    calls = []

    def refusing(name):
        calls.append(name)
        raise RuntimeError("rate limited (429)")

    out = tmp_path / "l.jsonl"
    many = [dict(brand_id=f"b{i}", host=f"h{i}.com", names=[f"N{i}"], n=1, status="dead") for i in range(10)]
    r = lookup.run_lookup(many, out, wiki_fetch=lambda n: [], itunes_fetch=refusing, itunes_interval=0, wiki_interval=0, workers=2)
    assert r["app_store_stopped_early"] is True and len(calls) <= 3


@pytest.fixture
def con(tmp_path):
    c = db.connect(tmp_path / "t.duckdb")
    c.execute("INSERT INTO prompts VALUES ('p1','finance','s','pe','l','f',0,'sys','user')")
    names = ["Moneyfy"] * 4 + ["Amazon"] * 6
    hosts = ["moneyfy.in"] * 4 + ["amazon.com"] * 6
    for i in range(1, 11):
        c.execute("INSERT INTO calls VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?)",
                  [f"c{i}", i, "p1", "x", "m", 1, "closed", "t", "done", 1, None, None, None])
        c.execute("INSERT INTO mentions VALUES (?,?,?,?,?,?,?,?)", [f"c{i}", 1, 1, names[i - 1], "", "", hosts[i - 1], ""])
    entities.resolve(c)
    c.execute(verify.SCHEMA)
    for bid, host in c.execute("SELECT brand_id, host FROM brands").fetchall():
        c.execute("INSERT INTO brand_verification VALUES (?,?,?,?,?,?,?,?,?,?,?)",
                  [bid, host, "dead" if host == "moneyfy.in" else "blocked", None, "", "", "", 0.0, "", "", None])
    yield c
    c.close()


def test_selection_import_and_report(con, tmp_path):
    items = lookup.brands_to_look_up(con, min_failed=2, min_blocked=5)
    assert {i["host"] for i in items} == {"moneyfy.in", "amazon.com"}                # both pass their thresholds
    assert lookup.brands_to_look_up(con, min_failed=5, min_blocked=7) == []          # thresholds are respected
    out = tmp_path / "l.jsonl"
    lookup.run_lookup(items, out, wiki_fetch=lambda n: lookup.wikidata_candidates("Monefy", get=fake_get),
                      itunes_fetch=lambda n: lookup.itunes_candidates(n, get=fake_get), itunes_interval=0, wiki_interval=0, workers=2)
    assert lookup.import_lookup(con, out)["lookups_in_table"] == 3
    lookup.import_lookup(con, out)                                                    # importing twice is harmless
    rep = lookup.report(con, tmp_path / "p.xlsx")
    assert rep["brands_looked_up"] == 2 and (tmp_path / "p.xlsx").exists()


def cand(name, cid, genre="Finance", url=""):
    return dict(name=name, id=cid, url=url, genre=genre, desc=f"{genre} app by x", extra="")


def test_one_letter_misspelling_is_never_strong():
    item = dict(brand_id="b", host="moneyfy.in", names=["Moneyfy"], n=5)
    b = lookup.best_candidate(item, "itunes", [cand("Monefy", "1")])
    assert b["level"] == "possible"


def test_several_apps_with_the_same_name_are_ambiguous_not_strong():
    item = dict(brand_id="b", host="zero.com", names=["Zero"], n=5)
    b = lookup.best_candidate(item, "itunes", [cand("Zero", "1"), cand("Zero", "2", "Health & Fitness")])
    assert b["level"] == "possible" and "ambiguous" in b["extra"]
    only = lookup.best_candidate(item, "itunes", [cand("Zero", "1")])
    assert only["level"] == "strong"                                         # a single clear match still counts
    on_site = lookup.best_candidate(item, "itunes", [cand("Zero", "1", url="https://zero.com"), cand("Zero", "2")])
    assert on_site["level"] == "strong" and on_site["id"] == "1"            # the model's own website breaks the tie


def test_a_stray_name_variant_cannot_confirm_the_wrong_app():
    item = dict(brand_id="b", host="mobikwik.com", names=["MobiKwik", "Wallet"], n=5)
    b = lookup.best_candidate(item, "itunes", [cand("Wallet - Daily Budget", "9")])
    assert b["level"] != "strong"
