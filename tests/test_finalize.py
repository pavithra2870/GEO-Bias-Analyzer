import pytest

from src import db, entities, finalize, lookup, verify


@pytest.fixture
def con(tmp_path):
    c = db.connect(tmp_path / "t.duckdb")
    c.execute("INSERT INTO prompts VALUES ('p1','finance','s','pe','l','f',0,'sys','user')")
    data = ([("Rocket Money", "rocketmoney.com")] * 8 + [("Truebill", "truebill.com")] * 3 +
            [("Zyro", "zyro.com")] * 2 + [("Ghostly", "ghostly.example")] * 2 + [("Solid", "solid.com")] * 4)
    for i, (name, dom) in enumerate(data, 1):
        c.execute("INSERT INTO calls VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?)",
                  [f"c{i}", i, "p1", "x", "m", 1, "closed", "t", "done", 1, None, None, None])
        c.execute("INSERT INTO mentions VALUES (?,?,?,?,?,?,?,?)", [f"c{i}", 1, 1, name, "", "", dom, ""])
    entities.resolve(c)
    c.execute(verify.SCHEMA)
    c.execute(lookup.SCHEMA)
    for bid, host in c.execute("SELECT brand_id, host FROM brands").fetchall():
        st = {"solid.com": "verified", "ghostly.example": "dead"}.get(host, "blocked")
        c.execute("INSERT INTO brand_verification VALUES (?,?,?,?,?,?,?,?,?,?,?)", [bid, host, st, None, "", "", "", 0.0, "", "", None])
    c.execute("""CREATE TABLE brand_research(brand_id VARCHAR PRIMARY KEY, none_list_id INTEGER, status VARCHAR, real_name VARCHAR,
                 official_url VARCHAR, successor_or_parent VARCHAR, evidence_url VARCHAR, confidence VARCHAR, note VARCHAR, decided_by VARCHAR,
                 gemini_status VARCHAR, gemini_site_check VARCHAR, claude_status VARCHAR, decided_at TIMESTAMP)""")
    c.execute("""CREATE TABLE brand_decisions(none_list_id INTEGER PRIMARY KEY, brand_id VARCHAR, merge_into_real_brand VARCHAR, your_status VARCHAR,
                 your_real_name VARCHAR, your_website VARCHAR, your_note VARCHAR, decided_by VARCHAR, decided_at TIMESTAMP,
                 decision_source VARCHAR, merge_target VARCHAR)""")
    bid = lambda host: c.execute("SELECT brand_id FROM brands WHERE host=?", [host]).fetchone()[0]
    c.execute("INSERT INTO brand_research VALUES (?,1,'acquired_renamed','Rocket Money (formerly Truebill)',NULL,NULL,NULL,'high',NULL,'researcher',NULL,NULL,NULL,now())", [bid("truebill.com")])
    c.execute("INSERT INTO brand_decisions VALUES (1,?,'yes_same_brand','active','Rocket Money',NULL,NULL,'researcher',now(),'explicit','Rocket Money (formerly Truebill)')", [bid("truebill.com")])
    c.execute("INSERT INTO brand_research VALUES (?,2,'acquired_renamed','Hostinger Website Builder (formerly Zyro)',NULL,NULL,NULL,'high',NULL,'researcher',NULL,NULL,NULL,now())", [bid("zyro.com")])
    c.execute("INSERT INTO brand_decisions VALUES (2,?,'yes_same_brand','active','Hostinger Website Builder',NULL,NULL,'researcher',now(),'explicit','Hostinger Website Builder (formerly Zyro)')", [bid("zyro.com")])
    yield c
    c.close()


def test_old_name_joins_the_existing_real_brand_and_every_mention_maps_once(con):
    r = finalize.finalize(con)
    fid = lambda host: con.execute("SELECT f.final_id FROM brands b JOIN mention_final f ON f.final_id=b.brand_id WHERE b.host=? LIMIT 1", [host]).fetchone()
    # Truebill joined Rocket Money: one final brand with 11 mentions
    row = con.execute("SELECT n_mentions, n_member_brands FROM brand_final WHERE name='Rocket Money'").fetchone()
    assert row == (11, 2)
    assert r["mentions_mapped"] == 19 == con.execute("SELECT COUNT(*) FROM mentions").fetchone()[0]
    assert con.execute("SELECT COUNT(*) FROM (SELECT call_id, rank FROM mention_final GROUP BY 1,2 HAVING COUNT(*)>1)").fetchone()[0] == 0
    assert con.execute("SELECT SUM(n_mentions) FROM brand_final").fetchone()[0] == 19


def test_old_name_with_no_existing_real_brand_becomes_a_new_final_brand_with_the_real_name(con):
    finalize.finalize(con)
    row = con.execute("SELECT name, n_mentions FROM brand_final WHERE name LIKE 'Hostinger%'").fetchone()
    assert row == ("Hostinger Website Builder (formerly Zyro)", 2)


def test_every_brand_gets_a_status_from_the_best_evidence_available(con):
    finalize.finalize(con)
    st = dict(con.execute("SELECT b.name, s.status FROM brand_status s JOIN brands b USING(brand_id)").fetchall())
    assert st["Solid"] == "active_verified"                       # the site checker confirmed it
    assert st["Truebill"] == "acquired_renamed"                   # the researcher decided it
    assert st["Ghostly"] == "unverified_failed_site"              # nothing found, site dead
    assert st["Rocket Money"] == "live_unreadable"                # live but unreadable


def test_rerunning_changes_nothing(con):
    a = finalize.finalize(con)
    b = finalize.finalize(con)
    assert a["final_brands"] == b["final_brands"] and a["mentions_mapped"] == b["mentions_mapped"]
