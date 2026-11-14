from src import webfacts


def page(u, y=None, e=None, listed=None, p=None):
    return {"url": u, "founded_year": y, "employees": e, "publicly_listed": listed, "parent_company": p}


def test_combine_uses_the_most_common_year_median_employees_and_a_two_page_majority():
    c = webfacts.combine([page("a", 1996, 19000, False, "AdventNet"), page("b", 1996, 30000, False, None), page("c", 1996, 18000, None, None)])
    assert c["founded_year"] == 1996 and c["founded_votes"] == 3
    assert c["employees"] == 19000 and c["employees_sources"] == 3
    assert c["listed"] is False and c["listed_votes"] == "0 yes / 2 no"


def test_one_page_alone_does_not_decide_listed_and_parent_is_the_most_common_name():
    c = webfacts.combine([page("a", 2007, None, True, "Salesforce"), page("b", 2007, 32, False, "Salesforce, Inc."), page("c", 2007, None, None, "ExactTarget")])
    assert c["listed"] is None
    assert c["parent"] == "Salesforce" and c["parent_votes"] == 2


def test_nonsense_years_are_ignored():
    assert webfacts.combine([page("a", 20250, None), page("b", 1500, None)])["founded_year"] is None
