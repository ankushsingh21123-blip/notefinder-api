import pytest
from app import create_app, tokens, build_index, cosine


@pytest.fixture()
def c(tmp_path):
    cl = create_app(str(tmp_path / "t.db")).test_client()
    for t, b in [("Python testing", "pytest fixtures and unit testing for python apps"),
                 ("Cooking pasta", "boil water add salt cook the pasta al dente"),
                 ("Flask APIs", "build python web apis with flask and sqlite"),
                 ("Baking bread", "flour water yeast knead and bake the bread")]:
        assert cl.post("/api/docs", json={"title": t, "body": b}).status_code == 201
    return cl


def test_health(c):
    assert c.get("/api/health").get_json()["status"] == "ok"


def test_tokens_drop_stopwords():
    assert tokens("The Cat and the Hat!") == ["cat", "hat"]


def test_cosine_identical_and_disjoint():
    _, v = build_index([(1, "a1", "alpha beta"), (2, "b2", "gamma delta")])
    assert cosine(v[1], v[1]) == pytest.approx(1.0)
    assert cosine(v[1], v[2]) == 0.0


def test_search_ranks_relevant_first(c):
    r = c.get("/api/search?q=python testing").get_json()
    assert r[0]["title"] == "Python testing"
    assert all(x["score"] > 0 for x in r)


def test_search_no_match_and_validation(c):
    assert c.get("/api/search?q=zebra").get_json() == []
    assert c.get("/api/search?q=the").status_code == 400


def test_similar(c):
    s = c.get("/api/docs/1/similar").get_json()
    assert s[0]["title"] == "Flask APIs"
    assert c.get("/api/docs/99/similar").status_code == 404


def test_doc_validation(c):
    assert c.post("/api/docs", json={"title": "", "body": "x"}).status_code == 400
    assert c.post("/api/docs", json={"title": "t", "body": "x" * 6000}).status_code == 400


def test_list_docs(c):
    assert len(c.get("/api/docs").get_json()) == 4


def test_reject_non_text_without_indexing_it(c):
    before = c.get("/api/docs").get_json()
    for payload in [["x"], {"title": None, "body": "body"}, {"title": "title", "body": ["x"]}]:
        assert c.post("/api/docs", json=payload).status_code == 400
    assert c.get("/api/docs").get_json() == before
