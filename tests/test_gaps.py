from datetime import date

import pytest
from streamlit.testing.v1 import AppTest
from futurework import gaps

A = "Future research should investigate drone navigation in dense forests."
B = "We plan to evaluate UAV navigation in dense forests."


def paper(*quotes):
    return dict(paper="example.pdf", items=[dict(quote=q, section="Future Work", page=3,
                                                confidence="high") for q in quotes])


def record(n, text, year=2023):
    return {"DOI": f"10.1234/{n}", "issued": {"date-parts": [[year]]},
            "title": ["Drone navigation in dense forests"], "abstract": text,
            "type": "journal-article"}


def test_recurring_counts_distinct_sources():
    groups = gaps.compare([paper(A, A, B, "Future studies should examine cloud storage security."),
                           paper(B)])
    assert len(groups) == 2
    assert groups[0]["papers"] == [1, 2]
    assert len(groups[0]["sources"]) == 3
    assert groups[0]["recurring"] and not groups[1]["recurring"]
    assert not gaps.compare([paper(A, B)])[0]["recurring"]


def test_unverified_exclusion():
    p = paper(A)
    p["items"][0]["confidence"] = "UNVERIFIED"
    assert gaps.compare([p]) == []


def test_screening():
    group = gaps.compare([paper(A), paper(B)])[0]
    records = [record(1, "We evaluated drone navigation in dense forests."),
               record(2, "Drone navigation in dense forests should be evaluated."),
               record(3, "We have not tested drone navigation in dense forests."),
               record(4, ""), record(5, "", 2020), record(6, "", 2030),
               record(7, ""), record(1, ""), {}, record(8, "We tested network latency.")]
    hits = gaps.screen(group, records, 2020, date(2025, 1, 1), ["10.1234/7"])
    assert len(hits) == 5
    assert [h["doi"] for h in hits if h["evidence"]] == ["10.1234/1"]
    assert sum(h["status"] == "Title only" for h in hits) == 1


def test_search_dates_and_privacy(monkeypatch):
    group = gaps.compare([paper(A), paper(B)])[0]
    class Response:
        def raise_for_status(self):
            pass

        def json(self):
            return {"message": {"items": []}}

    def fetch(url, params, **kwargs):
        assert "2022-01-01" in params["filter"]
        assert params["query.bibliographic"] == "drone navigation"
        assert A not in str(params)
        return Response()

    monkeypatch.setattr(gaps.requests, "get", fetch)
    with pytest.raises(ValueError):
        gaps.search(group, {1: 2019}, "drone navigation")
    result = gaps.search(group, {1: 2019, 2: 2021}, "drone navigation")
    assert result["assessment"] == "Inconclusive"
    assert result["after"] == 2021


def test_generic_overlap_is_not_recurrence():
    groups = gaps.compare([paper("We plan to use deep learning for floods."),
                           paper("Future studies should use deep learning for tumors.")])
    assert len(groups) == 2


def test_review_and_invalidation(monkeypatch):
    import pymupdf

    with pymupdf.open() as doc:
        doc.new_page().insert_text((50, 50), "Future Work\n" + A)
        content = doc.tobytes()
    app = AppTest.from_file("../app.py").run()
    app.file_uploader[0].upload("example.pdf", content, "application/pdf").run()
    app.button[0].click().run()
    app.number_input[0].set_value(2020).run()
    result = dict(assessment="Inconclusive", hits=[], retrieved=0, query="drone navigation",
                  searched="2025-01-01", after=2020)
    monkeypatch.setattr("futurework.review.search", lambda *args: result)
    app.button[1].click().run()
    assert not app.exception
    app.selectbox[1].select("Still uncertain").run()
    report = app.session_state["review"]
    assert "Still uncertain" in gaps.markdown(report)
    app.number_input[0].set_value(2021).run()
    assert "search" not in app.session_state["review"]["groups"][0]
    assert not app.exception
