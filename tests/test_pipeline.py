import json
import pymupdf
import pytest
from futurework import llm
from futurework.pipeline import analyze

SENTENCE = "In future work, we will evaluate the model on real-world signals."


@pytest.fixture
def paper(tmp_path):
    doc = pymupdf.open()
    doc.new_page().insert_text((50, 60), f"1 Introduction\nWe study a problem.\n5 Conclusion\n{SENTENCE}\n"
                               "References\nA. Author. Future work in everything. 2020.")
    doc.save(tmp_path / "p.pdf")
    return tmp_path / "p.pdf"


def test_rules(paper):
    items = analyze([paper], "rules")[0]["items"]
    assert [i["quote"] for i in items] == [SENTENCE]


def test_llm_verifies_quotes(paper, monkeypatch):
    reply = [{"direction": "Real data", "quote": SENTENCE},
             {"direction": "Made up", "quote": "We will cure every disease next year."}]
    monkeypatch.setattr(llm, "ask", lambda _: json.dumps(reply))
    items = analyze([paper], "llm")[0]["items"]
    assert [i["confidence"] for i in items] == ["verified", "UNVERIFIED"]


def test_limit():
    with pytest.raises(ValueError):
        analyze(["x.pdf"] * 6)


def test_added_claim_is_unverified(paper, monkeypatch):
    reply = [{"direction": "Extra claim", "quote": SENTENCE + " The trial succeeded."}]
    monkeypatch.setattr(llm, "ask", lambda _: json.dumps(reply))
    assert analyze([paper], "llm")[0]["items"][0]["confidence"] == "UNVERIFIED"


def test_invalid_model_reply(paper, monkeypatch):
    monkeypatch.setattr(llm, "ask", lambda _: "not JSON")
    assert "invalid JSON" in analyze([paper], "llm")[0]["error"]


def test_batch_isolation_and_page(tmp_path, paper):
    bad = tmp_path / "bad.pdf"
    bad.write_bytes(b"invalid")
    second = tmp_path / "second.pdf"
    with pymupdf.open() as doc:
        doc.new_page()
        doc.new_page().insert_text((40, 50), "Future Work\nWe will study a larger population.")
        doc.save(second)
    results = analyze([paper, bad, second, paper, paper])
    assert results[1]["error"]
    assert results[2]["items"][0]["page"] == 2
    assert results[2]["items"][0]["section"] == "Future Work"
    assert results[4]["items"] == results[0]["items"]


def test_mixed_conclusion(tmp_path):
    path = tmp_path / "mixed.pdf"
    with pymupdf.open() as doc:
        doc.new_page().insert_text((50, 50), "Conclusion and Future Work\n"
                                   "Our model achieved high accuracy overall.\n" + SENTENCE)
        doc.save(path)
    assert [x["quote"] for x in analyze([path])[0]["items"]] == [SENTENCE]


def test_web_session(paper):
    from streamlit.testing.v1 import AppTest
    app = AppTest.from_file("../app.py").run()
    app.file_uploader[0].upload("paper.pdf", paper.read_bytes(), "application/pdf").run()
    app.button[0].click().run()
    assert not app.exception
    assert len(app.get("download_button")) == 4
    app.run()
    assert app.session_state["results"][0]["items"][0]["quote"] == SENTENCE
    app.file_uploader[0].clear().run()
    assert not app.get("download_button")
    assert "results" not in app.session_state
