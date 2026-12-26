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
    items = analyze([paper])[0]["items"]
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
