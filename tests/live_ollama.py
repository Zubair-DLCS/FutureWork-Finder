"""Opt-in integration checks. Requires Ollama with llama3.1:8b on localhost."""
import json
from pathlib import Path
import subprocess
import sys

import pymupdf
import pytest
from streamlit.testing.v1 import AppTest

ROOT = Path(__file__).resolve().parents[1]
A = "In future work, we will evaluate drone navigation in dense forests."
B = "We plan to test drone navigation in dense forests."
CONTROL = "We evaluated image compression on a fixed collection of photographs."


@pytest.fixture(autouse=True)
def use_local_defaults(monkeypatch):
    for key in ("LLM_BASE_URL", "LLM_MODEL", "LLM_API_KEY"):
        monkeypatch.delenv(key, raising=False)


def pdf(sentence):
    with pymupdf.open() as doc:
        doc.new_page().insert_text((40, 60), "Introduction\nWe report a laboratory experiment.")
        heading = "Results" if sentence == CONTROL else "Future Work"
        doc.new_page().insert_text((40, 60), heading + "\n" + sentence)
        return doc.tobytes()


def check(result, expected):
    print(result, flush=True)
    assert result["error"] is None
    assert len(result["items"]) == 1
    item = result["items"][0]
    assert item["direction"].strip()
    assert item["quote"] == expected
    assert (item["section"], item["page"], item["confidence"]) == ("Future Work", 2, "verified")


def test_cli(tmp_path):
    for name, sentence in [("proposal", A), ("control", CONTROL)]:
        (tmp_path / f"{name}.pdf").write_bytes(pdf(sentence))
    subprocess.run([sys.executable, ROOT / "main.py", "proposal.pdf", "control.pdf", "--mode", "llm"],
                   cwd=tmp_path, check=True, timeout=600)
    output = tmp_path / "output"
    proposal, control = json.loads((output / "future_work.json").read_text(encoding="utf-8"))
    check(proposal, A)
    assert control == {"paper": "control.pdf", "items": [], "error": None}
    assert A in (output / "future_work.md").read_text(encoding="utf-8")


def test_streamlit():
    app = AppTest.from_file(str(ROOT / "app.py"), default_timeout=600).run()
    app.radio[0].set_value("llm").run()
    # AppTest resets pending uploads on each rerun. Submit both as one batch.
    for name, sentence in [("first", A), ("second", B)]:
        app.file_uploader[0].upload(f"{name}.pdf", pdf(sentence), "application/pdf")
    app.run()
    assert [f.name for f in app.file_uploader[0].value] == ["first.pdf", "second.pdf"]
    assert app.button[0].disabled
    app.checkbox[0].check().run()
    assert not app.button[0].disabled
    app.button[0].click().run()
    assert not app.exception
    first, second = app.session_state["results"]
    check(first, A)
    check(second, B)
    groups = app.session_state["review"]["groups"]
    assert len(groups) == 1 and groups[0]["recurring"] and groups[0]["papers"] == [1, 2]
    assert len(app.get("download_button")) == 4


def test_live_id_selection():
    from futurework import hybrid
    rows = [dict(page=3, section="Conclusion", text=CONTROL),
            dict(page=3, section="Conclusion", text="Another avenue is to test alternative navigation strategies.")]
    result = hybrid.extract(rows, verify=True)
    assert [item["quote"] for item in result] == [rows[1]["text"]]
    assert result[0]["confidence"] == "context reviewed"
