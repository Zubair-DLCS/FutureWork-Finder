"""Run explicitly after the SciBERT download and installation."""
import json
import subprocess
import sys
from pathlib import Path
import pymupdf
import pytest
from streamlit.testing.v1 import AppTest
from futurework.reader import read_paper


@pytest.mark.parametrize("mode", ["domain-nlp", "domain-bio", "full-control", "full-expanded"])
def test_local_pdf(mode, tmp_path):
    path = tmp_path / "example.pdf"
    with pymupdf.open() as doc:
        doc.new_page().insert_text((50, 80), "Discussion\nWe evaluated the model on three datasets.")
        doc.new_page().insert_text((50, 80), "Conclusion\nFuture work will investigate larger samples.")
        doc.save(path)
    original = read_paper(path)
    assert len(original) == 2
    subprocess.run([sys.executable, "main.py", str(path), "--mode", mode,
                    "--out", str(tmp_path)], check=True)
    result = json.loads((tmp_path / "future_work.json").read_text())[0]
    assert result["error"] is None
    rows = result["items"] + result["review_queue"]
    assert sorted(r["source_index"] for r in rows) == [0, 1]
    for row in rows:
        source = original[row["source_index"]]
        assert row.get("quote", row.get("text")) == source["text"]
        assert row["page"] == source["page"] and row["section"] == source["section"]
        assert row["domain"] == mode.split("-")[1]
        assert (row in result["items"]) == (row["score"] >= row["cutoff"])
    app = AppTest.from_file(str(Path("app.py").resolve()), default_timeout=90).run()
    app.radio[0].set_value(mode).run()
    app.file_uploader[0].upload(path.name, path.read_bytes(), "application/pdf")
    app.run()
    app.button[0].click().run()
    assert not app.exception
    assert app.session_state["results"][0] == result
