"""Manual integration check with both local model checkpoints."""
from pathlib import Path
import tempfile
import pymupdf
from futurework.pipeline import analyze


def run():
    past = "We evaluated the model on three datasets and reported the accuracy."
    proposal = "Future research should test these findings on larger independent datasets across multiple languages."
    with tempfile.TemporaryDirectory() as folder:
        path = Path(folder) / "sample.pdf"
        with pymupdf.open() as doc:
            for heading, text in [("Results", past), ("Discussion", proposal)]:
                page = doc.new_page()
                page.insert_text((50, 90), heading)
                page.insert_text((50, 140), text, fontsize=10)
            doc.save(path)
        result, = analyze([path], "two-stage")
        assert not result["error"], result["error"]
        print(result)
        item, = result["items"]
        assert item["page"] == 2 and item["section"] == "Discussion"
        assert item["quote"] == item["direction"] == proposal
        assert len(item["pdf_block_bbox"]) == 4
        rejected, = result["review_queue"]
        assert rejected["text"] == past
        print("PASS two-page PDF")


if __name__ == "__main__":
    run()
