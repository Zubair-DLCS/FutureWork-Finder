import argparse
import json
import tempfile
from pathlib import Path
from futurework import MAX_PAPERS
from futurework.fetch import download, is_url
from futurework.pipeline import analyze, to_markdown

parser = argparse.ArgumentParser(description="Find future research work in up to 5 papers.")
parser.add_argument("papers", nargs="+", help="PDF files or PDF links")
parser.add_argument("--mode", choices=["hybrid", "hybrid-llm", "scibert", "context", "rules", "llm"], default="hybrid")
parser.add_argument("--out", default="output")
args = parser.parse_args()

if len(args.papers) > MAX_PAPERS:
    parser.error(f"Give between 1 and {MAX_PAPERS} papers.")

with tempfile.TemporaryDirectory() as folder:
    paths = []
    for i, paper in enumerate(args.papers, 1):
        if is_url(paper):
            target = Path(folder, str(i))
            target.mkdir()
            try:
                paper = download(paper, target)
            except Exception as error:
                parser.error(f"{paper}: {error}")
        paths.append(paper)
    results = analyze(paths, args.mode)

out = Path(args.out)
out.mkdir(parents=True, exist_ok=True)
(out / "future_work.md").write_text(to_markdown(results), encoding="utf-8")
(out / "future_work.json").write_text(json.dumps(results, indent=2), encoding="utf-8")
print(to_markdown(results))
