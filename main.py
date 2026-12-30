import argparse
import json
from pathlib import Path
from futurework.pipeline import analyze, to_markdown

parser = argparse.ArgumentParser(description="Find future research work in up to 5 papers.")
parser.add_argument("papers", nargs="+", help="PDF files")
parser.add_argument("--mode", choices=["hybrid", "hybrid-llm", "scibert", "context", "rules", "llm", "semantic", "rerank", "domain-nlp", "domain-bio", "full-expanded", "full-control", "two-stage"], default="hybrid")
parser.add_argument("--out", default="output")
args = parser.parse_args()

try:
    results = analyze(args.papers, args.mode)
except ValueError as error:
    parser.error(str(error))

out = Path(args.out)
out.mkdir(parents=True, exist_ok=True)
(out / "future_work.md").write_text(to_markdown(results), encoding="utf-8")
(out / "future_work.json").write_text(json.dumps(results, indent=2), encoding="utf-8")
print(to_markdown(results))
