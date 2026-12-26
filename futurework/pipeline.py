from pathlib import Path
from . import MAX_PAPERS, llm, rules, hybrid
from .reader import read_paper


def analyze(paths, mode="hybrid"):
    if not 1 <= len(paths) <= MAX_PAPERS:
        raise ValueError(f"Give between 1 and {MAX_PAPERS} papers.")
    engines = {"hybrid": hybrid.extract, "rules": rules.extract, "llm": llm.extract,
               "hybrid-llm": lambda rows: hybrid.extract(rows, verify=True)}
    if mode not in engines:
        raise ValueError("Unknown extraction method")
    results = []
    for path in map(Path, paths):
        try:
            records = read_paper(path)
            if not records:
                raise ValueError("No text found (scanned PDF? run OCR first).")
            items = engines[mode](records)
            results.append({"paper": path.name, "items": items, "error": None})
        except Exception as error:  # one bad paper must not stop the others
            results.append({"paper": path.name, "items": [], "error": str(error)})
    return results


def to_markdown(results):
    out = ["# Future research work"]
    for r in results:
        out.append(f"\n## {r['paper']}\n")
        if r["error"]:
            out.append(f"Could not analyze: {r['error']}")
        elif not r["items"]:
            out.append("No future work detected.")
        for i, x in enumerate(r["items"], 1):
            out.append(f"{i}. {x['direction']}  \n   *{x['section']}, p. {x['page']} ({x['confidence']})*")
            if x["quote"] != x["direction"]:
                out.append(f"   > {x['quote']}")
    return "\n".join(out) + "\n"
