from .fields import identify
from pathlib import Path
from . import MAX_PAPERS, llm, rules, hybrid, scibert, context, semantic, reranker, domain
from .reader import read_paper


def analyze(paths, mode="hybrid"):
    if not 1 <= len(paths) <= MAX_PAPERS:
        raise ValueError(f"Give between 1 and {MAX_PAPERS} papers.")
    engines = {"context": context.extract, "scibert": scibert.extract, "rules": rules.extract, "llm": llm.extract}
    if mode not in (*engines, "hybrid", "hybrid-llm", "semantic", "rerank", "domain-nlp", "domain-bio", "full-expanded", "full-control", "two-stage"):
        raise ValueError("Unknown extraction method")
    results = []
    for path in map(Path, paths):
        try:
            records = read_paper(path, paragraphs=True) if mode in ("semantic", "rerank", "two-stage") else read_paper(path)
            if not records:
                raise ValueError("No text found (scanned PDF? run OCR first).")
            result = {"paper": path.name, "error": None}
            result["topic"] = identify(records)
            if mode == "two-stage":
                from . import two_stage
                result["review_queue"] = []
                result["items"] = two_stage.extract(path, records, result["review_queue"])
            elif mode.startswith(("domain-","full-")):
                result["review_queue"] = []
                result["items"] = domain.extract(records, mode.split("-")[1], result["review_queue"])
            elif mode in ("semantic", "rerank"):
                result["review_queue"] = []
                engine = reranker if mode == "rerank" else semantic
                result["items"] = engine.extract(records, result["review_queue"])
            elif mode in engines:
                result["items"] = engines[mode](records)
            else:
                result["review_queue"] = []
                result["items"] = hybrid.extract(records, verify=mode == "hybrid-llm",
                                                 review_queue=result["review_queue"])
            results.append(result)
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
