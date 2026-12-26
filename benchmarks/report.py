"""Recompute aggregate results using only corpus row numbers for model predictions."""
import argparse
import json
import random
import re
import unicodedata
from pathlib import Path
from .fws import corpus, rules, score
from futurework.pipeline import analyze
from futurework.reader import read_paper


def metrics(tp, fp, fn, tn):
    def pct(a, b):
        return round(100 * a / b, 2) if b else None
    return dict(n=tp+fp+fn+tn, tp=tp, fp=fp, fn=fn, tn=tn, precision=pct(tp, tp+fp),
                recall=pct(tp, tp+fn), f1=pct(2*tp, 2*tp+fp+fn), accuracy=pct(tp+tn, tp+fp+fn+tn))


def evaluate(data, predictions):
    counts = []
    doc_counts = [0]*4
    for key, pred in predictions.items():
        ids = {i for i, _, _ in data[key]}
        gold = {i for i, y, _ in data[key] if y}
        found = set(pred["pred"])
        assert found <= ids
        counts.append((len(gold & found), len(found - gold), len(gold - found), len(ids - (gold | found))))
        doc_counts[(0 if found else 2)+(0 if gold else 1)] += 1
    result = metrics(*map(sum, zip(*counts)))
    result["papers"] = metrics(*doc_counts)
    result["unverified"] = sum(x["unverified"] for x in predictions.values())
    result["errors"] = sum("error" in x for x in predictions.values())
    rng = random.Random(2026)
    boot = [metrics(*map(sum, zip(*rng.choices(counts, k=len(counts))))) for _ in range(1000)]
    for metric in ("precision","recall","f1"):
        values = sorted(b[metric] for b in boot if b[metric] is not None)
        if values:
            result[metric+"_ci"] = [values[int(len(values)*p)] for p in (.025, .975)]
    return result


def delta(data, offline, model):
    # Draw the same IDs for both methods in every bootstrap replicate.
    def counts(k, pred):
        gold = {i for i, y, _ in data[k] if y}
        found = set(pred[k]["pred"])
        return len(gold & found), len(gold) + len(found)

    pairs = [counts(k, offline) + counts(k, model) for k in model]
    def difference(rows):
        a, b, c, d = map(sum, zip(*rows))
        if not b or not d:
            return None
        return round(200*(c/d-a/b), 2)
    rng = random.Random(2026)
    vals = [difference(rng.choices(pairs, k=len(pairs))) for _ in range(1000)]
    vals = sorted(x for x in vals if x is not None)
    return dict(f1_difference_pp=difference(pairs),
                ci=[vals[int(len(vals)*p)] for p in (.025,.975)])


def norm(s):
    return re.sub(r"[^a-z0-9]", "", unicodedata.normalize("NFKC", s).lower())


def pdf_audit(data, folder):
    audit = {}
    for key in list(data)[:200]:
        path = folder / (key+".pdf")
        if not path.exists():
            continue
        result = analyze([path], mode="rules")[0]
        if result["error"]:
            audit[key] = {"error":True}
            continue
        parsed = [norm(r["text"]) for r in read_paper(path)]
        candidates = [norm(x["quote"]) for x in result["items"]]
        rows = {i:norm(r["text"]) for i, y, r in data[key]}
        assert all(rows.values())
        audit[key] = dict(parsed=[i for i,t in rows.items() if t in parsed],
                          exact=[i for i,t in rows.items() if t in candidates],
                          contained=[i for i,t in rows.items() if any(t in c for c in candidates)],
                          extra=sum(c not in rows.values() for c in candidates),
                          candidates=len(candidates))
    return audit


def summarize_pdf(data, audit):
    gold = {i for k in audit for i, y, _ in data[k] if y}
    summary = dict(downloaded=len(audit), errors=sum("error" in v for v in audit.values()),
                   positive_papers=sum(any(y for _,y,_ in data[k]) for k in audit),
                   gold=len(gold), rows=sum(len(data[k]) for k in audit),
                   candidates=sum(v.get("candidates",0) for v in audit.values()),
                   unaligned=sum(v.get("extra",0) for v in audit.values()))
    for kind in ("parsed","exact","contained"):
        matches = {i for v in audit.values() for i in v.get(kind,[])}
        summary[kind] = dict(all_rows=len(matches), positive=len(matches & gold),
                             recall=round(100*len(matches & gold)/len(gold),2))
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("csv")
    parser.add_argument("--pdfs", type=Path)
    parser.add_argument("--predictions", type=Path)
    parser.add_argument("--audit", type=Path)
    args = parser.parse_args()
    data = corpus(args.csv)
    offline = {key:score(rows, rules) for key, rows in data.items()}
    summary = dict(rules=evaluate(data, offline))
    counts = {"high": [0, 0], "medium": [0, 0]}
    for rows in data.values():
        for _, y, r in rows:
            for candidate in rules.extract([r]):
                counts[candidate["confidence"]][y] += 1
    summary["rule_confidence"] = {k:dict(fp=fp, tp=tp, precision=round(100*tp/(tp+fp), 2))
                                  for k,(fp,tp) in counts.items()}
    if args.predictions:
        model = json.loads(args.predictions.read_text())
        assert set(model) == set(list(data)[:60])
        summary["paired_rules"] = evaluate(data, {k:offline[k] for k in model})
        summary["ollama"] = evaluate(data, model)
        summary["paired_difference"] = delta(data, offline, model)
    if args.pdfs:
        audit = pdf_audit(data, args.pdfs)
        Path("pdf_audit.json").write_text(json.dumps(audit, indent=1))
    elif args.audit:
        audit = json.loads(args.audit.read_text())
    if args.pdfs or args.audit:
        summary["pdfs"] = summarize_pdf(data, audit)
        summary["paired_pdf_rules"] = evaluate(data, {k:offline[k] for k in audit})
        summary["pdfs"]["ids_without_alignment"] = [k for k,v in audit.items() if not v.get("parsed")]
        summary["pdfs"]["missing"] = sorted(set(list(data)[:200]) - set(audit))
    print(json.dumps(summary, indent=2))
