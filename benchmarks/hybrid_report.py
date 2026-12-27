"""Evaluate frozen extractors without passing labels into the application."""
from collections import defaultdict
import hashlib
import html
import json
from pathlib import Path
import re
import sys

from .acl24 import sample, load, predict, digest
from .paired_live import heldout
from .fws import corpus, score
from .report import evaluate, norm, delta, summarize_pdf, pdf_audit
from futurework import hybrid, rules


def compare(groups, live=None):
    base = {k:score(rows, rules) for k,rows in groups.items()}
    new = {k:score(rows, hybrid) for k,rows in groups.items()}
    result = dict(rules=evaluate(groups,base), hybrid=evaluate(groups,new),
                  change=delta(groups,base,new))
    if live is not None:
        result["context"] = evaluate(groups,live)
        result["context_change"] = delta(groups,base,live)
    return result


def holdout(data):
    groups = heldout(data)
    return compare(groups)


def citation_groups(path, data):
    content = Path(path).read_bytes()
    assert hashlib.sha256(content).hexdigest() == "6355cc6badc6d15dd963e9b5e229fc9f4ed8a5c10f7a2ea2a02cf89f592e805e"
    seen = {norm(row["text"]) for rows in data.values() for _,_,row in rows}
    examples = {}
    excluded = set()
    for entry in json.loads(content).values():
        labels = defaultdict(set)
        for role, info in entry["y"].items():
            for sid in info["cite_sentences"]:
                labels[sid].add(role)
        for sent in entry["x"]:
            sid = sent["sent_id"]
            text = html.unescape(re.sub("<[^>]*>", "", sent["text"])).strip()
            key = sid.split("-")[0]
            if norm(text) in seen:
                excluded.add(key)
            if sid in labels and labels[sid] != {"@UNSURE@"}:
                y = int("@FUT@" in labels[sid])
                examples[sid] = (key, max(y, examples.get(sid, ("",0))[1]), text)
    groups = defaultdict(list)
    for i,(key,y,text) in enumerate(examples.values()):
        if key not in excluded:
            groups[key].append((i,y,dict(text=text, page=1, section="Citation context")))
    return groups, len(excluded)


def citation_transfer(path, data):
    groups, excluded = citation_groups(path, data)
    return dict(excluded=excluded, **compare(groups))


def audit(data, folder):
    audit = pdf_audit(data, folder, mode="hybrid")
    return summarize_pdf(data, audit)


def acl(rows, predictions, data):
    labels = json.loads(Path("benchmarks/acl24_labels.json").read_text())
    groups, live = {}, {}
    index = 0
    seen = {norm(row["text"]) for records in data.values() for _,_,row in records}
    duplicate = 0
    assert set(rows) == set(sample())
    assert set(predictions) == set(rows)
    for key, records in rows.items():
        pred = predictions[key]
        assert pred["digest"] == digest(records), key
        assert set(pred["selected"]) <= set(range(len(records)))
        gold = labels.get(key.split(".")[-1], [])
        assert set(gold) <= set(range(len(records)))
        if not records:
            continue
        duplicate += sum(norm(r["text"]) in seen for r in records)
        groups[key] = [(index+i,int(i in gold),r) for i,r in enumerate(records)]
        live[key] = dict(pred=[index+i for i in pred["selected"]],unverified=0)
        if pred.get("error"):
            live[key]["error"] = pred["error"]
        index += len(records)
    return dict(overlap_rows=duplicate, **compare(groups,live))


if __name__ == "__main__":
    data = corpus(sys.argv[1])
    if sys.argv[2] == "base":
        results = dict(fws=holdout(data), multicite=citation_transfer(sys.argv[3],data),
                       pdfs=audit(data,Path(sys.argv[4])))
    elif sys.argv[2] == "paired":
        held = heldout(data)
        groups = {k:held[k] for k in list(held)[:100]}
        predictions = json.loads(Path("benchmarks/paired_predictions.json").read_text())
        assert set(groups) == set(predictions)
        results = compare(groups,predictions)
    else:
        source = Path(sys.argv[2])
        rows = ({key:load(key,source) for key in sample()} if source.is_dir()
                else json.loads(source.read_text()))
        pred = json.loads(Path("benchmarks/acl24_predictions.json").read_text())
        results = acl(rows,pred,data)
    print(json.dumps(results,indent=2))
