"""Additional unseen ACL 2024 sample for the offline default. No model selection."""
import hashlib
import json
import sys
from pathlib import Path
from .acl24 import load, digest
from .hybrid_report import compare
from .fws import corpus
from .report import norm


def sample():
    return sorted((f"2024.acl-long.{i}" for i in range(601, 865)),
                  key=lambda k: hashlib.sha256(("fwf-locked:"+k).encode()).digest())[:50]


def evaluate(rows, labels, data):
    training = {norm(r["text"]) for group in data.values() for _,_,r in group}
    assert set(rows) == set(sample())
    groups, excluded, empty, fingerprints = {}, [], [], {}
    index = 0
    for key, records in rows.items():
        fingerprints[key] = digest(records)
        if not records:
            empty.append(key)
            continue
        if any(norm(r["text"]) in training for r in records):
            excluded.append(key)
            continue
        gold = labels.get(key.split(".")[-1], [])
        assert set(gold) <= set(range(len(records)))
        groups[key] = [(index+i,int(i in gold),r) for i,r in enumerate(records)]
        index += len(records)
    return dict(excluded=excluded, empty=empty, **compare(groups), fingerprints=fingerprints)


if __name__ == "__main__":
    source = Path(sys.argv[2])
    records = ({key:load(key, source) for key in sample()} if source.is_dir()
               else json.loads(source.read_text()))
    labels = json.loads(Path("benchmarks/locked_labels.json").read_text())
    report = evaluate(records, labels, corpus(sys.argv[1]))
    print(json.dumps(report,indent=2))
