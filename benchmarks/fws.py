"""Evaluate the installed extraction functions. Never log article text."""
import csv
import hashlib
import json
import re
import sys
from collections import defaultdict
from pathlib import Path
from futurework import llm, rules

SHA256 = "748ac27fdd60c97d752f1d3771fa108c670881756c89ee4cb66cbd8a6de603c4"


def corpus(path):
    assert hashlib.sha256(Path(path).read_bytes()).hexdigest() == SHA256
    data = defaultdict(list)
    with open(path, encoding="utf8", newline="") as stream:
        for index, r in enumerate(csv.DictReader(stream)):
            section = re.sub(r"^(?:\d+(?:\.\d+)*|[IVX]+|[A-H])[.)]?\s+", "", r["chapter"])
            data[r["id"]].append((index, int(r["label"]), dict(
                text=" ".join(r["text"].split()).capitalize(), section=section, page=1)))
    # The source CSV is sorted by label. Break that ordering without using labels.
    for rows in data.values():
        rows.sort(key=lambda row: hashlib.sha256(row[2]["text"].encode()).digest())
    return dict(sorted(data.items(), key=lambda kv: hashlib.sha256(("fwf-v1:" + kv[0]).encode()).digest()))


def score(rows, engine):
    items = engine.extract([record for _, _, record in rows])
    quotes = {x["quote"] for x in items if x["confidence"] != "UNVERIFIED"}
    return dict(pred=sorted(i for i, y, r in rows if r["text"] in quotes),
                unverified=sum(x["confidence"] == "UNVERIFIED" for x in items))


if __name__ == "__main__":
    data = corpus(sys.argv[1])
    shard = int(sys.argv[2])
    for paper in list(data)[:60][shard::6]:
        try:
            result = score(data[paper], llm)
        except Exception as exc:
            result = dict(pred=[], unverified=0, error=type(exc).__name__)
        print("FWS_RESULT " + json.dumps(dict(paper=paper, **result)), flush=True)
