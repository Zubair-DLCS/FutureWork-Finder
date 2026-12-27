"""Fixed 100-paper sample. Send only source records to the local extractor."""
import hashlib
import json
import re
import sys
import time
from pathlib import Path

import requests
from futurework import hybrid, rules
from futurework.reader import read_paper


def sample():
    return sorted((f"2024.acl-long.{i}" for i in range(1, 601)),
                  key=lambda k: hashlib.sha256(("fwf-v2:"+k).encode()).digest())[:100]


def load(key, folder):
    pdf = folder / (key+".pdf")
    if not pdf.exists():
        for wait in [1, 3, 8]:
            try:
                response = requests.get("https://aclanthology.org/"+key+".pdf", timeout=40)
                response.raise_for_status()
                if response.content.startswith(b"%PDF"):
                    pdf.write_bytes(response.content)
                    break
            except requests.RequestException:
                pass
            time.sleep(wait)
    return [r for r in read_paper(pdf) if re.search(
        r"^(?:conclu|.* and conclusion)|^future (?:work|research|directions?)", r["section"], re.I)]


def digest(rows):
    return hashlib.sha256(json.dumps(rows, sort_keys=True).encode()).hexdigest()


def predict(rows, extract):
    selected = extract(rows)
    keys = {(r["page"], r["section"], r["quote"]) for r in selected}
    return [i for i,r in enumerate(rows) if (r["page"], r["section"], r["text"]) in keys]


if __name__ == "__main__":
    folder = Path(sys.argv[1])
    folder.mkdir(exist_ok=True)
    shard = int(sys.argv[2])
    for key in sample()[shard::5]:
        result = dict(key=key)
        try:
            rows = load(key, folder)
            result.update(digest=digest(rows), n=len(rows))
            result["selected"] = predict(rows, lambda records: hybrid.extract(records, verify=True))
        except Exception as exc:
            result.update(error=type(exc).__name__, selected=[])
        print("ACL_RESULT " + json.dumps(result), flush=True)
