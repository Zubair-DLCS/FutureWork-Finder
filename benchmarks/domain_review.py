"""Prepare blinded training conflicts and matched easy cases for two readers."""
import argparse
from pathlib import Path
from .assist import annotate
from .blind_review import run
from .source_data import canonical, sources


def sample(data, per_cell=25):
    if per_cell < 1:
        raise ValueError("Positive sample size required")
    items = {}
    for domain in ("bio", "nlp"):
        split = domain + "_train"
        groups = data[split]
        records = {(p, i): r for p, rows in groups.items() for i, _, r in rows}
        rows = annotate(groups, domain)
        seen = set()
        for conflict in (True, False):
            for label in (0, 1):
                pool = [a for a in rows if a["source"] == label
                        and (a["proposal"] != label) == conflict]
                if conflict:
                    pool.sort(key=lambda a: (-abs(a["score"] - label), a["uid"]))
                else:
                    pool.sort(key=lambda a: a["uid"])
                count = 0
                for a in pool:
                    key = a["paper"], a["row"]
                    r = records[key]
                    text = canonical(r["text"])
                    if text in seen:
                        continue
                    seen.add(text)
                    items[a["uid"]] = (split, *key, r)
                    count += 1
                    if count == per_cell:
                        break
    return items


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("action", choices=["prepare", "compare", "finish"])
    args = parser.parse_args()
    run(args.action, Path("domain-private/readers"), sample(sources()[0]))
