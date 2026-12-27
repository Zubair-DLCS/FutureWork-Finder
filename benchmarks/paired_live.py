"""Fixed first 100 eligible holdout IDs, independent of scores or prevalence."""
import json
import sys
from .fws import corpus, score
from .report import norm
from futurework import hybrid


def heldout(data):
    keys = list(data)
    seen = {norm(row["text"]) for k in keys[1800:] for _,_,row in data[k]}
    return {k: data[k] for k in keys[200:1800]
            if not any(norm(row["text"]) in seen for _,_,row in data[k])}


class Context:
    @staticmethod
    def extract(records):
        return hybrid.extract(records, verify=True)


if __name__ == "__main__":
    data = heldout(corpus(sys.argv[1]))
    for key in list(data)[:100][int(sys.argv[2])::10]:
        try:
            result = score(data[key], Context)
        except Exception as exc:
            result = dict(pred=[], error=type(exc).__name__, unverified=0)
        print("HY_RESULT " + json.dumps(dict(key=key, **result)), flush=True)
