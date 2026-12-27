"""Compare with the original rules, which never trained on the ACL partition."""
import json
from .encode_scibert import datasets
from .report import evaluate
from .fws import rules, score


def baseline(groups):
    return evaluate(groups, {k: score(rows, rules) for k,rows in groups.items()})


if __name__ == '__main__':
    data, citations = datasets()
    acl = {k: v for k,v in data.items() if k.startswith('p')}
    print(json.dumps(dict(acl=baseline(acl), multicite=baseline(citations)), indent=2))
