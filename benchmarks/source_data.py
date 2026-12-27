"""Rebuild two source-specific datasets. No pilot labels are imported."""
import hashlib
import json
from pathlib import Path
import re
import unicodedata


def digest(text):
    return hashlib.sha256(text.encode()).hexdigest()


def canonical(text):
    return ''.join(c for c in unicodedata.normalize('NFKC', text).casefold() if c.isalnum())


def build(fws, bio):
    # Reserve ACL, then biomedical test/dev/train, then EMNLP and NAACL.
    # Entire papers are removed on cross-split overlap, including context.
    parts, excluded, owners = {}, {}, {}
    def take(name, source, ids, limit=None):
        part = parts[name] = {}
        excluded[name] = []
        local = set()
        for k in ids:
            if limit is not None and len(part) >= limit:
                break
            rows = source[k]
            keys = {canonical(r['text']) for _,_,r in rows} - {''}
            if not keys or k in owners or keys.intersection(owners):
                excluded[name].append(k)
                continue
            if any(y not in (0,1) for _,y,_ in rows):
                raise ValueError('Invalid label')
            part[k] = rows
            local.update(keys)
        owners.update(dict.fromkeys(local | set(part), name))

    take('nlp_test', fws, [k for k in fws if k.startswith('p')])
    ids = sorted(bio, key=lambda k: digest('align-v1:'+k))
    take('bio_test', bio, ids[44:])
    take('bio_dev', bio, ids[34:44])
    take('bio_train', bio, ids[:34])
    fit = [k for k in fws if k.startswith(('d','n'))]
    take('nlp_dev', fws, fit, 800)
    take('nlp_train', fws, [k for k in fit if k not in parts['nlp_dev'] and k not in excluded['nlp_dev']])
    return parts, excluded


def sources():
    from .fws import corpus
    from .ignorance import biomedical
    return build(corpus('fws.csv'), biomedical())


def index(parts):
    for split, groups in parts.items():
        for paper, rows in groups.items():
            for i,y,r in rows:
                yield dict(split=split, paper=paper, row=i, label=y,
                           origin='FWS' if split.startswith('nlp') else 'Ignorance-projected',
                           sha256=digest(r['text']))


def summarize(parts):
    result = {}
    for name, groups in parts.items():
        labels = [y for rows in groups.values() for _,y,_ in rows]
        if set(labels) != {0,1}:
            raise ValueError('Missing class in '+name)
        result[name] = dict(papers=len(groups), n=len(labels), positives=sum(labels),
                            negatives=len(labels)-sum(labels))
    return result


if __name__ == '__main__':
    parts, excluded = sources()
    dest = Path('source-audit')
    dest.mkdir(exist_ok=True)
    path = dest/'index.jsonl'
    path.write_text(''.join(json.dumps(row, sort_keys=True)+'\n' for row in index(parts)),encoding='utf8')
    report = dict(counts=summarize(parts), excluded=excluded,
                  index_sha256=hashlib.sha256(path.read_bytes()).hexdigest())
    print(json.dumps(report))
    (dest/'counts.json').write_text(json.dumps(report,indent=2)+'\n')
