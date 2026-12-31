"""Run frozen checkpoints on public development papers without reviewer answers."""
import hashlib
import json


from .fresh_review import article_xml, parse, FROZEN
from .source_data import canonical, digest
from futurework import full


def development():
    groups = []
    for field, papers in json.loads(FROZEN.read_text()).items():
        for paper, spec in papers.items():
            if spec['split'] != 'dev':
                continue
            _, sentences = parse(article_xml(paper))
            unique = {}
            for section, text in sentences:
                if canonical(text):
                    unique.setdefault(canonical(text), (section, text))
            rows = list(unique.values())
            if digest(json.dumps(rows, ensure_ascii=False)) != spec['sha256']:
                raise ValueError('Public article text differs from manifest for ' + paper)
            groups.append([(i, digest(json.dumps([field,paper,i,text])),
                            dict(section=section,text=text))
                           for i,(section,text) in enumerate(rows)])
    if len(groups) != 8 or sum(map(len,groups)) != 327:
        raise ValueError('Unexpected public development sample')
    return groups


def predict(groups, name):
    values = {}
    for rows in groups:
        scores, cutoff = full.scores([r for _, _, r in rows], name)
        for (_, uid, _), score in zip(rows, scores, strict=True):
            if not 0 <= score <= 1 or uid in values:
                raise ValueError('Invalid or duplicate score')
            values[uid] = score
    keys = sorted(values)
    if len(keys) != 327:
        raise ValueError('Unexpected development size')
    digest = hashlib.sha256(''.join(keys).encode()).hexdigest()
    # The same order can be reconstructed privately from the original packet.
    print('ORDER', name, digest, cutoff)
    for i in range(0, len(keys), 40):
        print('SCORES', name, i, json.dumps([values[k] for k in keys[i:i+40]]))


if __name__ == '__main__':
    import torch
    torch.set_num_threads(4)
    groups = development()
    for name in ('control', 'expanded'):
        predict(groups, name)
        full.runtime.cache_clear()
