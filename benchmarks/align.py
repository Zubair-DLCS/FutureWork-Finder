"""Reconstruct sentence IDs without redistributing source text."""
import hashlib
import re
from .ignorance import biomedical
from .fws import corpus

CUE = re.compile(r'\b(?:future|further|more|additional|needed|should|require[sd]?|necessary|warranted|remain\w*|next|could|plan|intend|will|aim|would|potential|recommend\w*)\b', re.I)


def hashkey(x):
    return hashlib.sha256(('align-v1:'+x).encode()).hexdigest()


def sample():
    groups = biomedical()
    data = corpus('fws.csv')
    result = {}
    for domain, source in [('bio',groups),('nlp',data)]:
        keys = sorted(source, key=hashkey)
        if domain == 'nlp':
            keys = [k for k in keys if k.startswith('p')][:60]
        for split, part in [('train',keys[:34]),('dev',keys[34:44]),('test',keys[44:])]:
            selected = []
            for k in part:
                candidates = [(i,r) for i,_,r in source[k] if len(r['text'].split()) >= 6]
                candidates.sort(key=lambda z:hashkey(z[1]['text']))
                positives = [z for z in candidates if CUE.search(z[1]['text'])]
                positives.sort(key=lambda z: not re.search(r"\b(?:studies|trials|research|investigation|future|investigate|explore|researchers|study|experiments)\b",z[1]["text"],re.I))
                rest = [z for z in candidates if not CUE.search(z[1]['text'])]
                for i,r in positives[:2]+rest[:1]:
                    selected.append((k,i,r))
            result[domain+'_'+split] = selected
    return result


if __name__ == '__main__':
    for name,rows in sample().items():
        print(name,len(rows))
        with open(name+'.txt','w') as f:
            for i,(k,idx,r) in enumerate(rows):
                print(i,r['text'],file=f)


def aligned():
    import json
    from pathlib import Path
    from .report import norm
    manifest = json.loads(Path(__file__).with_name('aligned_labels.json').read_text())
    groups = {}
    seen = {}
    for split, items in sample().items():
        subset = {}
        for k,i,r in items:
            label = manifest[split][str(i)]
            if hashkey(r['text']) != label['hash'] or k != label['paper']:
                raise ValueError('Dataset drift')
            key = norm(r['text'])
            if key in seen:
                if seen[key] != label['y']:
                    raise ValueError('Conflicting labels')
                continue
            seen[key] = label['y']
            subset.setdefault(k, []).append((i,label['y'],r))
        groups[split] = subset
    return groups
