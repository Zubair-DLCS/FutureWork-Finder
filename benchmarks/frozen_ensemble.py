"""Label-free inference on public papers. Publish only a fingerprint for test predictions."""
import json
from pathlib import Path
import sys
from .ensemble import blend, measure
from .fresh_review import article_xml, parse, FROZEN
from .source_data import canonical, digest
from .validation_scores import development
from futurework import context, full

WEIGHT = 2  # tenths for control
CUTOFF = 0.8102680444717407
HASHES = {
    'control':'e2891c0904cac56778a34c9d388e18fa3e95fb6891a9505aa13bb05c422efa6c',
    'expanded':'61905ee8f7be262d05efd5129dc72577198cadc0df317b5866f0feee242b23bd',
}


def test_papers():
    groups = []
    for field, papers in json.loads(FROZEN.read_text()).items():
        for paper, spec in papers.items():
            if spec['split'] != 'test':
                continue
            _, sentences = parse(article_xml(paper))
            unique = {}
            for heading,text in sentences:
                if canonical(text):
                    unique.setdefault(canonical(text),(heading,text))
            rows = list(unique.values())
            if digest(json.dumps(rows,ensure_ascii=False)) != spec['sha256']:
                raise ValueError('Source drift for '+paper)
            groups.append([(i,digest(json.dumps([field,paper,i,text])),dict(section=s,text=text))
                           for i,(s,text) in enumerate(rows)])
    if len(groups)!=16 or sum(map(len,groups))!=756:
        raise ValueError('Incomplete test sample')
    return groups


def fingerprint(pred):
    return digest(json.dumps(sorted(pred.items()),separators=(',',':')))


def infer(groups):
    import torch
    from safetensors.torch import load_file
    from .implicit import encode
    from .full_scibert import FullModel, probabilities
    torch.set_num_threads(4)
    net = FullModel()
    keys, pairs = [], []
    for group in groups:
        keys.extend(uid for _,uid,_ in group)
        pairs.extend(context.pairs([r for _,_,r in group]))
    if len(keys)!=len(set(keys)):
        raise ValueError('Duplicate IDs')
    rows = encode(net.tokenizer,pairs)
    scores = {}
    for model, sha in HASHES.items():
        path = Path('model')/('implicit-'+model+'.safetensors')
        full.verify(path,sha)
        net.load_state_dict(load_file(str(path)),strict=True)
        scores[model] = probabilities(net,rows,'cpu').tolist()
    return {uid:int(blend(a,b,WEIGHT)>=CUTOFF)
            for uid,a,b in zip(keys,scores['control'],scores['expanded'],strict=True)}


def evaluate(pred, reviewed, expected):
    if fingerprint(pred)!=expected:
        raise ValueError('Frozen prediction fingerprint mismatch')
    labels = {}
    for row in reviewed['rows']:
        uid = row['id']
        if uid in labels or not row['split'].endswith('_test') or row['label'] not in (0,1,None):
            raise ValueError('Invalid adjudication record')
        labels[uid] = row['label']
    if labels.keys()!=pred.keys() or len(labels)!=756:
        raise ValueError('Review must contain exactly the frozen test IDs')
    ids = [k for k in labels if labels[k] is not None]
    if not ids:
        raise ValueError('All decisions unresolved')
    return dict(excluded=len(labels)-len(ids),
                metrics=measure([(k,labels[k]) for k in ids],[pred[k] for k in ids]))


if __name__ == '__main__':
    if len(sys.argv)==1:
        for split, get in [('dev',development), ('test',test_papers)]:
            predictions = infer(get())
            print('FROZEN',split,len(predictions),fingerprint(predictions),flush=True)
    elif len(sys.argv)==3:
        reviewed = json.loads(Path(sys.argv[1]).read_text(encoding='utf8'))
        print(json.dumps(evaluate(infer(test_papers()),reviewed,sys.argv[2]),indent=2))
    else:
        raise SystemExit('Supply reviewed.json and the frozen test fingerprint together')
