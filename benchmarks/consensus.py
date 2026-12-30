"""Training-only pseudo-labels and a fixed, one-epoch continuation experiment."""
from collections import Counter
import hashlib
import json
from pathlib import Path
import random
import sys

from .fresh_finish import check


def decision(s, a, b):
    if len({s >= .28, a >= 0, b >= 0}) > 1:
        return 'split'
    if .10 < s < .60 or abs(a) < .15 or abs(b) < .30:
        return 'uncertain'
    return int(s >= .28)


def training(items):
    check(items, json.loads(Path('benchmarks/fresh_manifest.json').read_text()))
    groups = {}
    for uid, (split, key, i, r) in items.items():
        if split.endswith('_train'):
            groups.setdefault(key, []).append((i, uid, r))
    assert len(groups) == 24 and sum(map(len, groups.values())) == 957
    return {k:sorted(rows) for k, rows in groups.items()}


def margins(groups, texts, char):
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.linear_model import LogisticRegression
    from sklearn.svm import LinearSVC
    rows = [row for rs in groups.values() for row in rs]
    vec = TfidfVectorizer(analyzer='char_wb' if char else 'word',
                          ngram_range=(3,5) if char else (1,2), min_df=3,
                          max_features=120000, sublinear_tf=True)
    model = (LinearSVC if char else LogisticRegression)(
        class_weight='balanced', random_state=2026, max_iter=2000, C=2)
    model.fit(vec.fit_transform(r['text'] for _,_,r in rows), [y for _,y,_ in rows])
    return model.decision_function(vec.transform(texts))


def train(net, data):
    import torch
    from .expert_cpu import checkpoint
    from .full_scibert import encode, probabilities
    from .source_data import canonical
    from .directions import paper_id
    groups = training(json.loads(Path('fresh-private/items.json').read_text()))
    records = [row for rows in groups.values() for row in rows]
    texts = [r['text'] for _,_,r in records]
    for split, papers in data.items():
        assert not set(groups).intersection(map(paper_id, papers))
        assert not set(map(canonical, texts)).intersection(
            canonical(r['text']) for rows in papers.values() for _,_,r in rows)
    a = margins(data['nlp_train'], texts, True)
    b = margins({**data['bio_train'], **data['cord_train']}, texts, False)
    x,_ = encode(net, {k:[(i,0,r) for i,_,r in rows] for k,rows in groups.items()})
    s = probabilities(net,x,'cpu').tolist()
    votes = [decision(*v) for v in zip(s,a,b,strict=True)]
    counts = dict(Counter(map(str,votes)))
    print('VOTES', counts, flush=True)
    assert 1 in votes and 0 in votes
    # Commit to each decision without publishing a key to the blind worksheets.
    digest = hashlib.sha256(json.dumps([(r[1],v) for r,v in zip(records,votes)]).encode()).hexdigest()
    ids = sorted((i for i,v in enumerate(votes) if type(v) is int),
                 key=lambda i:len(x[i]['input_ids']))
    blocks = [ids[i:i+16] for i in range(0,len(ids),16)]
    random.Random(2026).shuffle(blocks)
    net.train()
    opt = torch.optim.AdamW(net.parameters(), lr=2e-6, fused=True)
    for step, block in enumerate(blocks):
        batch = net.tokenizer.pad([x[i] for i in block],return_tensors='pt')
        y = torch.tensor([votes[i] for i in block],dtype=torch.float)
        opt.zero_grad(set_to_none=True)
        loss = torch.nn.functional.binary_cross_entropy_with_logits(net(**batch),y)
        loss.backward()
        if not step:
            assert all(p.grad is not None for p in net.parameters())
        torch.nn.utils.clip_grad_norm_(net.parameters(),1.,error_if_nonfinite=True)
        opt.step()
        if step % 10 == 0:
            print('TRAIN',step,len(blocks),loss.item(),flush=True)
    path = Path('candidate.safetensors')
    checkpoint(net,path,.28)
    with path.open('rb') as f:
        sha = hashlib.file_digest(f,'sha256').hexdigest()
    print('CANDIDATE',sha,digest)
    Path('candidate.json').write_text(json.dumps(dict(sha=sha, votes=counts, decisions=digest)))


def run(mode):
    import torch
    from safetensors.torch import load_file
    from .directions import build
    from .full_scibert import FullModel, encode, probabilities, assess
    from futurework.full import MODELS, verify
    torch.set_num_threads(4)
    torch.manual_seed(2026)
    net = FullModel()
    assert sum(p.numel() for p in net.parameters() if p.requires_grad)==109329409
    data = build()
    if mode == 'train':
        path = Path('weights/expanded.safetensors')
        verify(path,MODELS['expanded'][0])
        net.load_state_dict(load_file(str(path)))
        train(net,data)
        return
    path = Path('candidate.safetensors')
    verify(path,json.loads(Path('candidate.json').read_text())['sha'])
    net.load_state_dict(load_file(str(path)))
    if mode == 'compare':
        from .report import delta
        def pred(keys, scores):
            values = iter(scores.tolist())
            return {k:dict(pred=[i for i,_,_ in rows if next(values)>=.28])
                    for k,rows in keys.items()}
        for field in ('cord_dev','cord_test','bio_test'):
            groups = data[field]
            x,_ = encode(net,groups)
            scores = probabilities(net,x,'cpu')
            assert torch.isfinite(scores).all()
            print('RESULT',field,json.dumps(assess(groups,scores,.28)),flush=True)
            if field == 'cord_dev':
                base = Path('weights/expanded.safetensors')
                verify(base,MODELS['expanded'][0])
                net.load_state_dict(load_file(str(base)))
                original = probabilities(net,x,'cpu')
                assert torch.isfinite(original).all()
                print('REFERENCE',json.dumps(assess(groups,original,.28)))
                print('PAIRED',json.dumps(delta(groups,pred(groups,original),pred(groups,scores))))
                net.load_state_dict(load_file(str(path)))
        return
    groups = data['nlp_test']
    part = {k:v for i,(k,v) in enumerate(sorted(groups.items())) if i%8==int(mode)}
    x,_ = encode(net,part)
    scores = probabilities(net,x,'cpu')
    assert torch.isfinite(scores).all()
    print('SHARD',mode,json.dumps(assess(part,scores,.28)),flush=True)


if __name__ == '__main__':
    run(sys.argv[1])
