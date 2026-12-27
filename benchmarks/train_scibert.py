"""Select a single checkpoint and cutoff on development papers only."""
import base64
import json
import sys
from pathlib import Path

import torch
from safetensors.torch import save, load

from .encode_scibert import datasets, records
from .report import evaluate, norm
from futurework.scibert import base, classifier, parameters


def split(data):
    acl = [k for k in data if k.startswith('p')]
    seen = {norm(r['text']) for k in acl for _,_,r in data[k]}
    dev, train = [], []
    for k in data:
        if not k.startswith(('d','n')):
            continue
        keys = {norm(r['text']) for _,_,r in data[k]}
        if keys & seen:
            continue
        if len(dev) < 800:
            dev.append(k)
            seen.update(keys)
        else:
            train.append(k)
    return train, dev, acl


def select(scores, labels):
    candidates = []
    for i in range(1, 100):
        pred = scores >= i/100
        tp = int(labels[pred].sum())
        p = tp / max(1, int(pred.sum()))
        r = tp / int(labels.sum())
        f = 2*p*r / max(p+r, 1e-12)
        candidates.append((p >= .90 and r >= .85, f, p, r, i/100))
    return max(candidates)


@torch.no_grad()
def predict(net, x):
    net.eval()
    return torch.cat([net(b).sigmoid() for b in x.split(512)])


def fit(net, x, y, dev_x, dev_y):
    trainable = parameters(net)
    optim = torch.optim.AdamW(list(trainable.values()), lr=.001)
    best = None
    for epoch in range(1, 11):
        net.train()
        for ids in torch.randperm(len(y)).split(128):
            logits = net(x[ids])
            loss = torch.nn.functional.binary_cross_entropy_with_logits(logits, y[ids])
            optim.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(list(trainable.values()), 1.)
            optim.step()
        state = save({k: v.detach().half() for k,v in trainable.items()})
        net.load_state_dict(load(state), strict=False)
        result = select(predict(net, dev_x), dev_y)
        print(epoch, result, flush=True)
        if best is None or result[:2] > best[:2]:
            best = result
            artifact = dict(epoch=epoch, threshold=result[-1],
                            weights=base64.b64encode(state).decode())
    net.load_state_dict(load(base64.b64decode(artifact['weights'])), strict=False)
    return artifact


def main(shards):
    torch.set_num_threads(4)
    data, citations = datasets()
    rows = records(data, citations)
    features = torch.empty(len(rows), 1536)
    for i in range(shards):
        chunk = torch.load(f'features-{i}.pt', weights_only=True)
        assert chunk.shape == features[i::shards].shape
        features[i::shards] = chunk
    assert torch.isfinite(features).all()
    positions = {id(row): i for i,row in enumerate(rows)}
    train, dev, acl = split(data)

    def xy(groups, keys):
        items = [(positions[id(r)], y) for k in keys for _,y,r in groups[k]]
        return features[[i for i,_ in items]], torch.tensor([y for _,y in items]).float()

    _, model = base('model')
    torch.manual_seed(2026)
    net = classifier(model)
    train_x, train_y = xy(data, train)
    artifact = fit(net, train_x, train_y, *xy(data, dev))
    Path('scibert.json').write_text(json.dumps(artifact))

    def test(groups, keys):
        x, _ = xy(groups, keys)
        selected = iter((predict(net, x) >= artifact['threshold']).tolist())
        predictions = {k: dict(pred=[i for i,_,_ in groups[k] if next(selected)], unverified=0)
                       for k in keys}
        return evaluate(groups, predictions)

    report = dict(train_ids=len(train), train_rows=len(train_y), train_positive=int(train_y.sum()),
                  excluded_ids=len(data)-len(train)-len(dev)-len(acl),
                  epoch=artifact['epoch'], threshold=artifact['threshold'],
                  development=test(data, dev), acl=test(data, acl),
                  multicite=test(citations, list(citations)))
    print(json.dumps(report))
    Path('scibert_results.json').write_text(json.dumps(report, indent=2)+'\n')


if __name__ == '__main__':
    main(int(sys.argv[1]))
