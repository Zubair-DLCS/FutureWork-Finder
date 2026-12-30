"""Reproduce coordinator-only vote details locally after a consensus run."""
import csv
import hashlib
import json
from pathlib import Path

from .consensus import decision, margins, training


def audit():
    import torch
    from safetensors.torch import load_file
    from .directions import build
    from .full_scibert import FullModel, encode, probabilities
    from futurework.full import MODELS, verify
    torch.set_num_threads(4)
    torch.manual_seed(2026)
    net = FullModel()
    path = Path('weights/expanded.safetensors')
    verify(path, MODELS['expanded'][0])
    net.load_state_dict(load_file(str(path)))
    data = build()
    groups = training(json.loads(Path('fresh-private/items.json').read_text()))
    records = [row for rows in groups.values() for row in rows]
    texts = [r['text'] for _,_,r in records]
    a = margins(data['nlp_train'], texts, True)
    b = margins({**data['bio_train'], **data['cord_train']}, texts, False)
    x,_ = encode(net, {k:[(i,0,r) for i,_,r in rows] for k,rows in groups.items()})
    s = probabilities(net,x,'cpu').tolist()
    rows = [(record[1],decision(score,left,right),score,left,right)
            for record,score,left,right in zip(records,s,a,b,strict=True)]
    digest = hashlib.sha256(json.dumps([r[:2] for r in rows]).encode()).hexdigest()
    if digest != json.loads(Path('candidate.json').read_text())['decisions']:
        raise ValueError('Decisions differ from training run. No export written.')
    with Path('fresh-private/consensus.csv').open('x',newline='',encoding='utf8') as f:
        writer = csv.writer(f)
        writer.writerow(['id','ai_only','scibert','svm_margin','logistic_margin'])
        writer.writerows(rows)


if __name__ == '__main__':
    audit()
