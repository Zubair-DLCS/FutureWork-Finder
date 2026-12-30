"""Score only the training partition. No text or human responses in logs."""
from pathlib import Path
import hashlib
import json
import torch
from safetensors.torch import load_file
from .full_scibert import FullModel, encode, probabilities
from .fresh_finish import check

HASHES = {
    'control': '239e7b076efb633e18161a21d6566f435f4be07556bb9fbfb1784eaf7a6534d5',
    'expanded': '8f8801535ef4679849f99fe5029b04c6c1b4e3075c9c13daa93a271f188ea786',
}


def main():
    items = json.loads(Path('fresh-private/items.json').read_text(encoding='utf8'))
    check(items, json.loads(Path('benchmarks/fresh_manifest.json').read_text()))
    groups = {}
    for uid, (split, paper, i, r) in items.items():
        if split.endswith('_train'):
            groups.setdefault(paper, []).append((i, uid, r))
    ordered = {k:sorted(v) for k,v in groups.items()}
    ids = [uid for rows in ordered.values() for _,uid,_ in rows]
    assert len(ids)==len(set(ids))==957 and len(groups)==24
    torch.set_num_threads(4)
    net = FullModel()
    tokens,_ = encode(net,{k:[(i,0,r) for i,_,r in rows] for k,rows in ordered.items()})
    for name, expected in HASHES.items():
        path = Path('weights')/(name+'.safetensors')
        with path.open('rb') as stream:
            assert hashlib.file_digest(stream,'sha256').hexdigest()==expected
        net.load_state_dict(load_file(str(path)),strict=True)
        scores = probabilities(net,tokens,'cpu')
        assert torch.isfinite(scores).all()
        for uid,score in zip(ids,scores.tolist(),strict=True):
            print('SIGNAL',name,uid,format(score,'.8f'))


if __name__=='__main__':
    main()
