"""Audit the joint checkpoint on original annotations outside fit and development."""
from pathlib import Path
import json
import sys
import torch
from safetensors import safe_open
from safetensors.torch import load_file
from .align import aligned, biomedical, corpus
from .report import evaluate, norm
from .full_scibert import FullModel, encode, probabilities


def sources():
    aligned_groups = aligned()
    reserved = {k:v for name,groups in aligned_groups.items() if not name.endswith('_test')
                for k,v in groups.items()}
    seen = {norm(r['text']) for rows in reserved.values() for _,_,r in rows}
    data = corpus('fws.csv')
    domains = dict(acl={k:v for k,v in data.items() if k.startswith('p')}, bio=biomedical())
    return {name:{k:v for k,v in groups.items() if k not in reserved and
                  not any(norm(r['text']) in seen for _,_,r in v)}
            for name,groups in domains.items()}


def shard(path, index, total, device="cpu"):
    torch.set_num_threads(4)
    net = FullModel().to(device)
    net.load_state_dict(load_file(path))
    with safe_open(path,framework='pt') as f:
        cutoff = float(f.metadata()['threshold'])
    results = {}
    for name,groups in sources().items():
        subset = {k:groups[k] for k in sorted(groups)[index::total]}
        tokens,_ = encode(net,subset)
        values = probabilities(net,tokens,device)
        yes = iter((values >= cutoff).tolist())
        results[name] = {k:dict(pred=[i for i,_,_ in rows if next(yes)],unverified=0)
                         for k,rows in subset.items()}
    Path(f'pred-{index}.json').write_text(json.dumps(results))


def summarize(total, destination='external_cpu.json'):
    chunks = [json.loads(Path(f'pred-{i}.json').read_text()) for i in range(total)]
    result = {}
    for name,groups in sources().items():
        pred = {k:v for chunk in chunks for k,v in chunk[name].items()}
        assert pred.keys() == groups.keys() and sum(len(c[name]) for c in chunks)==len(groups)
        result[name] = evaluate(groups,pred)
    print(json.dumps(result))
    Path(destination).write_text(json.dumps(result,indent=2)+'\n')


if __name__ == '__main__':
    if sys.argv[1]=='summary':
        summarize(int(sys.argv[2]))
    else:
        shard(sys.argv[1],int(sys.argv[2]),int(sys.argv[3]))
