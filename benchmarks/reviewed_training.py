"""Revalidate both reviewers and adjudications before GPU fine-tuning."""
import argparse
import hashlib
import json
from pathlib import Path
from .blind_review import read, resolve, compare, sample
from .source_data import index, sources, summarize


def verified(folder, items):
    a,b = [read(folder/(role+'.csv'),items) for role in ('A','B')]
    pending,stats = compare(items,a,b)
    decisions = read(folder/'adjudicate.csv',pending,True)
    data = resolve(items,a,b,decisions)
    saved = json.loads((folder/'reviewed.json').read_text())
    expected = [dict(row,origin='dual-review') for row in index(data)]
    if saved != dict(agreement=stats, rows=expected):
        raise ValueError('Review files disagree with frozen labels')
    return data


def train(folder, papers, output):
    import torch
    from .full_scibert import experiment
    if not torch.cuda.is_available():
        raise RuntimeError('CUDA required')
    data = verified(folder,sample(sources()[0],papers))
    expected = {f'{d}_{s}' for d in ('nlp','bio') for s in ('train','dev','test')}
    if set(data)!=expected:
        raise ValueError('Missing domain or split')
    report = dict(counts=summarize(data), gpu=torch.cuda.get_device_name(),
                  torch=str(torch.__version__),review_sha256=hashlib.sha256(
                  (folder/'reviewed.json').read_bytes()).hexdigest())
    output.mkdir(parents=True,exist_ok=False)
    for mode in ('joint','nlp','bio'):
        report[mode] = experiment(mode,data,output,'cuda')
        (output/'metrics.json').write_text(json.dumps(report,indent=2)+'\n')


if __name__=='__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--folder',type=Path,default=Path('private-review'))
    parser.add_argument('--papers',type=int,default=2)
    parser.add_argument('--output',type=Path,default=Path('reviewed-cuda'))
    args = parser.parse_args()
    train(args.folder,args.papers,args.output)
