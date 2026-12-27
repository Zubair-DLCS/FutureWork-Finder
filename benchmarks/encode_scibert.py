import sys
import torch
from .fws import corpus
from .hybrid_report import citation_groups
from futurework.scibert import base, encode


def datasets():
    data = corpus('fws.csv')
    citations, _ = citation_groups('mc.json', data)
    return data, citations


def records(data, citations):
    return [r for groups in (data, citations) for rows in groups.values() for _, _, r in rows]


if __name__ == '__main__':
    shard, total = map(int, sys.argv[1:])
    torch.set_num_threads(4)
    rows = records(*datasets())[shard::total]
    tokenizer, model = base('model')
    features = encode(tokenizer, model, rows)
    torch.save(features.half(), f'features-{shard}.pt')
