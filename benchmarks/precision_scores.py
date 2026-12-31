"""Cache frozen SciBERT margins for the historical public development and test papers."""
import json
from pathlib import Path
import sys

FIELDS = [d + '_' + split for split in ('dev', 'test') for d in ('nlp', 'bio', 'cord')]


def shard(index):
    import torch
    from safetensors.torch import load_file
    from futurework.full import MODELS, verify
    from .directions import build
    from .full_scibert import FullModel, encode, probabilities

    torch.set_num_threads(4)
    path = Path('weights/expanded.safetensors')
    verify(path, MODELS['expanded'][0])
    net = FullModel()
    net.load_state_dict(load_file(str(path)))
    net.eval()
    data = build()
    result = {}
    for field in FIELDS:
        groups = data[field]
        part = {k:groups[k] for k in sorted(groups)[index::8]}
        if not part:
            continue
        x, _ = encode(net, part)
        scores = probabilities(net, x, 'cpu')
        assert len(scores) == len(x) and torch.isfinite(scores).all()
        values = iter(scores.tolist())
        result[field] = {k:[[i,next(values)] for i,_,_ in rows] for k,rows in part.items()}
        print(field, len(x), flush=True)
    Path(f'part-{index}.json').write_text(json.dumps(result))


if __name__ == '__main__':
    shard(int(sys.argv[1]))
