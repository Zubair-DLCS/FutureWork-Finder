"""Paired full-parameter training with fixed, historical development papers."""
import json
from pathlib import Path
import random
import torch
from .assisted_gpu import fit_groups
from .directions import build
from .source_data import summarize


def run():
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA required")
    torch.set_num_threads(2)
    out = Path('expert-output')
    out.mkdir()
    data = build()
    report = dict(counts=summarize(data), gpu=torch.cuda.get_device_name(),
                  torch=str(torch.__version__), seed=2026)
    dev = {**data['nlp_dev'], **data['bio_dev']}
    train = {**data['nlp_train'], **data['bio_train']}
    for name in ('control', 'expanded'):
        if name == 'expanded':
            train.update(data['cord_train'])
        random.seed(2026)
        torch.manual_seed(2026)
        weights = [1.] * sum(map(len, train.values()))
        report[name] = fit_groups(name, data, train, weights, dev, ('cord','nlp','bio'), out)
        (out/'results.json').write_text(json.dumps(report, indent=2))
        print('CHECKPOINT', name, report[name]['sha256'], flush=True)
        torch.cuda.empty_cache()


if __name__ == '__main__':
    run()
