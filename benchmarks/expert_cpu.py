"""Run one full-size model on an isolated CPU runner with no Colab access."""
import hashlib
import json
from pathlib import Path
import random
import sys
import torch
from safetensors.torch import save_file, load_file
from .directions import build
from .full_scibert import FullModel, encode, assess, probabilities
from .train_scibert import select


def checkpoint(net, path, cutoff):
    state = {k:v.contiguous() for k,v in net.state_dict().items()}
    save_file(state, str(path), metadata={'threshold':str(cutoff)})


def preflight(net):
    from tempfile import TemporaryDirectory
    with TemporaryDirectory() as tmp:
        path = Path(tmp)/'check.safetensors'
        checkpoint(net, path, 0.5)
        restored = load_file(str(path))
        assert restored.keys() == net.state_dict().keys()
        assert all(torch.equal(restored[k],v) for k,v in net.state_dict().items())
    print('Verified full checkpoint round trip', flush=True)


def run(name):
    if name not in ('control','expanded'):
        raise ValueError(name)
    torch.set_num_threads(4)
    data = build()
    train = {**data['nlp_train'], **data['bio_train']}
    if name == 'expanded':
        train.update(data['cord_train'])
    dev = {**data['nlp_dev'], **data['bio_dev']}
    random.seed(2026)
    torch.manual_seed(2026)
    net = FullModel()
    n = sum(p.numel() for p in net.parameters() if p.requires_grad)
    assert n == 109329409
    rows, y = encode(net, train)
    valid, gold = encode(net, dev)
    opt = torch.optim.AdamW([dict(params=net.encoder.parameters(),lr=2e-5),
                             dict(params=net.head.parameters(),lr=2e-4)], fused=True)
    order = sorted(range(len(rows)), key=lambda i:len(rows[i]['input_ids']))
    report = dict(name=name, parameters=n, train=len(y), positive=int(y.sum()),
                  torch=str(torch.__version__), device='cpu', history=[])
    path = Path(name+'.safetensors')
    best = None
    for epoch in (1,2):
        blocks = [order[i:i+32] for i in range(0,len(order),32)]
        random.shuffle(blocks)
        net.train()
        for step,ids in enumerate(blocks):
            batch = net.tokenizer.pad([rows[i] for i in ids],return_tensors='pt')
            opt.zero_grad(set_to_none=True)
            loss = torch.nn.functional.binary_cross_entropy_with_logits(net(**batch),y[ids])
            loss.backward()
            if step == 0:
                assert all(p.grad is not None for p in net.parameters())
            torch.nn.utils.clip_grad_norm_(net.parameters(),1.,error_if_nonfinite=True)
            opt.step()
            if step % 50 == 0:
                print(epoch,step,len(blocks),loss.item(),flush=True)
        choice = select(probabilities(net,valid,'cpu'),gold)
        report['history'].append(list(choice))
        if best is None or choice[:2] > best[:2]:
            best = choice
            report.update(epoch=epoch,cutoff=best[-1])
            checkpoint(net, path, best[-1])
    net.load_state_dict(load_file(str(path)))
    with path.open('rb') as f:
        report['sha256'] = hashlib.file_digest(f,'sha256').hexdigest()
    for field in ('cord','bio','nlp'):
        groups = data[field+'_test']
        x,_ = encode(net,groups)
        scores = probabilities(net,x,'cpu')
        assert torch.isfinite(scores).all()
        report[field] = assess(groups,scores,best[-1])
        print('METRICS',field,json.dumps(report[field]),flush=True)
    Path(name+'.json').write_text(json.dumps(report,indent=2))
    print('FINAL',json.dumps(report))


if __name__ == '__main__':
    if sys.argv[1] == 'preflight':
        preflight(FullModel())
    else:
        run(sys.argv[1])
