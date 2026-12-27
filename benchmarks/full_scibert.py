"""Full SciBERT fine-tuning. CPU reference and CUDA trials have separate outputs."""
import argparse
import hashlib
import json
from pathlib import Path
import random

import torch
from torch import nn
from safetensors.torch import save_file, load_file


from .align import aligned
from .report import evaluate
from .train_scibert import select
from .train_context import mine
from futurework import scibert, context


class FullModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.tokenizer, self.encoder = scibert.base('model')
        self.encoder.requires_grad_(True)
        self.head = nn.Sequential(nn.Dropout(.1),nn.Linear(1536,1))

    def forward(self, **batch):
        h = self.encoder(**batch).last_hidden_state
        target = (batch['attention_mask']*(1-batch['token_type_ids'])).unsqueeze(-1)
        mean = (h*target).sum(1)/target.sum(1)
        return self.head(torch.cat([h[:,0],mean],1)).flatten()


def encode(net, groups):
    examples, labels = [], []
    for rows in groups.values():
        examples.extend(context.pairs([r for _,_,r in rows]))
        labels.extend(y for _,y,_ in rows)
    return context.tokenize(net.tokenizer, examples), torch.tensor(labels,dtype=torch.float)


def batches(net, rows, order, device):
    for ids, batch in context.batches(net.tokenizer, rows, order, size=8):
        yield ids, batch.to(device)


@torch.no_grad()
def probabilities(net, rows, device):
    net.eval()
    order = sorted(range(len(rows)),key=lambda i:len(rows[i]['input_ids']))
    values = torch.empty(len(rows))
    for ids,batch in batches(net,rows,order,device):
        values[ids] = net(**batch).sigmoid().cpu()
    return values


def assess(groups, values, cutoff):
    yes = iter((values >= cutoff).tolist())
    pred = {k:dict(pred=[i for i,_,_ in rows if next(yes)], unverified=0)
            for k,rows in groups.items()}
    return evaluate(groups,pred)


def experiment(name, data, output, device):
    random.seed(2026)
    torch.manual_seed(2026)
    domains = ['bio','nlp'] if name == 'joint' else [name]
    train = {k:v for d in domains for k,v in data[d+'_train'].items()}
    dev = {k:v for d in domains for k,v in data[d+'_dev'].items()}
    net = FullModel().to(device)
    assert len(net.encoder.encoder.layer) == 12
    assert all(p.requires_grad for p in net.parameters())
    rows,y = encode(net,train)
    val,gold = encode(net,dev)
    opt = torch.optim.AdamW([dict(params=net.encoder.parameters(),lr=2e-5),
                             dict(params=net.head.parameters(),lr=2e-4)])
    best, hard, history = None, [], []
    path = output/(name+'.safetensors')
    for epoch in range(1,5):
        net.train()
        order = list(range(len(rows)))+hard
        random.shuffle(order)
        for step,(ids,batch) in enumerate(batches(net,rows,order,device)):
            opt.zero_grad(set_to_none=True)
            loss = nn.functional.binary_cross_entropy_with_logits(net(**batch),y[ids].to(device))
            loss.backward()
            if step == 0:
                assert all(p.grad is not None for p in net.parameters())
            torch.nn.utils.clip_grad_norm_(net.parameters(),1.,error_if_nonfinite=True)
            opt.step()
        choice = select(probabilities(net,val,device),gold)
        history.append(dict(epoch=epoch,dev_precision=choice[2],dev_recall=choice[3],
                            dev_f1=choice[1],cutoff=choice[4],hard_negatives=len(hard)))
        print(name,history[-1],flush=True)
        if best is None or choice[:2] > best[:2]:
            best,selected = choice,epoch
            save_file({k: v.contiguous() for k,v in net.state_dict().items()},str(path),metadata={'threshold':str(choice[-1])})
        if epoch < 4:
            hard = mine(y,probabilities(net,rows,device))
    net.load_state_dict(load_file(str(path)))
    result = dict(history=history,epoch=selected,threshold=best[-1],train_n=len(y),
                  train_positive=int(y.sum()),parameters=sum(p.numel() for p in net.parameters()))
    for target in ['bio','nlp']:
        if name == target:
            continue
        test = data[target+'_test']
        tokens,_ = encode(net,test)
        result[target] = assess(test,probabilities(net,tokens,device),best[-1])
    result['sha256'] = hashlib.sha256(path.read_bytes()).hexdigest()
    return result


def run(device, name):
    if device == 'cuda' and not torch.cuda.is_available():
        raise RuntimeError('Select a GPU runtime. CUDA unavailable, no training started.')
    torch.set_num_threads(4)
    data = aligned()
    output = Path('full-'+device)
    output.mkdir(exist_ok=True)
    result = dict(device=device, gpu=torch.cuda.get_device_name() if device=='cuda' else None,
                  torch=str(torch.__version__), label_sha256=hashlib.sha256(
                  Path(__file__).with_name('aligned_labels.json').read_bytes()).hexdigest())
    for mode in (['joint','bio','nlp'] if name=='all' else [name]):
        result[mode] = experiment(mode,data,output,device)
        (output/(mode+'.json')).write_text(json.dumps(result,indent=2)+'\n')
        print(json.dumps(result[mode]),flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--device',choices=['cuda','cpu'],default='cuda')
    parser.add_argument('--mode',choices=['joint','bio','nlp','all'],default='all')
    args = parser.parse_args()
    run(args.device,args.mode)
