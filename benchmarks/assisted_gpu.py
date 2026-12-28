"""Full T4 fine-tuning. Model selection sees only source development splits."""
from pathlib import Path
import argparse
import hashlib
import json
import random
import re
import torch
from safetensors.torch import load_file,save_file
from futurework import context
from .assist import prepare,training,decisions
from .source_data import sources
from .full_scibert import FullModel,encode,assess
from .train_scibert import select


@torch.no_grad()
def predict(net,tokens):
    net.eval()
    result = torch.empty(len(tokens),device='cuda')
    order = sorted(range(len(tokens)),key=lambda i:len(tokens[i]['input_ids']))
    with torch.autocast('cuda'):
        for ids,batch in context.batches(net.tokenizer,tokens,order,64):
            result[ids] = net(**batch.to('cuda')).float().sigmoid()
    return result.cpu()


def diagnostics(groups,values,threshold):
    buckets,errors = {},[]
    examples = [(k,i,y,r['text']) for k,rows in groups.items() for i,y,r in rows]
    for (k,i,y,text),p in zip(examples,values.tolist(),strict=True):
        cue = bool(re.search(r'\b(future|further|next|plan|intend|will|should|needed|warranted)\b',text,re.I))
        key = ('tp' if y else 'fp') if p>=threshold else ('fn' if y else 'tn')
        for group in ['cue' if cue else 'no_cue','short' if len(text.split())<15 else 'long']:
            counts = buckets.setdefault(group,dict(tp=0,fp=0,fn=0,tn=0))
            counts[key]+=1
        if key in ('fp','fn'):
            errors.append([k,i,key,round(p,6)])
    return buckets,errors


def fit(mode,data,annotations,labels,out):
    random.seed(2026)
    torch.manual_seed(2026)
    domains = ['nlp','bio'] if mode=='joint' else [mode]
    train,weights = training(data,annotations,labels,domains)
    dev = {k:v for d in domains for k,v in data[d+'_dev'].items()}
    return fit_groups(mode, data, train, weights, dev, ('nlp','bio'), out)


def fit_groups(mode, data, train, weights, dev, targets, out):
    net = FullModel().cuda()
    tokens,y = encode(net,train)
    valid,gold = encode(net,dev)
    weights = torch.tensor(weights,device='cuda')
    y = y.cuda()
    opt = torch.optim.AdamW([dict(params=net.encoder.parameters(),lr=2e-5),
                             dict(params=net.head.parameters(),lr=2e-4)],fused=True)
    scaler = torch.amp.GradScaler('cuda',init_scale=1024)
    path = out/(mode+'.safetensors')
    result = dict(parameters=sum(p.numel() for p in net.parameters() if p.requires_grad),
                  train=len(tokens),positive=int(y.sum()),history=[])
    assert result['parameters']==109329409
    best = None
    order = sorted(range(len(tokens)),key=lambda i:len(tokens[i]['input_ids']))
    for epoch in range(1,3):
        batches = [order[i:i+32] for i in range(0,len(order),32)]
        random.shuffle(batches)
        net.train()
        for step,ids in enumerate(batches):
            batch = net.tokenizer.pad([tokens[i] for i in ids],return_tensors='pt').to('cuda')
            opt.zero_grad(set_to_none=True)
            with torch.autocast('cuda'):
                loss = torch.nn.functional.binary_cross_entropy_with_logits(net(**batch),y[ids],weight=weights[ids])
            scaler.scale(loss).backward()
            if step==0:
                assert all(p.grad is not None for p in net.parameters())
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(net.parameters(),1.)
            scaler.step(opt)
            scaler.update()
            if step%200==0:
                print(mode,epoch,step,len(batches),round(loss.item(),5),flush=True)
        choice = select(predict(net,valid),gold)
        result['history'].append([float(v) for v in choice])
        print(mode,epoch,choice,flush=True)
        if best is None or choice[:2]>best[:2]:
            best = choice
            result.update(epoch=epoch,cutoff=best[-1])
            save_file({k:v.contiguous() for k,v in net.state_dict().items()},str(path),metadata={'threshold':str(best[-1])})
    net.load_state_dict(load_file(path))
    result['sha256'] = hashlib.sha256(path.read_bytes()).hexdigest()
    for target in targets:
        groups = data[target+'_test']
        x,_ = encode(net,groups)
        values = predict(net,x)
        if not torch.isfinite(values).all():
            raise ValueError('Nonfinite scores')
        metrics = assess(groups,values,best[-1])
        buckets,errors = diagnostics(groups,values,best[-1])
        result[target] = dict(metrics=metrics,buckets=buckets)
        (out/(mode+'-'+target+'-errors.json')).write_text(json.dumps(errors))
        print(mode,target,{k:metrics[k] for k in ['tp','fp','fn','tn','precision','recall','f1']},flush=True)
    return result


def main(out,review):
    if not torch.cuda.is_available():
        raise RuntimeError('CUDA required')
    torch.set_num_threads(2)
    out.mkdir(exist_ok=False)
    data,_ = sources()
    rows = prepare(data,out)
    labels = decisions(review,rows,data) if review else {}
    report = dict(gpu=torch.cuda.get_device_name(),torch=str(torch.__version__),annotations=len(rows),
                  flagged=sum(bool(a['review']) for a in rows),reviewed=len(labels),
                  conflicts={d:sum(a['proposal']!=a['source'] for a in rows if a['domain']==d) for d in ['nlp','bio']})
    print(report,flush=True)
    for mode in ('joint','bio','nlp'):
        report[mode] = fit(mode,data,rows,labels,out)
        (out/'results.json').write_text(json.dumps(report,indent=2))
        torch.cuda.empty_cache()


if __name__=='__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--output',type=Path,default=Path('assisted'))
    parser.add_argument('--review',type=Path)
    args = parser.parse_args()
    main(args.output,args.review)
