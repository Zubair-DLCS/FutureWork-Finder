"""Fit supervised SciBERT adapters separately, with a matched weighting control."""
import base64
import hashlib
import json
from pathlib import Path
import sys
from .source_data import canonical, index, sources
from .assist import prepare, decisions
from .report import evaluate
from futurework import scibert


def clean(groups, suggestions, reviewed):
    """Retain one copy per canonical text, quarantine contradictory labels."""
    seen = {}
    for paper, rows in groups.items():
        for row,y,r in rows:
            a = suggestions[paper,row]
            if y!=a['source']:
                raise ValueError('Source drift')
            label = reviewed[a['uid']] if a['review'] else str(y)
            seen.setdefault(canonical(r['text']),[]).append((paper,row,label,a))
    kept, stats = [], dict(ambiguous=0,conflicting=0,duplicates=0,hard_positive=0,
                           hard_negative=0,ai=0)
    for entries in seen.values():
        labels = {v[2] for v in entries}
        if 'U' in labels or len(labels)>1:
            stats['ambiguous' if 'U' in labels else 'conflicting']+=len(entries)
            continue
        stats['duplicates']+=len(entries)-1
        paper,row,label,a = max(entries,key=lambda e:bool(e[3]['review']))
        hard = not a['review'] and int(label)!=a['proposal']
        if hard:
            stats['hard_positive' if label=='1' else 'hard_negative']+=1
        stats['ai']+=int(bool(a['review']))
        kept.append((paper,row,int(label),hard))
    stats.update(n=len(kept),positive=sum(e[2] for e in kept))
    return kept,stats


def order(data):
    rows=list(index(data))
    signature=hashlib.sha256(json.dumps(rows,sort_keys=True).encode()).hexdigest()
    return signature, {(r['split'],r['paper'],r['row']):i for i,r in enumerate(rows)}


def encode(data,part,total):
    from safetensors.torch import save_file
    sig,keys=order(data)
    records=[r for groups in data.values() for rows in groups.values() for _,_,r in rows]
    assert len(keys)==len(records)
    tok,net=scibert.base(scibert.directory())
    x=scibert.encode(tok,net,records[part::total]).half()
    save_file({'x':x},f'features-{part}.safetensors',metadata={'signature':sig,'part':str(part),'total':str(total)})


def features(data,total):
    import torch
    from safetensors import safe_open
    sig,keys=order(data)
    x=torch.empty(len(keys),1536)
    for i in range(total):
        with safe_open(f'features-{i}.safetensors',framework='pt') as f:
            assert f.metadata()=={'signature':sig,'part':str(i),'total':str(total)}
            block=f.get_tensor('x')
            assert block.shape==x[i::total].shape
            x[i::total]=block
    assert torch.isfinite(x).all()
    return keys,x


def fit(base,x,y,hard,dev,gold,weighted):
    import torch
    from safetensors.torch import save
    from .train_scibert import select,predict
    torch.manual_seed(2026)
    net=scibert.classifier(base)
    opt=torch.optim.AdamW(list(scibert.parameters(net).values()),lr=.001)
    weights=1.+hard.float() if weighted else torch.ones_like(y)
    best=None
    for epoch in range(1,9):
        net.train()
        for ids in torch.randperm(len(y)).split(128):
            opt.zero_grad(set_to_none=True)
            loss=torch.nn.functional.binary_cross_entropy_with_logits(net(x[ids]),y[ids],weight=weights[ids])
            loss.backward()
            torch.nn.utils.clip_grad_norm_(list(scibert.parameters(net).values()),1.,error_if_nonfinite=True)
            opt.step()
        # Evaluate the exact compact weights that will be distributed.
        net.eval()
        state={k:v.detach().half().contiguous() for k,v in scibert.parameters(net).items()}
        candidate=scibert.classifier(base)
        candidate.load_state_dict(state,strict=False)
        values=predict(candidate,dev)
        choice=select(values,gold)
        if best is None or choice[:2]>best[:2]:
            best=choice
            saved=dict(epoch=epoch,threshold=choice[-1],weighted=weighted,
                       weights=base64.b64encode(save(state)).decode())
            model=candidate
    return best,saved,model


def train(data,total):
    import torch
    from .train_scibert import predict
    keys,x=features(data,total)
    _,base=scibert.base(scibert.directory())
    annotations=prepare(data,Path('domain-private'))
    labels=decisions(Path('benchmarks/ai_round1.json'),annotations,data)
    report={}
    for d in ['bio','nlp']:
        lookup={(a['paper'],a['row']):a for a in annotations if a['domain']==d}
        kept,stats=clean(data[d+'_train'],lookup,labels)
        ids=[keys[d+'_train',p,i] for p,i,_,_ in kept]
        y=torch.tensor([v[2] for v in kept],dtype=torch.float)
        hard=torch.tensor([v[3] for v in kept])
        dev=[(keys[d+'_dev',p,i],g) for p,rs in data[d+'_dev'].items() for i,g,_ in rs]
        dx=x[[i for i,_ in dev]]
        dy=torch.tensor([g for _,g in dev])
        variants=[fit(base,x[ids],y,hard,dx,dy,w) for w in (False,True)]
        winner=max(range(2),key=lambda j:variants[j][0][:2])
        result=report[d]=dict(training=stats,winner=winner,variants=[])
        for j,(choice,artifact,net) in enumerate(variants):
            item={k:v for k,v in artifact.items() if k!='weights'}
            item['dev']=list(choice)
            result['variants'].append(item)
            for target in ['nlp','bio']:
                name=target+'_test'
                groups=data[name]
                idx=[keys[name,p,i] for p,rs in groups.items() for i,_,_ in rs]
                positive=iter((predict(net,x[idx])>=artifact['threshold']).tolist())
                predictions={p:dict(pred=[i for i,_,_ in rs if next(positive)],unverified=0) for p,rs in groups.items()}
                item[target]=evaluate(groups,predictions)
            if j==winner:
                artifact.update(domain=d,training=stats)
                release('domain_'+d,artifact)
        print('RESULT',d,stats,winner,flush=True)
    release('domain_results',report)


def release(name,obj):
    # Compact, text-free release files. Chunk for CI log line limits.
    raw=(json.dumps(obj,sort_keys=True)+'\n').encode()
    Path(name+'.json').write_bytes(raw)
    print('DIGEST',name,hashlib.sha256(raw).hexdigest())
    payload=base64.b64encode(raw).decode()
    for i in range(0,len(payload),3000):
        print('EXPORT',name,i,payload[i:i+3000],flush=True)


if __name__=='__main__':
    import torch
    torch.set_num_threads(3)
    data,_=sources()
    if sys.argv[1]=='fit':
        train(data,int(sys.argv[2]))
    else:
        encode(data,int(sys.argv[1]),int(sys.argv[2]))
