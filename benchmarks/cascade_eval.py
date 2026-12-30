"""Development-only operating point. Evaluate previously used benchmarks separately."""
from pathlib import Path
import json
import torch
from .directions import build, fetch
from .report import metrics,delta
from .full_scibert import FullModel,encode
from futurework import context, two_stage as ts, full
from safetensors.torch import load_file


def neighbours(field,groups):
    if field=='cord_test':
        original=fetch('test')
        return [(r['text'],r['section'],original[i]['prev_sent'] or '',original[i]['next_sent'] or '')
                for rows in groups.values() for i,_,r in rows]
    result=[]
    for k,rows in groups.items():
        if field.startswith('bio'):
            for j,(idx,_,r) in enumerate(rows):
                def near(d):
                    if 0<=j+d<len(rows) and rows[j+d][0]==idx+d:
                        return rows[j+d][2]['text']
                    return ''
                result.append((r['text'],r['section'],near(-1),near(1)))
        else:
            # The FWS source is label sorted. Never use row neighbours.
            for (_,_,r),(_,support) in zip(rows,context.pairs([r for _,_,r in rows]),strict=True):
                result.append((r['text'],r['section'],'',support.partition(' . ')[2]))
    return result


def stats(y,pred):
    t=int((y & pred).sum());fp=int(pred.sum())-t;fn=int(y.sum())-t
    return metrics(t,fp,fn,len(y)-t-fp-fn)


def mapping(groups,pred):
    it=iter(pred.tolist())
    return {k:dict(pred=[i for i,_,_ in rows if next(it)]) for k,rows in groups.items()}


def run():
    torch.set_num_threads(2)
    data=build()
    path=Path('expanded.safetensors')
    full.verify(path,full.MODELS['expanded'][0])
    net=FullModel()
    net.load_state_dict(load_file(str(path)))
    net.cuda().eval()
    folder=Path("fw4")
    folder.mkdir(exist_ok=True)
    def retrieve(field):
        x,y=encode(net,data[field])
        s=torch.empty(len(y))
        with torch.inference_mode():
            for idx,b in context.batches(net.tokenizer,x,sorted(range(len(x)),key=lambda i:len(x[i]['input_ids'])),48):
                s[idx]=net(**b.to('cuda')).sigmoid().cpu()
        assert torch.isfinite(s).all()
        return y.bool(),s
    dev={f:retrieve(f) for f in ('nlp_dev','bio_dev')}
    floor=max(p for p in [0,.0001,.0003,.001,.003,.005,.01,.02,.03,.05,.08,.1,.15,.2]
              if all(stats(y,s>=p)['recall']>=96 for y,s in dev.values()))
    print('FLOOR',floor,flush=True)
    def classify(field,y,s):
        ids=(s>=floor).nonzero().flatten().tolist()
        print('CANDIDATES',field,stats(y,s>=floor),flush=True)
        rows=neighbours(field,data[field])
        q=[]
        for i in range(0,len(ids),256):
            q.extend(ts.verify([rows[j] for j in ids[i:i+256]],'qwen'))
            if i%1024==0: print('VERIFIED',field,len(q),len(ids),flush=True)
        cache=folder/(field+'.json')
        cache.write_text(json.dumps(dict(scibert=s.tolist(),index=ids,margin=q)))
        return y,s,ids,q
    def fused(pack,w):
        y,s,ids,q=pack
        values=torch.full_like(s,-torch.inf)
        values[ids]=torch.tensor([ts.fuse(float(s[i]),v,w) for i,v in zip(ids,q,strict=True)])
        return values
    packs={f:classify(f,*pair) for f,pair in dev.items()}
    def select(weights):
        trials=[]
        for w in weights:
            vec=[(pack[0],fused(pack,w)) for pack in packs.values()]
            for step in range(-48,49):
                c=step/4
                ms=[stats(y,v>=c) for y,v in vec]
                minimum=min(m['recall'] for m in ms)
                target=minimum>=85 and min(m['precision'] or 0 for m in ms)>=90
                trials.append(((target,minimum>=85,sum(m['f1'] or 0 for m in ms)/2,-w),w,c,ms))
        _,w,c,ms=max(trials,key=lambda x:x[0])
        return dict(weight=w,cut=c,dev=ms)
    control=select([0.])
    chosen=select([.125,.25,.5,1.,2.,4.])
    report=dict(floor=floor,chosen=chosen,control=control,revision=ts.REVISION,tests={})
    def save():(folder/'metrics.json').write_text(json.dumps(report,indent=2))
    save()
    print('LOCK',json.dumps(report),flush=True)
    for f in ('cord_test','bio_test','nlp_test'):
        pack=classify(f,*retrieve(f))
        y,s,ids,q=pack
        masks=dict(base=s>=.28,retrieval=s>=floor,control=fused(pack,0.)>=control['cut'],
                   cascade=fused(pack,chosen['weight'])>=chosen['cut'])
        rec={name:stats(y,m) for name,m in masks.items()}
        for name in ('base','control'):
            rec['vs_'+name]=delta(data[f],mapping(data[f],masks[name]),mapping(data[f],masks['cascade']))
        report['tests'][f]=rec;save()
        for name,m in rec.items(): print('RESULT',f,name,json.dumps(m),flush=True)
    print('FINISHED CASCADE')


if __name__=='__main__':run()
