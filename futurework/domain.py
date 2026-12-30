"""Local domain adapters. Score all sentences so retrieval cannot discard positives."""
import base64
import json
import math
from functools import lru_cache
from pathlib import Path
from . import scibert


@lru_cache(maxsize=2)
def adapter(domain):
    if domain not in ('bio','nlp'):
        raise ValueError('Unsupported domain')
    tokenizer, model, _, _, lock = scibert.runtime()
    from safetensors.torch import load
    obj=json.loads(Path(__file__).with_name('domain_'+domain+'.json').read_text())
    if obj['domain']!=domain or not 0<obj['threshold']<1:
        raise ValueError('Domain metadata mismatch')
    with lock:
        net=scibert.classifier(model)
        state=load(base64.b64decode(obj['weights'],validate=True))
        if set(state)!=set(scibert.parameters(net)):
            raise ValueError('Invalid adapter weights')
        net.load_state_dict(state,strict=False)
    return tokenizer,model,net.eval(),obj['threshold'],lock


def scores(records, domain):
    tokenizer,model,net,cutoff,lock=adapter(domain)
    import torch
    with lock,torch.inference_mode():
        features=scibert.encode(tokenizer,model,records).half().float()
        values=torch.cat([net(batch).sigmoid() for batch in features.split(512)]).tolist()
    return values,cutoff


def extract(records,domain,review_queue=None):
    if not records:
        return []
    from . import full
    score_fn = full.scores if domain in full.MODELS else scores
    values,cutoff=score_fn(records,domain)
    if len(values)!=len(records) or any(not math.isfinite(v) or not 0<=v<=1 for v in values):
        raise ValueError('Invalid domain scores')
    items=[]
    for i in sorted(range(len(values)),key=lambda j:(-values[j],j)):
        r=records[i]
        info=dict(score=values[i],cutoff=cutoff,source_index=i,domain=domain)
        if values[i]>=cutoff:
            items.append(dict(direction=r['text'],quote=r['text'],page=r['page'],
                              section=r['section'],confidence='SciBERT '+domain.upper(),**info))
        elif review_queue is not None:
            review_queue.append(dict(**r,**info))
    return items
