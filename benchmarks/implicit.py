"""Controlled continuation on labelled public training sentences, with longer targets."""
from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path
import random
import re
import sys

from futurework import context, full
from .source_data import canonical
from .validation_scores import development

FUTURE = re.compile(r'\bfuture\b', re.I)
INTENT = re.compile(r'\b(could|should|would|might|will|needed|required|potential|propose|recommend|further)\b', re.I)
LIMIT = 192
QUOTA = {'implicit': 256, 'explicit': 64, 'future_negative': 96,
         'modal_negative': 256, 'other_negative': 352}


def category(text, label):
    cue = FUTURE.search(text)
    if label:
        return 'explicit' if cue else 'implicit'
    if cue:
        return 'future_negative'
    return 'modal_negative' if INTENT.search(text) else 'other_negative'


def sample(data, name, forbidden):
    buckets = defaultdict(list)
    seen = set(forbidden)
    for domain in (['bio', 'nlp', 'cord'] if name == 'expanded' else ['bio', 'nlp']):
        for rows in data[domain+'_train'].values():
            rows = [row for row in rows if canonical(row[2]["text"]) not in forbidden]
            pairs = context.pairs([r for _, _, r in rows])
            for pair, (_, y, _) in zip(pairs, rows, strict=True):
                key = canonical(pair[0])
                if not key or key in seen:
                    continue
                seen.add(key)
                buckets[category(pair[0], y)].append((pair, y))
    rng = random.Random(2027)
    result = []
    for key, size in QUOTA.items():
        pool = buckets[key]
        rng.shuffle(pool)
        result.extend(pool[:size])
    rng.shuffle(result)
    return result


def encode(tok, pairs):
    text, context_text = zip(*pairs)
    a = tok(list(text), add_special_tokens=False)['input_ids']
    b = tok(list(context_text), add_special_tokens=False, truncation=True, max_length=32)['input_ids']
    print('LENGTHS', len(a), sum(len(v)>72 for v in a), sum(len(v)>LIMIT for v in a), flush=True)
    rows = []
    for target, support in zip(a, b, strict=True):
        if len(target) > LIMIT:
            target = target[:LIMIT//2] + target[-LIMIT//2:]
        rows.append(dict(input_ids=tok.build_inputs_with_special_tokens(target, support),
                         token_type_ids=tok.create_token_type_ids_from_sequences(target, support)))
    return rows


def run(name):
    import torch
    from safetensors.torch import load_file, save_file
    from .directions import build
    from .full_scibert import FullModel, probabilities
    if name not in full.MODELS:
        raise ValueError(name)
    torch.set_num_threads(4)
    torch.manual_seed(2027)
    path = Path('model')/(name+'.safetensors')
    digest, cutoff = full.MODELS[name]
    full.verify(path, digest)
    groups = development()
    pairs, keys = [], []
    for group in groups:
        pairs.extend(context.pairs([r for _, _, r in group]))
        keys.extend(uid for _, uid, _ in group)
    assert len(set(keys)) == 327
    samples = sample(build(), name, {canonical(t) for t, _ in pairs})
    counts = Counter(category(t, y) for (t, _), y in samples)
    print('TRAINING', name, counts, flush=True)
    assert counts['implicit'] and counts['future_negative']
    net = FullModel()
    net.load_state_dict(load_file(str(path)))
    tok = net.tokenizer
    dev = encode(tok, pairs)
    order = sorted(range(len(keys)), key=keys.__getitem__)
    print('ORDER', hashlib.sha256(''.join(sorted(keys)).encode()).hexdigest(), cutoff, flush=True)

    def score(mode):
        result = probabilities(net, dev, 'cpu')[order]
        assert torch.isfinite(result).all()
        for i in range(0,len(keys),40):
            print('SCORES',mode,i,json.dumps(result[i:i+40].tolist()),flush=True)

    score('long')
    rows = encode(tok, [p for p, _ in samples])
    labels = torch.tensor([y for _, y in samples], dtype=torch.float)
    ids = sorted(range(len(rows)), key=lambda i:len(rows[i]['input_ids']))
    blocks = [ids[i:i+16] for i in range(0,len(ids),16)]
    random.Random(2027).shuffle(blocks)
    opt = torch.optim.AdamW([dict(params=net.encoder.parameters(),lr=3e-6),
                             dict(params=net.head.parameters(),lr=2e-5)], fused=True)
    net.train()
    for step, block in enumerate(blocks):
        batch = tok.pad([rows[i] for i in block], return_tensors='pt')
        opt.zero_grad(set_to_none=True)
        loss = torch.nn.functional.binary_cross_entropy_with_logits(net(**batch), labels[block])
        loss.backward()
        if not step:
            assert all(p.grad is not None for p in net.parameters())
        torch.nn.utils.clip_grad_norm_(net.parameters(),1.,error_if_nonfinite=True)
        opt.step()
        if step % 10 == 0:
            print('STEP',step,len(blocks),loss.item(),flush=True)
    out = 'implicit-'+name+'.safetensors'
    state = {key: value.contiguous() for key, value in net.state_dict().items()}
    save_file(state,out,metadata={'target_tokens':str(LIMIT),'base':digest,'cutoff':str(cutoff)})
    with open(out,'rb') as stream:
        print('CHECKPOINT',hashlib.file_digest(stream,'sha256').hexdigest(),flush=True)
    restored = load_file(out)
    assert all(torch.equal(value, restored[key]) for key, value in state.items())
    net.load_state_dict(restored, strict=True)
    score('trained')


if __name__ == '__main__':
    run(sys.argv[1])
