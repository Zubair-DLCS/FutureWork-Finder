"""Full encoder training and fixed-cutoff cross-domain tests."""
import hashlib
import json
from pathlib import Path
import shutil
import random
import torch
from safetensors.torch import save_file

from .train_scibert import split, select
from .encode_scibert import datasets
from .ignorance import biomedical
from .report import norm, evaluate
from .fws import score, rules
from futurework import context


def prepare(groups, tokenizer):
    examples, labels = [], []
    for rows in groups.values():
        examples.extend(context.pairs([r for _,_,r in rows]))
        labels.extend(y for _,y,_ in rows)
    return context.tokenize(tokenizer, examples), torch.tensor(labels).float()


def ordered(rows, indices):
    random.shuffle(indices)
    # Group similar lengths within randomized pools, then shuffle batches.
    chunks = []
    for i in range(0, len(indices), 2048):
        pool = sorted(indices[i:i+2048], key=lambda k: len(rows[k]['input_ids']))
        chunks.extend(pool[j:j+64] for j in range(0,len(pool),64))
    random.shuffle(chunks)
    return [k for chunk in chunks for k in chunk]


def mine(labels, scores):
    # Hard negatives are the highest scoring human negatives in the training fold.
    negatives = (labels == 0).nonzero().flatten()
    count = min(len(negatives), int(labels.sum())//3)
    return negatives[scores[negatives].topk(count).indices].tolist()


def fit(train, dev, tokenizer, net):
    from torch.nn.functional import binary_cross_entropy_with_logits
    rows, labels = prepare(train, tokenizer)
    val, gold = prepare(dev, tokenizer)
    optim = torch.optim.AdamW([dict(params=net.encoder.parameters(), lr=5e-5),
                               dict(params=net.head.parameters(), lr=3e-4)])
    assert all(p.requires_grad for p in net.parameters())
    out = context.DIRECTORY
    out.mkdir(exist_ok=True)
    best, hard, history = None, [], []
    for epoch in range(1,5):
        net.train()
        order = ordered(rows, list(range(len(rows)))+hard)
        for step,(ids,batch) in enumerate(context.batches(tokenizer, rows, order)):
            optim.zero_grad(set_to_none=True)
            loss = binary_cross_entropy_with_logits(net(**batch), labels[ids])
            loss.backward()
            if step == 0:
                assert all(p.grad is not None for p in net.parameters())
            torch.nn.utils.clip_grad_norm_(net.parameters(),1.)
            optim.step()
        choice = select(context.predict(tokenizer, net, val),gold)
        history.append(dict(epoch=epoch, repeat_negatives=len(hard), dev_f1=choice[1],
                            precision=choice[2], recall=choice[3], threshold=choice[4]))
        print(history[-1],flush=True)
        if best is None or choice[:2] > best[:2]:
            best, selected = choice, epoch
            net.encoder.save_pretrained(out, safe_serialization=True)
            save_file(net.head.state_dict(), str(out/'head.safetensors'))
            shutil.copyfile('tiny/vocab.txt',out/'vocab.txt')
            (out/'threshold.txt').write_text(str(choice[-1]))
        if epoch < 4:
            hard = mine(labels, context.predict(tokenizer, net, rows))
    return dict(train_rows=len(rows), train_positive=int(labels.sum()), train_groups=len(train),
                parameters=sum(p.numel() for p in net.parameters()), history=history, epoch=selected)


def test(groups, tokenizer, net, cutoff):
    rows, _ = prepare(groups, tokenizer)
    decisions = iter((context.predict(tokenizer, net, rows) >= cutoff).tolist())
    selected = {k:dict(pred=[i for i,_,_ in group if next(decisions)], unverified=0)
                for k,group in groups.items()}
    baseline = {k:score(group, rules) for k,group in groups.items()}
    return dict(context=evaluate(groups, selected), rules=evaluate(groups, baseline))


def main():
    random.seed(2026)
    torch.manual_seed(2026)
    torch.set_num_threads(4)
    torch.use_deterministic_algorithms(True)
    data, citations = datasets()
    train, dev, acl = [{k:data[k] for k in keys} for keys in split(data)]
    bio = biomedical()
    # Protect both evaluation domains, including against citation-text collisions.
    protected = {norm(r['text']) for rows in bio.values() for _,_,r in rows if norm(r['text'])}
    for source in (train, citations, dev):
        for k, rows in list(source.items()):
            if any(norm(r['text']) in protected for _,_,r in rows):
                del source[k]
    assert not train.keys() & citations.keys()
    tokenizer, net = context.model('tiny')
    result = fit({**train, **citations}, dev, tokenizer, net)
    result['citation_groups'] = len(citations)
    result['citation_rows'] = sum(map(len,citations.values()))
    result['citation_positive'] = sum(y for rows in citations.values() for _,y,_ in rows)
    tokenizer, net, cutoff = context.runtime()
    for name, groups in [('dev',dev), ('acl',acl), ('biomedical',bio)]:
        result[name] = test(groups,tokenizer,net,cutoff)
    result['sha256'] = {p.name:hashlib.sha256(p.read_bytes()).hexdigest()
                        for p in context.DIRECTORY.iterdir() if p.is_file()}
    Path('context_results.json').write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps(result))


if __name__ == '__main__':
    main()
