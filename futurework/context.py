"""Contextual BERT inference. No network access during paper analysis."""
import hashlib
import re
from functools import lru_cache
from pathlib import Path

DIRECTORY = Path(__file__).resolve().parents[1]/'context-model'
STOP = set('this that our their which these than from with have been were they into also will work paper'.split())


def pairs(records):
    # FWS is sorted by label. Never infer adjacency, even when order is available.
    words = [set(re.findall('[a-z]{4,}', r['text'].lower())) - STOP for r in records]
    hashes = [hashlib.sha256(r['text'].lower().encode()).digest() for r in records]
    by_section = {}
    for i,r in enumerate(records):
        by_section.setdefault(r['section'], []).append(i)
    result = []
    for i,r in enumerate(records):
        def similarity(j):
            overlap = len(words[i] & words[j])
            return (overlap / max(1, len(words[i]) + len(words[j])), hashes[j])
        candidates = (j for j in by_section[r['section']] if hashes[j] != hashes[i])
        j = max(candidates, key=similarity, default=None)
        supporting = records[j]['text'] if j is not None and similarity(j)[0] else ''
        result.append((r['text'], r['section'][:80] + ' . ' + supporting[:240]))
    return result


def tokenize(tokenizer, examples):
    targets, contexts = zip(*examples)
    a = tokenizer(list(targets), add_special_tokens=False, truncation=True, max_length=72)['input_ids']
    b = tokenizer(list(contexts), add_special_tokens=False, truncation=True, max_length=32)['input_ids']
    return [dict(input_ids=tokenizer.build_inputs_with_special_tokens(x,y),
                 token_type_ids=tokenizer.create_token_type_ids_from_sequences(x,y))
            for x,y in zip(a,b)]


def model(folder):
    from transformers import BertModel, BertTokenizerFast
    from torch import nn

    class ContextBert(nn.Module):
        def __init__(self):
            super().__init__()
            self.encoder = BertModel.from_pretrained(folder, local_files_only=True,
                                                     use_safetensors=True, add_pooling_layer=False)
            self.head = nn.Sequential(nn.Dropout(.15), nn.Linear(256,1))

        def forward(self, **batch):
            import torch
            hidden = self.encoder(**batch).last_hidden_state
            mask = (batch['attention_mask'] * (1-batch['token_type_ids'])).unsqueeze(-1)
            mean = (hidden*mask).sum(1) / mask.sum(1)
            return self.head(torch.cat((hidden[:,0],mean),1)).flatten()

    return BertTokenizerFast(vocab_file=str(Path(folder)/'vocab.txt')), ContextBert()


def batches(tokenizer, rows, ids, size=64):
    for start in range(0,len(ids),size):
        indexes = ids[start:start+size]
        yield indexes, tokenizer.pad([rows[i] for i in indexes], return_tensors='pt')


def predict(tokenizer, net, rows):
    import torch
    order = sorted(range(len(rows)), key=lambda i: len(rows[i]['input_ids']))
    scores = torch.empty(len(rows))
    net.eval()
    with torch.no_grad():
        for ids, tokens in batches(tokenizer, rows, order):
            scores[ids] = net(**tokens).sigmoid()
    return scores


@lru_cache(maxsize=1)
def runtime():
    if not (DIRECTORY/'threshold.txt').is_file():
        raise ValueError('Install the optional context-model artifact as described in README.md.')
    from safetensors.torch import load_file
    tokenizer, net = model(DIRECTORY)
    net.head.load_state_dict(load_file(DIRECTORY/'head.safetensors'))
    threshold = float((DIRECTORY/'threshold.txt').read_text())
    if not 0 < threshold < 1:
        raise ValueError('Invalid decision threshold')
    return tokenizer, net.eval(), threshold


def extract(records):
    if not records:
        return []
    tokenizer, net, cutoff = runtime()
    scores = predict(tokenizer, net, tokenize(tokenizer, pairs(records)))
    return [dict(quote=r['text'], direction=r['text'], page=r['page'], section=r['section'],
                 score=float(s), confidence='Context BERT candidate')
            for r,s in zip(records, scores, strict=True) if s >= cutoff]


def install(archive):
    """Install only the known, checksum-verified files in the model artifact."""
    import json
    import zipfile
    from tempfile import TemporaryDirectory

    report = Path(__file__).resolve().parents[1]/'benchmarks'/'context_results.json'
    expected = json.loads(report.read_text())['sha256']
    names = {'config.json', 'model.safetensors', 'vocab.txt', 'threshold.txt', 'head.safetensors'}
    if set(expected) != names:
        raise ValueError('Invalid context model manifest')
    with TemporaryDirectory(dir=DIRECTORY.parent) as tmp, zipfile.ZipFile(archive) as z:
        for name in names:
            if z.getinfo(name).file_size > 20_000_000:
                raise ValueError('Unexpected artifact size')
            data = z.read(name)
            if hashlib.sha256(data).hexdigest() != expected[name]:
                raise ValueError(f'Unexpected checkpoint file {name}')
            (Path(tmp)/name).write_bytes(data)
        DIRECTORY.mkdir(exist_ok=True)
        for name in names:
            (Path(tmp)/name).replace(DIRECTORY/name)
    runtime.cache_clear()


if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser(description='Install the verified context-model.zip artifact')
    parser.add_argument('archive', type=Path)
    install(parser.parse_args().archive)
    print('Installed context model in', DIRECTORY)
