"""Offline SciBERT, with a trainable final feed-forward block."""
from functools import lru_cache
from pathlib import Path
import hashlib
import os

DIGESTS = {
    'config.json': '488e7dbd68e27a38337ecb16358810da6df4226ac3b8880a0fde44bfdc37ccf0',
    'vocab.txt': 'f0a650346e51ede8996710f79ba65d83fdb8da05b159f17037b74ba4e3a36c6f',
    'pytorch_model.bin': 'e492944d88ac97dee6baa547671d3c526a3d067676883efb058311f4e5882e1a',
}


def base(folder):
    for name, digest in DIGESTS.items():
        with (Path(folder) / name).open('rb') as stream:
            if hashlib.file_digest(stream, 'sha256').hexdigest() != digest:
                raise ValueError(f'Unexpected SciBERT file {name}')
    from transformers import BertTokenizerFast, BertConfig, BertModel
    import torch
    tokenizer = BertTokenizerFast(vocab_file=str(Path(folder)/'vocab.txt'))
    # Load only the three verified files, ignoring other local checkpoints.
    state = torch.load(Path(folder)/'pytorch_model.bin', map_location='cpu', weights_only=True)
    config = BertConfig.from_json_file(str(Path(folder)/'config.json'))
    model = BertModel.from_pretrained(None, config=config, state_dict=state, add_pooling_layer=False)
    return tokenizer, model.eval().requires_grad_(False)


def encode(tokenizer, model, records):
    import torch
    tokens = tokenizer([r['text'] for r in records], [r['section'][:80] for r in records],
                       truncation=True, max_length=96)
    order = sorted(range(len(records)), key=lambda i: len(tokens['input_ids'][i]))
    features = torch.empty(len(order), 1536)
    captured = []
    hook = model.encoder.layer[-1].attention.register_forward_hook(
        lambda module, args, output: captured.append(output[0][:, 0]))
    try:
        with torch.no_grad():
            for i in range(0, len(order), 48):
                ids = order[i:i+48]
                batch = tokenizer.pad([{k: v[j] for k,v in tokens.items()} for j in ids],
                                      return_tensors='pt')
                hidden = model(**batch).last_hidden_state
                mask = batch.attention_mask.unsqueeze(-1)
                mean = (hidden * mask).sum(1) / mask.sum(1)
                features[ids] = torch.cat([captured.pop(), mean], 1)
                if i % 960 == 0 and len(order) > 960:
                    print('Encoded', i+len(ids), 'of', len(order), flush=True)
    finally:
        hook.remove()
    return features


def classifier(model):
    import torch
    from torch import nn

    class Adapter(nn.Module):
        def __init__(self):
            super().__init__()
            from copy import deepcopy
            self.block = deepcopy(model.encoder.layer[-1])
            self.down = nn.Linear(3072, 4, bias=False)
            self.up = nn.Linear(4, 768, bias=False)
            nn.init.zeros_(self.up.weight)
            self.drop = nn.Dropout(0.15)
            self.head = nn.Linear(1536, 1)
            self.block.intermediate.dense.bias.requires_grad_(True)
            self.block.output.LayerNorm.requires_grad_(True)

        def forward(self, features):
            x, mean = features.chunk(2, dim=1)
            h = self.block.intermediate(x)
            update = self.up(self.down(self.drop(h)))
            cls = self.block.output.LayerNorm(x + self.block.output.dense(h) + update)
            return self.head(self.drop(torch.cat([cls, mean], 1))).flatten()

    return Adapter()


def parameters(net):
    return {k: v for k,v in net.named_parameters() if v.requires_grad}


def directory():
    return Path(os.getenv('FWF_SCIBERT_DIR', str(Path.home()/'.cache'/'fwf-scibert')))


def download():
    import requests
    from tempfile import TemporaryDirectory
    url = ('https://huggingface.co/allenai/scibert_scivocab_uncased/resolve/'
           '24f92d32b1bfb0bcaf9ab193ff3ad01e87732fc1/')
    folder = directory()
    folder.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=folder) as tmp:
        for name, digest in DIGESTS.items():
            target = folder / name
            if target.exists():
                with target.open('rb') as f:
                    if hashlib.file_digest(f, 'sha256').hexdigest() == digest:
                        continue
            path = Path(tmp)/name
            with requests.get(url+name, timeout=120, stream=True) as response:
                response.raise_for_status()
                with path.open('wb') as f:
                    for chunk in response.iter_content(1024*1024):
                        f.write(chunk)
            with path.open('rb') as f:
                if hashlib.file_digest(f, 'sha256').hexdigest() != digest:
                    raise ValueError(f'Unexpected SciBERT file {name}')
            path.replace(target)


@lru_cache(maxsize=1)
def runtime():
    import json
    import base64
    from threading import Lock
    try:
        from safetensors.torch import load
        tokenizer, model = base(directory())
    except (ImportError, FileNotFoundError) as exc:
        raise RuntimeError('Complete the optional SciBERT setup in README.md first.') from exc
    artifact = json.loads(Path(__file__).with_name('scibert.json').read_text())
    net = classifier(model)
    state = load(base64.b64decode(artifact['weights'], validate=True))
    if set(state) != set(parameters(net)):
        raise ValueError('Unexpected SciBERT adapter parameters')
    net.load_state_dict(state, strict=False)
    return tokenizer, model, net.eval(), artifact['threshold'], Lock()


def scores(records):
    tokenizer, model, net, threshold, lock = runtime()
    import torch
    # Serialize hook registration when Streamlit sessions share the frozen model.
    with lock, torch.no_grad():
        features = encode(tokenizer, model, records).half().float()
        return net(features).sigmoid().tolist(), threshold


def extract(records):
    if not records:
        return []
    values, cutoff = scores(records)
    return [dict(quote=r['text'], direction=r['text'], section=r['section'],
                 page=r['page'], confidence='SciBERT candidate', score=value)
            for r,value in zip(records, values, strict=True) if value >= cutoff]


if __name__ == '__main__':
    download()
    print('Verified SciBERT files in', directory())
