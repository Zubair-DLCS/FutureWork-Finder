"""Verified CPU checkpoints from the December 2026 replication."""
from functools import lru_cache
import hashlib
from pathlib import Path
import shutil
import tempfile
import threading
import zipfile
from . import context, scibert

MODELS = {
    'expanded': ('8f8801535ef4679849f99fe5029b04c6c1b4e3075c9c13daa93a271f188ea786', .28),
    'control': ('239e7b076efb633e18161a21d6566f435f4be07556bb9fbfb1784eaf7a6534d5', .54),
}
LOCK = threading.RLock()


def verify(path, expected):
    with path.open('rb') as stream:
        if hashlib.file_digest(stream, 'sha256').hexdigest() != expected:
            raise ValueError('Unrecognized model file '+path.name)


def install(archive):
    folder = scibert.directory()
    folder.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(archive) as z, tempfile.TemporaryDirectory(dir=folder) as work:
        files = [name for name in MODELS if name+'.safetensors' in z.namelist()]
        if len(files)!=1:
            raise ValueError('Choose one original control or expanded model ZIP')
        name = files[0]
        path = Path(work)/(name+'.safetensors')
        if z.getinfo(path.name).file_size > 450_000_000:
            raise ValueError('Unexpected model size')
        with z.open(path.name) as src, path.open('wb') as dest:
            shutil.copyfileobj(src, dest)
        verify(path, MODELS[name][0])
        path.replace(folder/path.name)
    return name


@lru_cache(maxsize=1)
def runtime(name):
    folder = scibert.directory()
    path = folder/(name+'.safetensors')
    if not path.exists():
        raise ValueError('Install the '+name+' ZIP using the model setup instructions in README.md.')
    verify(path, MODELS[name][0])
    for file in ('vocab.txt','config.json'):
        verify(folder/file, scibert.DIGESTS[file])
    import torch
    from transformers import BertModel, BertConfig, BertTokenizerFast
    from safetensors.torch import load_file
    tokenizer = BertTokenizerFast(vocab_file=str(folder/'vocab.txt'))
    net = torch.nn.Module()
    net.encoder = BertModel(BertConfig.from_json_file(str(folder/'config.json')),add_pooling_layer=False)
    net.head = torch.nn.Sequential(torch.nn.Dropout(.1),torch.nn.Linear(1536,1))
    net.load_state_dict(load_file(str(path)),strict=True)
    return tokenizer,net.eval()


def scores(records,name):
    with LOCK:
        tokenizer,net = runtime(name)
        import torch
        with torch.inference_mode():
            tokens = context.tokenize(tokenizer,context.pairs(records))
            order = sorted(range(len(tokens)),key=lambda i:len(tokens[i]['input_ids']))
            values = torch.empty(len(tokens))
            for ids,batch in context.batches(tokenizer,tokens,order,8):
                hidden = net.encoder(**batch).last_hidden_state
                mask = (batch.attention_mask*(1-batch.token_type_ids)).unsqueeze(-1)
                mean = (hidden*mask).sum(1)/mask.sum(1)
                values[ids] = net.head(torch.cat([hidden[:,0],mean],1)).flatten().sigmoid()
            return values.tolist(),MODELS[name][1]


if __name__=='__main__':
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument('archive', type=Path)
    print('Installed',install(parser.parse_args().archive))
