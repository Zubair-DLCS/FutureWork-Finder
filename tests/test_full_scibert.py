import json
from pathlib import Path

import pytest


def test_manifest_disjoint():
    labels = json.loads(Path('benchmarks/aligned_labels.json').read_text())
    papers = {}
    for domain in ['bio','nlp']:
        for part in ['train','dev','test']:
            name = f'{domain}_{part}'
            subset = labels[name]
            assert {x['y'] for x in subset.values()} == {0,1}
            for x in subset.values():
                assert papers.setdefault(x['paper'], name) == name


def test_notebook_has_no_cpu_fallback():
    notebook = json.loads(Path('benchmarks/SciBERT_GPU.ipynb').read_text())
    code = '\n'.join(''.join(c['source']) for c in notebook['cells'] if c['cell_type']=='code')
    compile(code, 'SciBERT_GPU.ipynb', 'exec')
    assert 'torch.cuda.is_available()' in code and "'--device', 'cuda'" in code
    assert "'--device', 'cpu'" not in code


def test_gpu_required(monkeypatch):
    torch = pytest.importorskip('torch')
    pytest.importorskip('safetensors')
    from benchmarks.full_scibert import run
    monkeypatch.setattr(torch.cuda,'is_available',lambda:False)
    with pytest.raises(RuntimeError, match='CUDA unavailable'):
        run('cuda','all')


def test_transient_corpus_error_preserves_hash_checks(monkeypatch,tmp_path):
    from benchmarks import ignorance
    import hashlib
    import requests
    monkeypatch.setattr(ignorance,'CACHE',tmp_path)
    replies = iter([503,200])
    def get(*args,**kwargs):
        response = requests.Response()
        response.status_code = next(replies)
        response._content = b'data'
        return response
    monkeypatch.setattr(requests,'get',get)
    pauses = []
    monkeypatch.setattr(ignorance.time,'sleep',pauses.append)
    item = dict(path='corpus/test',sha=hashlib.sha1(b'blob 4\0data').hexdigest())
    ignorance.fetch(item)
    assert pauses == [1]
    assert (tmp_path/'test').read_bytes() == b'data'
    (tmp_path/'test').write_bytes(b'wrong')
    with pytest.raises(ValueError):
        ignorance.fetch(item)
