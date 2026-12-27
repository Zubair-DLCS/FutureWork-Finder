"""Requires the trained context-model artifact."""
from pathlib import Path
import json
import os
import subprocess
import sys

import pymupdf
import torch
from streamlit.testing.v1 import AppTest
from futurework import context

ROOT = Path(__file__).resolve().parents[1]
FUTURE = 'In future work, we will investigate larger multilingual datasets.'
PAST = 'We evaluated the model on two datasets and reported the results in Table 1.'


def test_verified_model_and_pdf(tmp_path):
    torch.set_num_threads(4)
    with pymupdf.open() as doc:
        doc.new_page().insert_text((40, 60), 'Conclusion\n' + PAST)
        doc.new_page().insert_text((40, 60), 'Conclusion\n' + FUTURE)
        pdf = doc.tobytes()
    path = tmp_path/'sample.pdf'
    path.write_bytes(pdf)
    subprocess.run([sys.executable, str(ROOT/'main.py'), str(path), '--mode', 'context'],
                   cwd=tmp_path, check=True, timeout=180, env=dict(os.environ, OMP_NUM_THREADS='4'))
    result, = json.loads((tmp_path/'output'/'future_work.json').read_text())
    assert result['error'] is None
    item, = result['items']
    assert (item['quote'], item['section'], item['page']) == (FUTURE, 'Conclusion', 2)
    assert PAST not in (tmp_path/'output'/'future_work.md').read_text()
    app = AppTest.from_file(str(ROOT/'app.py'), default_timeout=180).run()
    app.radio[0].set_value('context').run()
    app.file_uploader[0].upload('sample.pdf', pdf, 'application/pdf')
    app.run()
    app.button[0].click().run()
    assert not app.exception
    browser, = app.session_state['results']
    assert browser['error'] is None
    assert [x['quote'] for x in browser['items']] == [FUTURE]


def test_artifact_and_training_count():
    import hashlib
    report = json.loads((ROOT/'benchmarks'/'context_results.json').read_text())
    for name, digest in report['sha256'].items():
        assert hashlib.sha256((context.DIRECTORY/name).read_bytes()).hexdigest() == digest
    _, net, cutoff = context.runtime()
    assert sum(p.numel() for p in net.parameters()) == report['parameters']
    assert cutoff == report['history'][report['epoch']-1]['threshold']
