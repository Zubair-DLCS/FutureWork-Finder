from pathlib import Path
import json


def test_assisted_notebook():
    nb = json.loads(Path('benchmarks/Assisted_GPU.ipynb').read_text())
    code = '\n'.join(''.join(c['source']) for c in nb['cells'] if c['cell_type']=='code')
    compile(code,'assisted','exec')
    assert 'torch.cuda.is_available()' in code
    assert 'apply_review = False' in code
    assert 'benchmarks.assisted_gpu' in code
    assert 'hashlib.file_digest' in code
    assert all(not c.get('outputs') for c in nb['cells'])
