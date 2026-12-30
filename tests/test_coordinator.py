from pathlib import Path
import pytest
from streamlit.testing.v1 import AppTest
from futurework import coordinator as co
from futurework.annotate import export


def sample():
    a = {str(i)*64:dict(id=str(i)*64,sentence='Text | Example '+str(i),
                       label=label,reason='Private note') for i,label in enumerate('101U')}
    b = {uid:dict(a[uid],label=y) for uid,y in zip(reversed(a),'U001')}
    return a,b


def test_pair(monkeypatch):
    a,b = sample()
    monkeypatch.setattr(co,'BATCHES',{co.signature(a):('A','first'),co.signature(b):('B','first')})
    stats,pending = co.compare(a,b)
    assert stats['agreement']==pytest.approx(2/3)
    assert stats['kappa']==pytest.approx(.4)
    assert len(pending)==2 and b'Private' not in export(pending)
    with pytest.raises(ValueError):
        co.finalize(a,b,pending)
    for row in pending.values():
        row.update(label='U',reason='Ambiguous')
    assert co.finalize(a,b,pending)['unresolved']==2
    with pytest.raises(ValueError):
        co.compare(a,a)
    for data in [a,b]:
        for r in data.values():
            r['label']='1'
    assert co.finalize(a,b,{})['agreement']['kappa'] is None
    a['0'*64]['sentence']+=' edited'
    with pytest.raises(ValueError):
        co.compare(a,b)


def test_screen(monkeypatch):
    a,b = sample()
    monkeypatch.setattr(co,'BATCHES',{co.signature(a):('A','first'),co.signature(b):('B','first')})
    app = AppTest.from_file(str(Path('app.py').resolve())).run()
    app.sidebar.selectbox[0].set_value('Compare reviews').run()
    for i,rows in enumerate([a,b]):
        app.file_uploader[i].upload('AB'[i]+'.csv',export(rows),'text/csv')
    app.run()
    assert not app.exception and app.metric[2].value=='2'
    pending = co.compare(a,b)[1]
    for r in pending.values():
        r.update(label='0',reason='No investigation')
    app.file_uploader[2].upload('adjudicate.csv',export(pending),'text/csv')
    app.run()
    assert app.success and not app.exception
