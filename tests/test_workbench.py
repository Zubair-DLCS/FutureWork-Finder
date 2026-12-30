from pathlib import Path
import zipfile
import pymupdf
import pytest
from streamlit.testing.v1 import AppTest
from futurework import annotate, full, scibert
from futurework.reader import read_paper
from futurework.fields import identify
from benchmarks.blind_review import read


def test_reader(tmp_path):
    path = tmp_path/'test.pdf'
    with pymupdf.open() as doc:
        for n in range(3):
            doc.new_page().insert_text((30,60),f'Journal of Methods\nDiscussion\nProf. Tan studied Fig. 2. 25 trials followed. We plan more tests on sample {n}.')
        doc.save(path)
    records = read_paper(path)
    assert len(records)==9
    assert records[0]['text']=='Prof. Tan studied Fig. 2.'
    assert records[-1]['page']==3
    assert records[-1]['section']=='Discussion'


def test_field():
    assert identify([dict(text='School students and teachers')])['field']=='Education'
    assert identify([dict(text='Voltage voltage')])['field']=='Uncertain'
    assert identify([dict(text='Jamming in wireless networks')])['field']=='Wireless communications'


def test_bad_zip(tmp_path,monkeypatch):
    monkeypatch.setattr(scibert,'directory',lambda:tmp_path)
    with zipfile.ZipFile(tmp_path/'bad.zip','w') as z:
        z.writestr('control.safetensors',b'bad')
    with pytest.raises(ValueError):
        full.install(tmp_path/'bad.zip')
    assert not (tmp_path/'control.safetensors').exists()


def test_review(tmp_path):
    uid = 'a'*64
    raw = ('id,sentence,label,reason\n'+uid+',Text | Sample sentence,,\n').encode()
    app = AppTest.from_file(str(Path('app.py').resolve())).run()
    app.sidebar.selectbox[0].set_value('Review sentences').run()
    app.file_uploader[0].upload('A.csv',raw,'text/csv')
    app.run()
    assert app.button[2].disabled
    app.text_input[0].set_value('Missing subject').run()
    app.button[2].click().run()
    assert not app.exception and app.success
    saved = annotate.export(app.session_state['answers'])
    path = tmp_path/'A.csv'
    path.write_bytes(saved)
    assert read(path,{uid:('train','P',0,dict(text='Sample sentence'))})=={uid:'U'}
    assert annotate.parse(saved)[uid]['reason']=='Missing subject'
    with pytest.raises(ValueError):
        annotate.parse(raw+raw)
