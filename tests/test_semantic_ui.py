from pathlib import Path
from unittest.mock import patch
import json
import pymupdf
from streamlit.testing.v1 import AppTest
from futurework import semantic


def test_consent_and_source_match():
    sentence = 'We will test the method on Arabic texts.'
    with pymupdf.open() as doc:
        doc.new_page().insert_text((50,80),'Discussion\n'+sentence)
        raw = doc.tobytes()
    app=AppTest.from_file(str(Path(__file__).resolve().parents[1]/'app.py'),default_timeout=30).run()
    app.radio[0].set_value('semantic').run()
    with patch.object(semantic,'embed',return_value=[[1.,0.]]*11) as embed,patch.object(
            semantic.llm,'ask',return_value=json.dumps({'s0':'FUTURE'})) as ask:
        app.file_uploader[0].upload('study.pdf',raw,'application/pdf')
        app.run()
        assert app.button[0].disabled
        embed.assert_not_called()
        ask.assert_not_called()
        app.checkbox[0].check().run()
        app.button[0].click().run()
        assert not app.exception
        item=app.session_state['results'][0]['items'][0]
        assert (item['quote'],item['page'],item['section'])==(sentence,1,'Discussion')
        embed.assert_called_once()
        ask.assert_called_once()


def test_reranker_consent():
    sentence = 'We will evaluate the approach on more languages.'
    with pymupdf.open() as doc:
        doc.new_page().insert_text((50,80),'Discussion\n'+sentence)
        raw = doc.tobytes()
    app=AppTest.from_file(str(Path(__file__).resolve().parents[1]/'app.py'),default_timeout=30).run()
    app.radio[0].set_value('rerank').run()
    with patch.object(semantic,'embed',return_value=[[1.,0.]]*11) as embed, \
         patch('futurework.scibert.scores',return_value=([.87],.67)) as score, \
         patch.object(semantic.llm,'ask') as ask:
        app.file_uploader[0].upload('example.pdf',raw,'application/pdf')
        app.run()
        assert app.button[0].disabled
        embed.assert_not_called()
        score.assert_not_called()
        app.checkbox[0].check().run()
        app.button[0].click().run()
        assert not app.exception
        result=app.session_state['results'][0]
        assert result['items'][0]['quote']==sentence
        assert result['items'][0]['score']==.87
        ask.assert_not_called()
