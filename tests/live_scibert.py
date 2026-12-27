"""Explicit CPU integration test with the pinned base and bundled adapter."""
from futurework import scibert


def test_live_scibert():
    import torch
    torch.set_num_threads(4)
    rows = [dict(page=2, section='Conclusion', text=text) for text in [
        'In future work, we will investigate larger multilingual datasets.',
        'We evaluated the model on two datasets and reported the results in Table 1.']]
    selected = scibert.extract(rows)
    assert [x['quote'] for x in selected] == [rows[0]['text']]
    assert selected[0]['page'] == 2
    assert selected[0]['section'] == 'Conclusion'
    assert [x['quote'] for x in scibert.extract(rows[::-1])] == [rows[0]['text']]


def test_streamlit_pdf():
    from pathlib import Path
    import pymupdf
    from streamlit.testing.v1 import AppTest

    sentence = 'In future work, we will investigate larger multilingual datasets.'
    with pymupdf.open() as doc:
        doc.new_page().insert_text((40, 60), 'Results\nWe evaluated the model on two datasets.')
        doc.new_page().insert_text((40, 60), 'Conclusion\n' + sentence)
        pdf = doc.tobytes()

    app = AppTest.from_file(str(Path(__file__).resolve().parents[1]/'app.py'), default_timeout=180).run()
    app.radio[0].set_value('scibert').run()
    app.file_uploader[0].upload('paper.pdf', pdf, 'application/pdf')
    app.run()
    app.button[0].click().run()
    assert not app.exception
    result, = app.session_state['results']
    assert result['error'] is None
    item, = result['items']
    assert (item['quote'], item['page'], item['section']) == (sentence, 2, 'Conclusion')
