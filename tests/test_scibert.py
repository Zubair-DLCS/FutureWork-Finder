import pytest
from futurework import pipeline, scibert


def test_scibert_boundary_and_source(monkeypatch):
    records = [dict(text='First sentence.', page=1, section='Discussion'),
               dict(text='Second sentence.', page=3, section='Conclusion')]
    monkeypatch.setattr(pipeline, 'read_paper', lambda path: records)
    monkeypatch.setattr(scibert, 'scores', lambda rows: ([0.3999, 0.4], 0.4))
    result, = pipeline.analyze(['test.pdf'], 'scibert')
    item, = result['items']
    assert item['direction'] == item['quote'] == records[1]['text']
    assert item['page'] == 3 and item['section'] == 'Conclusion'
    assert scibert.extract([]) == []


def test_no_silent_fallback(monkeypatch):
    monkeypatch.setattr(pipeline, 'read_paper', lambda path: [{}])
    def fail(rows):
        raise ValueError('Bad model')
    monkeypatch.setattr(scibert, 'scores', fail)
    result, = pipeline.analyze(['test.pdf'], 'scibert')
    assert result['error'] == 'Bad model' and not result['items']


def test_paper_split():
    pytest.importorskip('torch')
    pytest.importorskip('safetensors')
    from benchmarks.train_scibert import split
    data = {f'd{i}': [(i, 0, {'text': str(i)})] for i in range(801)}
    data['p1'] = [(802, 1, {'text': 'ACL sentence'})]
    data['n1'] = [(803, 0, {'text': 'acl SENTENCE!'})]
    data['n2'] = [(804, 1, {'text': '0.'})]
    train, dev, test = split(data)
    assert train == ['d800'] and test == ['p1'] and len(dev) == 800
