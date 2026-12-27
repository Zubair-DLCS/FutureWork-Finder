import pytest
from futurework import context, pipeline


def row(text, section='Conclusion'):
    return dict(text=text, page=4, section=section)


def test_related_context_is_invariant_to_order_and_confined_to_section():
    target = row('Larger multilingual datasets may help.')
    related = row('We trained on multilingual datasets.')
    unrelated = row('Runtime increased.')
    other = row('Larger multilingual datasets may help us.', 'Results')
    sequence = [target, unrelated, other, related]
    pair = context.pairs(sequence)[0]
    assert pair[0] == target['text'] and pair[1].endswith(related['text'])
    assert context.pairs(sequence[::-1])[-1] == pair
    assert context.pairs([target, target])[0][1].strip() == 'Conclusion .'


def test_context_missing_checkpoint(monkeypatch, tmp_path):
    monkeypatch.setattr(context, 'DIRECTORY', tmp_path)
    context.runtime.cache_clear()
    monkeypatch.setattr(pipeline, 'read_paper', lambda path: [row('Our proposal.')])
    result, = pipeline.analyze(['a.pdf'], 'context')
    assert not result['items'] and 'context-model' in result['error']


def test_mine_only_training_negatives():
    torch = pytest.importorskip('torch')
    pytest.importorskip('safetensors')
    from benchmarks.train_context import mine
    labels = torch.tensor([1,0,1,0,1])
    scores = torch.tensor([.99,.97,.80,.71,.90])
    assert mine(labels, scores) == [1]
