import pytest
import torch
from safetensors.torch import load_file
from benchmarks.full_scibert import FullModel,encode,probabilities
from futurework import full,scibert


@pytest.mark.parametrize('name',['expanded','control'])
def test_equivalence(name):
    records = [dict(text=t,section='Discussion',page=1) for t in [
        'The study tested a single method on two datasets.',
        'Future research should test this method in additional languages.',
        'We used French and English.']]
    net = FullModel()
    net.load_state_dict(load_file(str(scibert.directory()/(name+'.safetensors'))))
    tokens,_ = encode(net,{'paper':[(i,0,r) for i,r in enumerate(records)]})
    expected = probabilities(net,tokens,'cpu')
    values,cutoff = full.scores(records,name)
    torch.testing.assert_close(torch.tensor(values),expected)
    assert cutoff == {'expanded':.28,'control':.54}[name]
