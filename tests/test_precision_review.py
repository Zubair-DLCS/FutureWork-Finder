import json
import pytest

np = pytest.importorskip('numpy')
pytest.importorskip('sklearn')
from benchmarks.precision_review import FIELDS, assemble, choose, mine, rates


def test_rates_include_ties():
    y = np.array([True, False, True])
    p, r, f = rates(y, np.array([1., 1., 0.]), np.array([1., 2.]))
    np.testing.assert_allclose([p,r,f], [[.5,0.],[.5,0.],[.5,0.]])


def test_require_recall_in_each_domain():
    y = np.array([True, False])
    dev = [(y, np.array([s, 0.]), np.zeros(2)) for s in (5., -1., 3.)]
    locked = choose(dev, [0.])
    assert locked['recall']['cut'] == -1.
    assert not locked['recall']['both']
    assert 'precision' not in locked


def test_target_priority():
    y = np.array([True, False])
    dev = [(y, np.zeros(2), np.array([1., -1.]))]*3
    locked = choose(dev, [0., 1.])
    assert all(v['both'] and v['weight'] == 1. for v in locked.values())


def test_mining_excludes_positives():
    groups = np.repeat(np.arange(10), 4)
    text = np.tile(
        ['study future directions']*3 + ['past results'], 10)
    labels = np.tile([1, 1, 0, 0], 10)
    np.testing.assert_array_equal(mine(text, labels, groups), np.tile([False,False,True,False],10))


def test_detect_cache_mismatch(tmp_path):
    for i in range(8):
        (tmp_path/f'part-{i}.json').write_text(json.dumps({f:{str(i):[[i,.5]]} for f in FIELDS}))
    data = {f:{str(i):[(i,1,{})] for i in range(8)} for f in FIELDS}
    assert all(np.all(s==0.) for s in assemble(data,tmp_path).values())
    data[FIELDS[0]]['0'] = [(10,1,{})]
    with pytest.raises(ValueError, match='Source rows'):
        assemble(data,tmp_path)
