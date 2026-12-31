"""Cross-fit a lexical false-positive filter on public training papers only."""
import json
from pathlib import Path

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import FeatureUnion

from .directions import build, paper_id
from .precision_scores import FIELDS
from .report import metrics, delta

DOMAINS = ('nlp', 'bio', 'cord')
WEIGHTS = (.25, .5, 1., 2., 4.)


def features():
    return FeatureUnion([
        ('words', TfidfVectorizer(ngram_range=(1, 2), min_df=3, sublinear_tf=True,
                                  max_features=80000)),
        ('chars', TfidfVectorizer(analyzer='char_wb', ngram_range=(3, 5), min_df=5,
                                  max_features=80000, sublinear_tf=True))
    ])


def learner():
    return LogisticRegression(C=4, max_iter=500, random_state=2026)


def mine(text, labels, groups):
    # Each training prediction comes from a model and vocabulary fitted on other papers.
    margin = np.full(len(labels), np.nan)
    for train, held in GroupKFold(5).split(text, labels, groups):
        assert set(groups[train]).isdisjoint(groups[held])
        vec = features()
        fit = learner().fit(vec.fit_transform(text[train]), labels[train])
        margin[held] = fit.decision_function(vec.transform(text[held]))
    assert np.isfinite(margin).all()
    return (labels == 0) & (margin >= 0)


def lexical(data):
    examples = [(r['text'], y, paper_id(k)) for d in DOMAINS
                for k, rows in data[d+'_train'].items() for _, y, r in rows]
    text, labels, groups = map(np.asarray, zip(*examples))
    assert len(text) == 41043
    hard = mine(text, labels, groups)
    print('MINED', int(hard.sum()), 'of', int((labels == 0).sum()), flush=True)
    assert hard.any()
    vec = features()
    x = vec.fit_transform(text)
    fits = [learner().fit(x, labels, sample_weight=1. + scale*hard) for scale in (0, 2)]
    scores = {}
    for field in FIELDS:
        rows = [r['text'] for rs in data[field].values() for _, _, r in rs]
        block = vec.transform(rows)
        scores[field] = [fit.decision_function(block) for fit in fits]
    return int(hard.sum()), scores


def assemble(data, directory):
    parts = {f:{} for f in FIELDS}
    for i in range(8):
        for field, papers in json.loads((directory/f'part-{i}.json').read_text()).items():
            if parts[field].keys() & papers.keys():
                raise ValueError('Duplicate paper in cached scores')
            parts[field].update(papers)
    result = {}
    for f, papers in parts.items():
        if papers.keys() != data[f].keys():
            raise ValueError('Incomplete paper coverage')
        preds = []
        for k, rows in data[f].items():
            if [i for i, _, _ in rows] != [i for i, _ in papers[k]]:
                raise ValueError('Source rows differ')
            preds.extend(p for _, p in papers[k])
        p = np.asarray(preds)
        if not ((p >= 0) & (p <= 1)).all():
            raise ValueError('Invalid reference score')
        result[f] = np.log(np.maximum(1e-7, p)/np.maximum(1e-7, 1-p))
    return result


def rates(y, scores, cuts):
    # Include every tied score at the threshold.
    hits = y.sum() - np.searchsorted(np.sort(scores[y]), cuts)
    selected = len(y) - np.searchsorted(np.sort(scores), cuts)
    return hits / np.maximum(selected, 1), hits / y.sum(), 2*hits / (selected + y.sum())


def choose(dev, weights):
    best = {}
    for w in weights:
        scores = [s+w*v for y, s, v in dev]
        cuts = np.unique(np.concatenate(scores))
        p, r, f = np.stack([rates(y, z, cuts) for (y, _, _), z in zip(dev, scores)], axis=1)
        meets = (p.min(axis=0) >= .90) & (r.min(axis=0) >= .85)
        for mode, eligible, objective in [
            ('recall', r.min(axis=0) >= .85, p.mean(axis=0)),
            ('precision', p.min(axis=0) >= .90, r.mean(axis=0)),
            ('balanced', np.ones(len(cuts), dtype=bool), f.mean(axis=0))
        ]:
            mask = meets if meets.any() else eligible
            if not mask.any():
                continue
            i = np.argmax(np.where(mask, objective, -1))
            rank = (bool(meets[i]), float(objective[i]), -w)
            if mode not in best or rank > best[mode][0]:
                best[mode] = rank, w, float(cuts[i])
    return {m:dict(weight=w, cut=c, both=rank[0], objective=rank[1])
            for m, (rank, w, c) in best.items()}


def counts(y, pred):
    return metrics(*(int(v.sum()) for v in (y & pred, ~y & pred, y & ~pred, ~y & ~pred)))


def mapping(groups, mask):
    it = iter(mask)
    return {k:dict(pred=[i for i, _, _ in rows if next(it)]) for k, rows in groups.items()}


def run():
    data = build()
    sci = assemble(data, Path('cache'))
    mined, aux = lexical(data)
    def gold(field):
        return np.array([y for rows in data[field].values() for _, y, _ in rows], dtype=bool)
    settings = {}
    for name, j, weights in [('sci', 0, (0.,)), ('plain', 0, WEIGHTS), ('hard', 1, WEIGHTS)]:
        dev = [(gold(f), sci[f], aux[f][j]) for f in FIELDS if f.endswith('_dev')]
        settings[name] = choose(dev, weights)
    print('LOCK', json.dumps(settings), flush=True)
    report = dict(mined=mined, settings=settings, results={})
    for field in FIELDS:
        y = gold(field)
        masks = {'original':sci[field] >= np.log(.28/.72)}
        for name, modes in settings.items():
            for mode, cfg in modes.items():
                masks[name+'_'+mode] = sci[field]+cfg['weight']*aux[field][int(name=='hard')] >= cfg['cut']
        rows = {k:counts(y, mask) for k, mask in masks.items()}
        if field.endswith('_test'):
            for a,b in [('sci_recall','hard_recall'), ('plain_recall','hard_recall'),
                        ('original','hard_balanced')]:
                groups = data[field]
                rows[b+'_vs_'+a] = delta(groups, mapping(groups,masks[a]), mapping(groups,masks[b]))
        report['results'][field] = rows
        print('RESULT', field, json.dumps(rows), flush=True)
    Path('precision-report.json').write_text(json.dumps(report, indent=2))


if __name__ == '__main__':
    run()
