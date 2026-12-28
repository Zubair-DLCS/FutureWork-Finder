"""Matched lexical controls. The expert development split remains unused."""
import json
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from threadpoolctl import threadpool_limits
from .directions import build
from .report import evaluate, delta
from .source_baseline import flatten, select


def compare(data):
    train = {**data['nlp_train'], **data['bio_train']}
    dev, gold = flatten({**data['nlp_dev'], **data['bio_dev']})
    report, previous = {}, {}
    for name in ('control', 'expanded'):
        if name == 'expanded':
            train.update(data['cord_train'])
        text, y = flatten(train)
        vector = TfidfVectorizer(ngram_range=(1,2), min_df=2, sublinear_tf=True)
        model = LogisticRegression(C=8, max_iter=1000, random_state=2026)
        model.fit(vector.fit_transform(text), y)
        cutoff = select(model.predict_proba(vector.transform(dev))[:,1], gold)
        result = report[name] = dict(cutoff=cutoff, n=len(y))
        for target in ('nlp','bio','cord'):
            groups = data[target+'_test']
            scores = model.predict_proba(vector.transform(flatten(groups)[0]))[:,1]
            yes = iter(scores >= cutoff)
            predictions = {k:dict(pred=[i for i,_,_ in rows if next(yes)], unverified=0)
                           for k,rows in groups.items()}
            result[target] = evaluate(groups, predictions)
            if target in previous:
                result[target]['change'] = delta(groups, previous[target], predictions)
            previous[target] = predictions
    return report


if __name__ == '__main__':
    with threadpool_limits(limits=1):
        print('LEXICAL', json.dumps(compare(build())))
