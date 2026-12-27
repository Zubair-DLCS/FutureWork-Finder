"""Separate source fits, development selection and fixed cross-field evaluation."""
import json
from pathlib import Path
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from .source_data import sources
from .report import evaluate


def flatten(groups):
    rows = [row for paper in groups.values() for row in paper]
    return [r['text'] for _,_,r in rows], np.array([y for _,y,_ in rows])


def select(scores, y):
    options = []
    for i in range(1,100):
        pred = scores >= i/100
        tp = int(y[pred].sum())
        fp = int(pred.sum())-tp
        fn = int(y.sum())-tp
        options.append((10*tp>=9*(tp+fp) and 20*tp>=17*(tp+fn),
                        2*tp/(2*tp+fp+fn), i/100))
    return max(options)[2]


def fit(data, domain):
    texts,y = flatten(data[domain+'_train'])
    vec = TfidfVectorizer(ngram_range=(1,2),min_df=2,sublinear_tf=True)
    x = vec.fit_transform(texts)
    clf = LogisticRegression(C=8,max_iter=1000,random_state=2026).fit(x,y)
    dev, gold = flatten(data[domain+'_dev'])
    cutoff = select(clf.predict_proba(vec.transform(dev))[:,1],gold)
    result = dict(cutoff=cutoff)
    for target in ['nlp','bio']:
        groups = data[target+'_test']
        scores = clf.predict_proba(vec.transform(flatten(groups)[0]))[:,1]
        yes = iter(scores>=cutoff)
        pred = {k:dict(pred=[i for i,_,_ in rows if next(yes)],unverified=0)
                for k,rows in groups.items()}
        result[target] = evaluate(groups,pred)
    return result


if __name__ == '__main__':
    data,_ = sources()
    report = {k:fit(data,k) for k in ['nlp','bio']}
    print(json.dumps(report))
    Path('source-audit/baseline.json').write_text(json.dumps(report,indent=2)+'\n')
