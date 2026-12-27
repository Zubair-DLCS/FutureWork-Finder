"""Build a sparse portable classifier from FWS. No pickle at runtime."""
import sys
import json
from pathlib import Path
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import precision_recall_fscore_support
from .fws import corpus
from futurework.intent import features


def train(path):
    output = Path(sys.argv[2] if len(sys.argv) > 2 else "output")
    output.mkdir(parents=True, exist_ok=True)
    data = corpus(path)
    keys = list(data)
    # Exclude the first 200 previous benchmark IDs and reserve 1600 more.
    def rows(ids):
        return [(r, y) for key in ids for _,y,r in data[key]]
    train_rows = rows(keys[2800:])
    dev = rows(keys[1800:2800])
    got = {r["text"] for r,y in train_rows}
    dev = [(r,y) for r,y in dev if r["text"] not in got]
    vector = CountVectorizer(analyzer=lambda r: sorted(features(r["text"],r["section"])),
                             binary=True, min_df=12)
    x = vector.fit_transform([r for r,y in train_rows])
    valid = vector.transform([r for r,y in dev])
    for c in (.22,.5,1):
        clf = LogisticRegression(solver="liblinear",penalty="l1",C=c,random_state=2026,
                                 max_iter=500, tol=0.0001)
        clf.fit(x,[y for r,y in train_rows])
        model = {"bias":round(float(clf.intercept_[0]),5),
                 "weights": {k:round(float(v),5) for k,v in zip(vector.get_feature_names_out(),clf.coef_[0]) if v}}
        print(c,len(model["weights"]),flush=True)
        prob = clf.predict_proba(valid)[:,1]
        for t in [.25,.35,.4,.45,.5,.55,.6,.65,.7,.75,.8]:
            print(t,[round(float(m),4) for m in precision_recall_fscore_support(
                [y for r,y in dev],prob>=t,average="binary")[:3]],flush=True)
        (output / f"intent{c}.json").write_text(json.dumps(model,separators=(',',':'),sort_keys=True))


if __name__ == '__main__':
    train(sys.argv[1])
