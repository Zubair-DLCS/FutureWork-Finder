"""Compare two fixed retrained checkpoints. Fit cutoffs on development papers only."""
from collections import Counter
import csv
from fractions import Fraction
import hashlib
import json
from pathlib import Path
import sys


def blend(control, expanded, tenths):
    if not all(0 <= v <= 1 for v in (control, expanded)):
        raise ValueError('Invalid score')
    if type(tenths) is not int or not 0 <= tenths <= 10:
        raise ValueError('Invalid control weight')
    if tenths in (0, 10):
        return control if tenths else expanded
    return (tenths*control+(10-tenths)*expanded)/10


def measure(rows, mask):
    if len(rows) != len(mask):
        raise ValueError('Prediction count mismatch')
    counts = Counter((r[1], int(p)) for r, p in zip(rows, mask))
    t, f, n, z = [counts[k] for k in [(1,1),(0,1),(1,0),(0,0)]]
    def pct(a, b):
        return round(100*a/b, 2) if b else None
    return dict(tp=t, fp=f, fn=n, tn=z, precision=pct(t,t+f),
                recall=pct(t,t+n), f1=pct(2*t,2*t+f+n))


def select(rows, weights):
    positives = sum(r[1] for r in rows)
    if not positives:
        raise ValueError('No positives')
    best = {}
    for w in weights:
        ordered = sorted(((blend(c,e,w),y) for _,y,c,e in rows), reverse=True)
        t = 0
        for i,(cut,y) in enumerate(ordered,1):
            t += y
            if i < len(rows) and ordered[i][0] == cut:
                continue
            p,r,f = Fraction(t,i), Fraction(t,positives), Fraction(2*t,i+positives)
            for goal,eligible,rank in [('balanced',True,(f,p)),('precision',10*t>=9*i,(r,p)),
                                       ('recall',20*t>=17*positives,(p,r))]:
                if not eligible:
                    continue
                key = (*rank,-abs(5-w),cut)
                if goal not in best or key > best[goal][0]:
                    best[goal] = key, (w,cut)
    return {k:v[1] for k,v in best.items()}


def predict(rows, setting):
    w,cut = setting
    return [blend(c,e,w)>=cut for _,_,c,e in rows]


def read(path):
    with Path(path).open(encoding='utf-8-sig',newline='') as stream:
        raw = list(csv.DictReader(stream))
    manifest = json.loads(Path(__file__).with_name('fresh_manifest.json').read_text())
    dev = {p for domain in manifest.values() for p,meta in domain.items() if meta['split']=='dev'}
    signature = hashlib.sha256(''.join(sorted(r['id'] for r in raw)).encode()).hexdigest()
    if signature != '95e6ebdcb6fb4fab3adc6f60383fdd904b4a4c1cd6a3f0facbb40fcd3000d979':
        raise ValueError('Expected the frozen development IDs')
    if {r['paper'] for r in raw} != dev or any(r['label'] not in ('0','1','U') for r in raw):
        raise ValueError('Invalid development data')
    return [(r['paper'],int(r['label']),float(r['control_trained_score']),
             float(r['expanded_trained_score'])) for r in raw if r['label']!='U']


def compare(rows):
    report = {}
    for name, weights in [('control',[10]),('expanded',[0]),('ensemble',range(1,10))]:
        settings = select(rows,weights)
        held = {goal:{} for goal in settings}
        folds = {}
        for paper in sorted({r[0] for r in rows}):
            train = [r for r in rows if r[0]!=paper]
            idx = [i for i,r in enumerate(rows) if r[0]==paper]
            folds[paper] = select(train,weights)
            for goal in settings:
                if goal in folds[paper]:
                    held[goal].update(zip(idx,predict([rows[i] for i in idx],folds[paper][goal])))
        for goal, setting in settings.items():
            mask = [held[goal][i] for i in range(len(rows))] if len(held[goal])==len(rows) else None
            report[name+'_'+goal] = dict(setting=setting, fitted=measure(rows,predict(rows,setting)),
                held=measure(rows,mask) if mask is not None else None,
                folds={k:v.get(goal) for k,v in folds.items()})
    for name, setting in [('control_fixed',(10,.54)),('expanded_fixed',(0,.28)),('equal_fixed',(5,.5))]:
        report[name] = dict(setting=setting, fixed=measure(rows,predict(rows,setting)))
    return report


if __name__ == '__main__':
    print(json.dumps(compare(read(sys.argv[1])),indent=2))
