"""Paper-disjoint machine suggestions. Never fit on development or test data."""
import csv
import json
from pathlib import Path
from .source_data import digest, canonical, sources


def score(train, query):
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.linear_model import LogisticRegression
    from threadpoolctl import threadpool_limits
    v = TfidfVectorizer(ngram_range=(1,2), sublinear_tf=True, min_df=2)
    with threadpool_limits(limits=1):
        x = v.fit_transform([r['text'] for _,_,_,r in train])
        clf = LogisticRegression(C=8,max_iter=1000,random_state=2026)
        clf.fit(x,[y for _,_,y,_ in train])
        return clf.predict_proba(v.transform([r['text'] for _,_,_,r in query]))[:,1]


def annotate(groups,domain):
    pool = [(k,i,y,r) for k,rows in groups.items() for i,y,r in rows]
    result = []
    for fold in range(5):
        held = {k for k in groups if int(digest(k),16)%5==fold}
        query = [x for x in pool if x[0] in held]
        if not query:
            continue
        seen = {canonical(x[-1]['text']) for x in query}
        train = [x for x in pool if x[0] not in held and canonical(x[-1]['text']) not in seen]
        for (k,i,y,r),p in zip(query,score(train,query),strict=True):
            uid = digest(json.dumps([domain,k,i,r['text']],ensure_ascii=False))
            result.append(dict(uid=uid,domain=domain,paper=k,row=i,source=y,
                               score=round(float(p),6),proposal=int(p>=.5),fold=fold))
    return result


def priority(rows):
    """Per field, 6 conflicts per source class then 8 boundary cases."""
    selected = {}
    for y in (0,1):
        conflicts = [r for r in rows if r['source']==y and r['proposal']!=y]
        for r in sorted(conflicts,key=lambda r:(-abs(r['score']-y),r['uid']))[:6]:
            selected[r['uid']] = 'conflict'
    for r in sorted(rows,key=lambda r:(abs(r['score']-.5),r['uid'])):
        if len(selected)>=20:
            break
        selected.setdefault(r['uid'],'boundary')
    return selected


def prepare(data, out):
    annotations, queue = [], {}
    for d in ('nlp','bio'):
        groups = data[d+'_train']
        rows = annotate(groups,d)
        chosen = priority(rows)
        records = {(k,i):r for k,v in groups.items() for i,_,r in v}
        for row in rows:
            row['review'] = chosen.get(row['uid'])
            if row['review']:
                queue[row['uid']] = records[row['paper'],row['row']]['text']
        annotations.extend(rows)
    out.mkdir(exist_ok=True)
    with (out/'review.csv').open('x',encoding='utf-8-sig',newline='') as f:
        w = csv.writer(f)
        w.writerow(['id','sentence','label'])
        for uid,text in sorted(queue.items()):
            w.writerow([uid,'Text | '+text,''])
    (out/'suggestions.json').write_text(json.dumps(annotations))
    return annotations


def decisions(path, rows, data):
    pending = {r['uid']:r for r in rows if r['review']}
    labels = {}
    if path.suffix.lower()=='.json':
        compact = {}
        for uid,row in sorted(pending.items()):
            text = next(r['text'] for i,_,r in data[row['domain']+'_train'][row['paper']] if i==row['row'])
            if uid[:10] in compact:
                raise ValueError('ID collision')
            compact[uid[:10]] = ' '.join(text.split())
        expected = digest('\n'.join(k+' '+v for k,v in compact.items()))
        def unique(pairs):
            if len(dict(pairs))!=len(pairs):
                raise ValueError('Duplicate key')
            return dict(pairs)
        obj = json.loads(path.read_text(encoding='utf-8-sig'),object_pairs_hook=unique)
        answers = obj['labels']
        if obj['fingerprint']!=expected or answers.keys()!=compact.keys():
            raise ValueError('Review queue mismatch')
        repeated = {}
        for uid in pending:
            answer = answers[uid[:10]]
            if answer not in ('0','1','U') or repeated.setdefault(compact[uid[:10]],answer)!=answer:
                raise ValueError('Invalid or inconsistent decision')
            labels[uid] = answer
        return labels
    with path.open(encoding='utf-8-sig',newline='') as f:
        for line in csv.DictReader(f):
            uid = line['id']
            if uid not in pending or uid in labels or line['label'] not in ('0','1','U'):
                raise ValueError('Unexpected, duplicate or invalid review')
            row = pending[uid]
            text = next(r['text'] for i,_,r in data[row['domain']+'_train'][row['paper']] if i==row['row'])
            if line['sentence']!='Text | '+text:
                raise ValueError('Sentence changed')
            labels[uid] = line['label']
    if labels.keys()!=pending.keys():
        raise ValueError('Missing decisions')
    return labels


def training(data, rows, labels, domains):
    groups, weights = {}, {}
    lookup = {(r['domain'],r['paper'],r['row']):r for r in rows}
    for domain in domains:
        for k,items in data[domain+'_train'].items():
            for i,y,r in items:
                a = lookup[domain,k,i]
                if a['source']!=y:
                    raise ValueError('Source label changed')
                if a['review']:
                    answer = labels.get(a['uid'],'U')
                    if answer=='U':
                        continue
                    y,w = int(answer),1.
                else:
                    # Preserve the source decision. Discount contradictory suggestions.
                    w = 1. if a['proposal']==y else .65
                groups.setdefault(k,[]).append((i,y,r))
                weights[k,i] = w
    return groups,[weights[k,i] for k,v in groups.items() for i,_,_ in v]


if __name__=='__main__':
    prepare(sources()[0],Path('assisted'))
