"""Standalone coordinator utility for the fresh review packet. Python 3.10+."""
import csv
import hashlib
import json
from pathlib import Path
import sys


def digest(s):
    return hashlib.sha256(s.encode()).hexdigest()


def check(items, manifest):
    groups = {}
    for uid,(split,k,i,r) in items.items():
        domain,part = split.rsplit('_',1)
        if manifest[domain][k]['split'] != part or uid != digest(json.dumps([domain,k,i,r['text']])):
            raise ValueError('Changed item or split')
        groups.setdefault((domain,k),[]).append((i,r['section'],r['text']))
    for domain,papers in manifest.items():
        for k,m in papers.items():
            rows = sorted(groups[domain,k])
            signature = digest(json.dumps([v[1:] for v in rows],ensure_ascii=False))
            if [v[0] for v in rows]!=list(range(m['n'])) or signature!=m['sha256']:
                raise ValueError('Changed source records')


def read(path, items, final=False):
    answers = {}
    with path.open(encoding='utf-8-sig',newline='') as stream:
        for row in csv.DictReader(stream):
            uid = row['id']
            if uid not in items or uid in answers or row['sentence']!='Text | '+items[uid][-1]['text']:
                raise ValueError('Changed, duplicate or unknown record')
            value = row['label'].strip()
            if value not in ('0','1','U') or ((final or value=='U') and not row['reason'].strip()):
                raise ValueError('Label or rationale missing for '+uid)
            answers[uid] = value
    if answers.keys()!=items.keys():
        raise ValueError('Missing records')
    return answers


def run(folder, action):
    def load(name):
        return json.loads((folder/name).read_text(encoding='utf8'))
    items = load('items.json')
    manifest = load('manifest.json')
    check(items,manifest)
    a,b = [read(folder/(role+'.csv'),items) for role in 'AB']
    pending = {k:v for k,v in items.items() if a[k]!=b[k] or a[k]=='U'}
    stats = {}
    for domain in manifest:
        ids = [k for k,v in items.items() if v[0].startswith(domain+'_')]
        valid = [k for k in ids if 'U' not in (a[k],b[k])]
        n = len(valid)
        observed = sum(a[k]==b[k] for k in valid)/n if n else None
        expected = sum(sum(a[k]==y for k in valid)*sum(b[k]==y for k in valid)
                       for y in '01')/(n*n) if n else None
        stats[domain] = dict(total=len(ids), binary_pairs=n, uncertain=len(ids)-n,
                             agreement=observed, pending=sum(k in pending for k in ids),
                             kappa=(observed-expected)/(1-expected) if n and expected<1 else None)
    print(json.dumps(stats,indent=2))
    path = folder/'adjudicate.csv'
    if action=='compare':
        with path.open('x',encoding='utf-8-sig',newline='') as out:
            w = csv.writer(out)
            w.writerow(['id','sentence','label','reason'])
            for k in sorted(pending):
                w.writerow([k,'Text | '+items[k][-1]['text'],'',''])
        return
    if action!='finish':
        raise ValueError('Use compare or finish')
    resolved = read(path,pending,True)
    rows = []
    for k,(split,paper,i,r) in items.items():
        value = resolved.get(k,a[k])
        rows.append(dict(id=k,split=split,paper=paper,row=i,sha256=digest(r['text']),
                         label=None if value=='U' else int(value),adjudicated=k in resolved))
    with (folder/'reviewed.json').open('x',encoding='utf8') as out:
        json.dump(dict(agreement=stats,rows=rows),out,indent=2)


if __name__=='__main__':
    run(Path(__file__).parent,sys.argv[1])
