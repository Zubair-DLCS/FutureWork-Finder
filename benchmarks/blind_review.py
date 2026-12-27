"""Local two-reader annotation and adjudication. Never upload paper text."""
import argparse
import csv
import json
from pathlib import Path
from .source_data import digest, sources


def sample(parts, limit):
    if limit < 0:
        raise ValueError('Negative paper limit')
    items = {}
    for split, groups in parts.items():
        keys = sorted(groups,key=lambda k:digest('review-v1/'+k))
        for k in keys[:limit or None]:
            for i,_,r in groups[k]:
                uid = digest(json.dumps([split,k,i,r['text']],ensure_ascii=False))
                if uid in items:
                    raise ValueError('Duplicate identifier')
                items[uid] = (split,k,i,r)
    if not items:
        raise ValueError('Empty review')
    return items


def export(path, items, salt):
    with path.open('x',encoding='utf-8-sig',newline='') as f:
        writer = csv.writer(f)
        writer.writerow(['id','sentence','label','reason'])
        for uid in sorted(items,key=lambda u:digest(salt+u)):
            # A fixed prefix prevents spreadsheet formula evaluation.
            writer.writerow([uid,'Text | '+items[uid][-1]['text'],'',''])


def read(path, items, final=False):
    answers = {}
    with path.open(encoding='utf-8-sig',newline='') as f:
        for row in csv.DictReader(f):
            uid = row['id']
            if uid not in items or uid in answers or row['sentence'] != 'Text | '+items[uid][-1]['text']:
                raise ValueError('Unknown, duplicate or changed item')
            value = row['label'].strip()
            if value not in (('0','1') if final else ('0','1','U')):
                raise ValueError('Missing or invalid label for '+uid)
            if (final or value=='U') and not row['reason'].strip():
                raise ValueError('Reason required for '+uid)
            answers[uid] = value
    if answers.keys()!=items.keys():
        raise ValueError('Missing rows')
    return answers


def compare(items, a, b):
    pending = {u:v for u,v in items.items() if a[u]!=b[u] or a[u]=='U'}
    stats = {}
    for domain in ('nlp','bio'):
        ids = [u for u,v in items.items() if v[0].startswith(domain)]
        valid = [u for u in ids if 'U' not in (a[u],b[u])]
        n = len(valid)
        pa = sum(a[u]==b[u] for u in valid)/n if n else None
        pe = sum(sum(a[u]==y for u in valid)*sum(b[u]==y for u in valid)
                 for y in ('0','1'))/(n*n) if n else None
        stats[domain] = dict(total=len(ids),binary_pairs=n,uncertain=len(ids)-n,
                             pending=sum(u in pending for u in ids),agreement=pa,
                             kappa=(pa-pe)/(1-pe) if n and pe!=1 else None)
    return pending,stats


def resolve(items,a,b,decisions):
    pending,_ = compare(items,a,b)
    if decisions.keys()!=pending.keys() or not set(decisions.values())<=set('01'):
        raise ValueError('Resolve exactly the outstanding items')
    groups = {}
    for u,(split,k,i,r) in items.items():
        groups.setdefault(split,{}).setdefault(k,[]).append((i,int(decisions.get(u,a[u])),r))
    return groups


def run(action,folder,items):
    if action=='prepare':
        folder.mkdir(exist_ok=False,parents=True)
        for role in ('A','B'):
            export(folder/(role+'.csv'),items,role)
        return
    a,b = [read(folder/(role+'.csv'),items) for role in ('A','B')]
    pending,stats = compare(items,a,b)
    print(json.dumps(stats))
    path = folder/'adjudicate.csv'
    if action=='compare':
        export(path,pending,'C')
        return
    decisions = read(path,pending,final=True)
    groups = resolve(items,a,b,decisions)
    from .source_data import index
    with (folder/'reviewed.json').open('x') as f:
        rows = [dict(row,origin='dual-review') for row in index(groups)]
        json.dump(dict(agreement=stats,rows=rows),f,indent=2)
    return groups


if __name__=='__main__':
    p = argparse.ArgumentParser()
    p.add_argument('action',choices=['prepare','compare','finish'])
    p.add_argument('--papers',type=int,default=2,help='per split and domain, 0 selects all')
    p.add_argument('--folder',type=Path,default=Path('private-review'))
    args = p.parse_args()
    run(args.action,args.folder,sample(sources()[0],args.papers))
