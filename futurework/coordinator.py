"""Compare complete, independently collected training worksheets."""
import csv
import hashlib
import json
from pathlib import Path
from .annotate import parse, export

BATCHES = json.loads(Path(__file__).with_name('batches.json').read_text())


def signature(rows):
    pairs = [[uid,r['sentence']] for uid,r in rows.items()]
    return hashlib.sha256(json.dumps(pairs,ensure_ascii=False).encode()).hexdigest()


def complete(rows, role):
    missing = sum(not r['label'] or ((role=='C' or r['label']=='U') and not r['reason'].strip())
                  for r in rows.values())
    if missing:
        raise ValueError(f'Reader {role} has {missing} incomplete decisions. Check labels and required reasons.')


def compare(a,b):
    batches = []
    for role, rows in [('A',a),('B',b)]:
        actual, batch = BATCHES.get(signature(rows),(None,None))
        if actual!=role:
            raise ValueError(f'Use the original reader {role} worksheet with unchanged text, IDs and row order.')
        complete(rows,role)
        batches.append(batch)
    if batches[0]!=batches[1] or a.keys()!=b.keys():
        raise ValueError('Choose the same batch for both readers.')
    pairs = {uid:(r['label'],b[uid]['label']) for uid,r in a.items()}
    valid = [(x,y) for x,y in pairs.values() if 'U' not in (x,y)]
    n = len(valid)
    same = sum(x==y for x,y in valid)
    expected = sum(sum(x==v for x,y in valid)*sum(y==v for x,y in valid) for v in '01')
    stats = dict(batch=batches[0],total=len(a),binary_pairs=n,uncertain=len(a)-n,
                 disagreements=n-same,agreement=same/n if n else None,
                 kappa=(same*n-expected)/(n*n-expected) if expected<n*n else None)
    pending = {u:dict(a[u],label='',reason='') for u in sorted(a)
               if 'U' in pairs[u] or pairs[u][0]!=pairs[u][1]}
    return stats,pending


def finalize(a,b,c):
    stats,pending = compare(a,b)
    if signature(pending)!=signature(c):
        raise ValueError('The adjudication sheet must contain exactly the requested sentences in order.')
    complete(c,'C')
    rows = []
    for uid,row in a.items():
        label = c.get(uid,row)['label']
        rows.append(dict(id=uid,label=None if label=='U' else int(label),adjudicated=uid in c))
    return dict(split='train',agreement=stats,unresolved=sum(x['label'] is None for x in rows),rows=rows)


def show(st):
    st.title('Compare reviews')
    st.write('Use the two completed CSV files from the same training batch. Keep the original row order.')
    cols = st.columns(2)
    files = [col.file_uploader('Reader '+role,type='csv',key='pair'+role)
             for role,col in zip('AB',cols)]
    if any(f is None for f in files):
        return
    try:
        a,b = [parse(f.getvalue()) for f in files]
        stats,pending = compare(a,b)
        st.subheader(f"{stats['total']} sentences · {stats['batch']} batch")
        x,y,z = st.columns(3)
        x.metric('Agreement',f"{stats['agreement']:.1%}" if stats['agreement'] is not None else 'Undefined')
        y.metric("Cohen’s kappa",f"{stats['kappa']:.3f}" if stats['kappa'] is not None else 'Undefined')
        z.metric('Third review',len(pending))
        st.caption(f"Agreement uses {stats['binary_pairs']} binary pairs. {stats['disagreements']} disagreements and {stats['uncertain']} uncertain cases need adjudication. Kappa is undefined with no binary pairs or a single shared constant label.")
        st.download_button('Download agreement report',json.dumps(stats,indent=2),
                           stats['batch']+'-agreement.json','application/json')
        c = {}
        if pending:
            st.write('Give the third reader only this blank CSV, the instructions and credits. Ask for a reason for every decision.')
            st.download_button('Download third reader CSV',export(pending),'adjudicate.csv','text/csv')
            third = st.file_uploader('Completed adjudicate.csv',type='csv',key='third'+signature(pending))
            if third is None:
                return
            c = parse(third.getvalue())
        result = finalize(a,b,c)
        st.success(f"Ready to export. {result['unresolved']} unresolved decisions are excluded from binary labels.")
        st.download_button('Download training decisions',json.dumps(result,indent=2),
                           stats['batch']+'-training.json','application/json',type='primary')
    except (ValueError,csv.Error) as exc:
        st.error(str(exc))
