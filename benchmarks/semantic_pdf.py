"""Check real PDF provenance without redistributing paper text."""
from pathlib import Path
import json
import re
import tempfile
import pymupdf
import requests
from .fws import corpus
from .report import norm
from futurework.pipeline import analyze
from futurework.reader import read_paper


def audit(path,rows,mode="semantic"):
    result=analyze([path],mode)[0]
    if result['error']:
        raise RuntimeError(result['error'])
    domain = mode.startswith('domain-')
    records=read_paper(path,paragraphs=not domain)
    fields=('section','page') if domain else ('section','page','paragraph')
    if domain:
        combined=result['items']+result['review_queue']
        assert sorted(r['source_index'] for r in combined)==list(range(len(records)))
        for row in result['review_queue']:
            assert all(row[k]==records[row['source_index']][k] for k in ('text','section','page'))
    with pymupdf.open(path) as doc:
        pages=[norm(p.get_text()) for p in doc]
    quotes=set()
    matched=0
    for item in result['items']:
        original=records[item['source_index']]
        assert item['quote']==original['text']==item['direction']
        assert all(item[k]==original[k] for k in fields)
        s=norm(item['quote'])
        quotes.add(s)
        matched+=int(bool(s) and s in pages[item['page']-1])
    labels={norm(r['text']) for _,_,r in rows}
    parsed={norm(r['text']) for r in records}
    return dict(sentences=len(records),verified_items=len(result['items']),
                page_matches=matched,review_queue=len(result['review_queue']),
                labeled=len(rows),parsed_rows=sum(norm(r['text']) in parsed for _,_,r in rows),
                positives=sum(y for _,y,_ in rows),
                detected=sum(y for _,y,r in rows if norm(r['text']) in quotes),
                outside_labels=len(quotes-labels))


if __name__=='__main__':
    import argparse
    parser=argparse.ArgumentParser()
    parser.add_argument('--mode',choices=['semantic','rerank','domain-nlp'],default='semantic')
    mode=parser.parse_args().mode
    groups=corpus('fws.csv')
    ids=[k for k in groups if re.fullmatch(r'p[0-9]{2}-[0-9]{4}',k)][:5]
    assert len(ids)==5
    results={}
    with tempfile.TemporaryDirectory() as folder:
        for k in ids:
            path=Path(folder)/(k.upper()+'.pdf')
            resp=requests.get('https://aclanthology.org/'+path.name,timeout=60)
            resp.raise_for_status()
            assert resp.content.startswith(b'%PDF')
            path.write_bytes(resp.content)
            results[k]=audit(path,groups[k],mode)
            print('PDF-AUDIT',k,json.dumps(results[k]),flush=True)
            Path(mode+'-pdf.json').write_text(json.dumps(results,indent=2))
