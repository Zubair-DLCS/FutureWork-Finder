"""Full retrieval audit and fixed paper sample for generative verification."""
import json
from pathlib import Path
from .source_data import sources,digest
from .report import evaluate
from futurework import semantic as engine


def audit(groups,n):
    keys=sorted(groups,key=lambda k:digest('semantic-v1:'+k))
    vectors=engine.embed(list(engine.ANCHORS))
    candidate,verified={},{}
    for start in range(0,len(keys),100):
        chunk=keys[start:start+100]
        docs=[[r for _,_,r in groups[k]] for k in chunk]
        encoded=iter(engine.embed([r['text'][:1200] for doc in docs for r in doc]))
        for k,doc in zip(chunk,docs):
            ids=engine.retrieve(doc,vectors+[next(encoded) for _ in doc])
            def pred(indexes):
                return dict(pred=[groups[k][i][0] for i in indexes],unverified=0)
            candidate[k]=pred(ids)
            if k in keys[:n]:
                verified[k]=pred(engine.verify(doc,ids))
    return dict(retrieval=evaluate(groups,candidate),
                sample_retrieval=evaluate(groups,{k:candidate[k] for k in verified}),
                sample_verified=evaluate(groups,verified))


if __name__=='__main__':
    import pymupdf
    import tempfile
    from futurework.pipeline import analyze
    with tempfile.TemporaryDirectory() as folder:
        path=Path(folder)/'example.pdf'
        with pymupdf.open() as doc:
            page=doc.new_page()
            page.insert_text((50,60),'Discussion')
            page.insert_text((50,100),'Our evaluation used English texts. We will test the method on Arabic texts.')
            doc.save(path)
        paper=analyze([path],'semantic')[0]
        if paper['error']:
            raise RuntimeError(paper['error'])
        print('PDF smoke test',paper,flush=True)
    parts,_=sources()
    result={}
    for name,n in [('bio_test',3),('nlp_test',60)]:
        result[name]=audit(parts[name],n)
        print(name,json.dumps(result[name]),flush=True)
        Path('semantic-results.json').write_text(json.dumps(result,indent=2))
