"""Partition by paper before inference. Score every test record, including misses."""
import json
import sys
from pathlib import Path
from .source_data import sources, digest
from .report import evaluate
from futurework import semantic, reranker


def shard(parts, index, total):
    import torch
    torch.set_num_threads(3)
    prior = json.loads(Path('benchmarks/semantic_summary.json').read_text())
    models = json.loads(Path('models.json').read_text())['models']
    assert dict(prior['models'])['all-minilm:latest'] in {m['digest'] for m in models}
    anchors = semantic.embed(list(semantic.ANCHORS))
    output = {}
    for field in ['bio_test','nlp_test']:
        groups = parts[field]
        keys = sorted(groups)[index::total]
        predictions = output[field] = {}
        for start in range(0, len(keys), 80):
            chunk = keys[start:start+80]
            records = [r for k in chunk for _,_,r in groups[k]]
            vectors = semantic.embed([r['text'][:1200] for r in records])
            candidates = {}
            offset = 0
            for k in chunk:
                n = len(groups[k])
                local = semantic.retrieve(records[offset:offset+n], anchors+vectors[offset:offset+n])
                candidates.update({offset+i:v for i,v in local.items()})
                offset += n
            ranked = reranker.rank(records,candidates)
            selected = {i for i,_,yes in ranked if yes}
            offset = 0
            for k in chunk:
                rows = groups[k]
                predictions[k] = {name:[idx for j,(idx,_,_) in enumerate(rows) if j+offset in ids]
                                  for name,ids in [('retrieval',candidates),('reranked',selected)]}
                offset += len(rows)
            print(field,start+len(chunk),len(keys),flush=True)
    Path(f'shard-{index}.json').write_text(json.dumps(output))


def summarize(parts,total):
    prior = json.loads(Path('benchmarks/semantic_summary.json').read_text())
    shards = [json.loads(Path(f'shard-{i}.json').read_text()) for i in range(total)]
    report = {}
    for field,n in [('nlp_test',60),('bio_test',3)]:
        groups = parts[field]
        combined = {k:v for s in shards for k,v in s[field].items()}
        assert combined.keys()==groups.keys() and sum(len(s[field]) for s in shards)==len(groups)
        keys = sorted(groups,key=lambda k:digest('semantic-v1:'+k))
        result = report[field] = {}
        for k,entry in combined.items():
            assert set(entry['reranked']) <= set(entry['retrieval'])
        for prefix,ids in [('',keys),('sample_',keys[:n])]:
            for stage in ['retrieval','reranked']:
                pred = {k:dict(pred=combined[k][stage],unverified=0) for k in ids}
                metrics = evaluate(groups,pred)
                result[prefix+stage] = metrics
                if stage=='retrieval':
                    old = prior[field][prefix+stage]
                    result[prefix+'same_retrieval_counts'] = all(metrics[x]==old[x] for x in ('tp','fp','fn','tn'))
        print('RERANK',field,json.dumps(result),flush=True)
    Path('rerank-results.json').write_text(json.dumps(report,indent=2))


if __name__=='__main__':
    parts,_ = sources()
    if sys.argv[1]=='summary':
        summarize(parts,int(sys.argv[2]))
    else:
        shard(parts,int(sys.argv[1]),int(sys.argv[2]))
