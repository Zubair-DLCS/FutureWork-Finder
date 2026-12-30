"""Pool disjoint NLP shard counts from the GitHub evaluation job logs."""
import json
import sys


def pool(lines):
    parts = {}
    for line in lines:
        if 'SHARD ' not in line:
            continue
        key, raw = line.split('SHARD ',1)[1].strip().split(' ',1)
        if key in parts or key not in '0 1 2 3 4 5 6 7'.split():
            raise ValueError('Unexpected or repeated shard')
        parts[key] = json.loads(raw)
    if len(parts)!=8:
        raise ValueError('Missing shard')
    counts = {k:sum(p[k] for p in parts.values()) for k in ('tp','fp','fn','tn')}
    tp,fp,fn,tn = counts.values()
    if tp+fn!=2469 or tp+fp+fn+tn!=23205:
        raise ValueError('Unexpected NLP benchmark size')
    return dict(n=23205,**counts,precision=round(100*tp/(tp+fp),2) if tp+fp else None,
                recall=round(100*tp/(tp+fn),2),f1=round(200*tp/(2*tp+fp+fn),2))


if __name__=='__main__':
    print(json.dumps(pool(sys.stdin)))
