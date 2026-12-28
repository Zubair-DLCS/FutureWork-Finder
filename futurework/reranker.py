"""Rank semantic candidates with the project's supervised SciBERT adapter."""
import math
from . import scibert, semantic


def rank(records, candidates):
    if not candidates:
        return []
    ids = sorted(candidates)
    scores, cutoff = scibert.scores([records[i] for i in ids])
    if not 0 <= cutoff <= 1 or not all(0 <= s <= 1 and math.isfinite(s) for s in scores):
        raise ValueError('Invalid SciBERT scores or threshold')
    pairs = sorted(zip(ids, scores, strict=True), key=lambda pair: (-pair[1], pair[0]))
    return [(i, score, score >= cutoff) for i, score in pairs]


def extract(records, review_queue=None):
    if not records:
        return []
    vectors = semantic.embed([*semantic.ANCHORS, *(r['text'][:1200] for r in records)])
    candidates = semantic.retrieve(records, vectors)
    items = []
    for i, score, selected in rank(records, candidates):
        record = records[i]
        info = dict(source_index=i, score=score, **candidates[i])
        if selected:
            items.append(dict(direction=record['text'], quote=record['text'],
                              section=record['section'], page=record['page'],
                              paragraph=record.get('paragraph'),
                              confidence='SciBERT reranked', **info))
        elif review_queue is not None:
            review_queue.append(dict(**record, **info))
    return items
