"""Show which stage lost each gold positive, separately from screening metrics."""
from collections import Counter
import json
import sys
from .fws import corpus, score
from .paired_live import heldout
from futurework import hybrid


def diagnose(data):
    counts = Counter()
    for rows in data.values():
        selected = set(score(rows,hybrid)["pred"])
        gold = {i for i,y,_ in rows if y}
        if selected & gold:
            counts["ids_with_correct_selection"] += 1
        previous = None
        for i,y,r in rows:
            raw, candidate, confident = hybrid.classify(
                r, previous is not None and previous[0] == r["section"] and previous[1] >= .6)
            previous = (r["section"], raw)
            if y:
                counts["gold"] += 1
                if not candidate:
                    counts["missed_before_review"] += 1
                elif i not in selected:
                    counts["missed_after_filter"] += 1
            if candidate:
                counts["candidates"] += 1
                if y:
                    counts["candidate_tp"] += 1
            if confident and candidate:
                counts["direct"] += 1
                if y:
                    counts["direct_tp"] += 1
    return counts


if __name__ == "__main__":
    data = corpus(sys.argv[1])
    result = diagnose(heldout(data))
    result["training_sentences"] = sum(len(v) for v in list(data.values())[2800:])
    print(json.dumps(result,indent=2))
