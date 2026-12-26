"""Transparent grouping and conservative later-publication screening."""
from collections import Counter
from datetime import date
import html
import re
from urllib.parse import quote

import requests

STOP = set("""a an and are as at be been being by can could did do does for from had has have
in into is it its may might more must need needs needed new of on or our should that the their
these they this those through to using use used was we were will with would also about across
future work research study studies further direction directions investigation investigate
evaluate evaluation examine explore extend address plan aim intend proposed propose approach
method methods model models system systems performance result results include including
different additional improve test testing validate required possible potential such other
remains open problem challenge question paper papers focus consider conduct larger
data dataset datasets based application analysis""".split())
ALIASES = {"ml": "machine learning", "ai": "artificial intelligence",
           "dl": "deep learning", "rf": "radio frequency", "uav": "drone",
           "uavs": "drone", "real-world": "real world"}
REPORT = re.compile(r"\b(?:evaluated|tested|measured|validated|compared|demonstrated|"
                    r"achieved|observed|showed|outperformed|found|assessed|"
                    r"results (?:show|indicate|demonstrate)|we (?:evaluate|compare|test))\b", re.I)
CAUTION = re.compile(r"\b(?:future|should|could|will|would|might|may|not|never|"
                     r"remains|planned|needs?|without|no|yet|cannot|failed)\b", re.I)


def terms(text):
    words = {}
    for token in re.findall(r"[a-z][a-z0-9]*(?:-[a-z0-9]+)*", text.lower()):
        for w in ALIASES.get(token, token.replace("-", " ")).split():
            if w in STOP or len(w) < 2:
                continue
            stem = w[:-1] if len(w) > 4 and w.endswith("s") and not w.endswith(("ss", "is", "us")) else w
            words.setdefault(stem, w)
    return words


def informative(keys):
    return len(keys) >= 2 and not keys <= {
        "machine", "deep", "learning", "artificial", "intelligence", "real", "world"
    }


def compare(results):
    """Group a passage only if it overlaps every member of the group."""
    groups = []
    for number, result in enumerate(results, 1):
        for item in result["items"]:
            if item["confidence"] == "UNVERIFIED":
                continue
            words = terms(item["quote"])
            keys = set(words)
            source = dict(paper=number, filename=result["paper"], page=item["page"],
                          section=item["section"], quote=item["quote"], confidence=item["confidence"])
            if any(source in g["sources"] for g in groups):
                continue
            best, score = None, 0
            for group in groups:
                if not informative(keys & group["shared"]):
                    continue
                similarity = min(2 * len(keys & old) / (len(keys) + len(old))
                                 for old in group["sets"])
                if similarity >= .55 and similarity > score:
                    best, score = group, similarity
            if best is None:
                best = dict(sources=[], sets=[], shared=keys.copy(), labels={}, counts=Counter())
                groups.append(best)
            best["sources"].append(source)
            best["sets"].append(keys)
            best["shared"] &= keys
            best["counts"].update(words.keys())
            best["labels"].update(words)
    output = []
    for group in groups:
        papers = sorted({s["paper"] for s in group["sources"]})
        ordered = [group["labels"][k] for k, _ in group["counts"].most_common()]
        shared = [group["labels"][k] for k in group["counts"] if k in group["shared"]]
        output.append(dict(papers=papers, sources=group["sources"], shared=shared,
                           query=" ".join(ordered[:7]), recurring=len(papers) > 1))
    return sorted(output, key=lambda g: -len(g["papers"]))


def clean(value):
    return " ".join(html.unescape(re.sub(r"<[^>]*>", " ", value)).split())


def screen(group, records, cutoff, today, excluded=()):
    """Only sentences with reported action and strong term coverage are evidence leads."""
    targets = [set(terms(s["quote"])) for s in group["sources"]]
    anchors = set(terms(" ".join(group["shared"])))
    seen = set(excluded)
    hits = []
    for record in records:
        try:
            parts = record["issued"]["date-parts"][0]
            issued = date(*((parts + [1, 1])[:3]))
            title = clean(record["title"][0])
            doi = record["DOI"].strip().lower()
        except (KeyError, IndexError, TypeError, ValueError, AttributeError):
            continue
        if (not cutoff < issued.year or issued > today or not title or doi in seen
                or not re.fullmatch(r"10\.\d{4,9}/\S+", doi)
                or record.get("type") not in {"journal-article", "proceedings-article", "posted-content"}):
            continue
        seen.add(doi)
        abstract = clean(record.get("abstract") or "")
        overlap = anchors & set(terms(title + " " + abstract))
        if not informative(overlap):
            continue
        evidence = ""
        for sentence in re.split(r"(?<=[.!?])\s+", abstract):
            words = set(terms(sentence))
            if (REPORT.search(sentence) and not CAUTION.search(sentence)
                    and len(words & anchors) >= 2
                    and all(len(words & t) >= .7 * len(t) for t in targets)):
                evidence = sentence
                break
        hits.append(dict(title=title, year=issued.year, doi=doi, type=record["type"],
                         url="https://doi.org/" + quote(doi, safe="/"),
                         matched=sorted(overlap), evidence=evidence,
                         status="Possible follow-up" if evidence else
                         ("Topic match only" if abstract else "Title only")))
    return sorted(hits, key=lambda x: (bool(x["evidence"]), len(x["matched"]), x["year"]), reverse=True)


def search(group, years, query, excluded=()):
    if not all(years.get(i) for i in group["papers"]):
        raise ValueError("Enter every source year for this direction.")
    today = date.today()
    cutoff = max(years[i] for i in group["papers"])
    if not 1000 <= cutoff < today.year or not informative(set(terms(query))):
        raise ValueError("Use a past year and at least two distinct topic terms.")
    params = {"query.bibliographic": query, "rows": 20,
              "filter": f"from-pub-date:{cutoff + 1}-01-01,until-pub-date:{today}",
              "select": "DOI,title,issued,abstract,type"}
    response = requests.get("https://api.crossref.org/works", params=params, timeout=(5, 20),
                            headers={"User-Agent": "FutureWork-Finder/1.0"})
    response.raise_for_status()
    records = response.json()["message"]["items"]
    if not isinstance(records, list):
        raise ValueError("Unexpected Crossref response.")
    if not informative(set(terms(" ".join(group["shared"])))):
        # Edited terms can surface leads but cannot stand in for source evidence.
        hits = screen(dict(group, shared=query.split()), records, cutoff, today, excluded)
        for hit in hits:
            hit.update(evidence="", status="Query match only")
    else:
        hits = screen(group, records, cutoff, today, excluded)
    return dict(provider="Crossref", query=query, after=cutoff, searched=str(today),
                retrieved=len(records), hits=hits,
                assessment="Possible follow-up found" if any(h["evidence"] for h in hits)
                else "Inconclusive")


def markdown(report):
    lines = ["# Research gap review", "", "A limited search cannot establish novelty or closure."]
    for i, g in enumerate(report["groups"], 1):
        lines += ["", f"## {i}. {g['query'] or 'Unspecified direction'}", "",
                  f"Distinct papers: {len(g['papers'])}"]
        for s in g["sources"]:
            year = report["years"].get(s["paper"]) or "year unknown"
            lines += ["", f"P{s['paper']} · {s['filename']} ({year}), {s['section']}, p. {s['page']}",
                      "", "> " + s["quote"]]
        result = g.get("search")
        if not result:
            lines += ["", "Not searched."]
            continue
        lines += ["", f"Crossref · {result['searched']} · after {result['after']} · "
                  f"{result['retrieved']} records retrieved · {result['assessment']}",
                  "", "Search terms — " + result["query"]]
        for hit in result["hits"]:
            lines += ["", f"- {hit['status']} · {hit['title']} ({hit['year']}) · {hit['url']}"]
            if hit["evidence"]:
                lines += ["", "> " + hit["evidence"]]
        lines += ["", "Reviewer decision — " + g.get("decision", "Pending"), g.get("notes", "")]
    return "\n".join(lines) + "\n"
