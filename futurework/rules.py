"""Offline extractor: future-work sections plus cue phrases. No model needed."""
import re

SECTION = re.compile(r"^(?:future (?:work|research|studies|directions?|perspectives?|investigations?)|open (issues|challenges|problems|research)|research (gaps|directions|agenda))\b", re.I)
STRONG = re.compile(
    r"future (work|research|stud(y|ies)|directions?|investigations?|efforts?)|"
    r"in (the )?future\b|we (plan|intend|aim|hope) to (\w+ )?(explore|extend|investigate|study|evaluate|address|improve|develop)|"
    r"(remains?|left) (an? )?(open|for future)|open (question|problem|challenge)|"
    r"(further|more) (research|work|stud(y|ies)|investigation) (is|are|will be)? ?(needed|required|warranted)|"
    r"(could|should|may|might) be (further )?(explored|investigated|extended|examined)|"
    r"(worth|warrants?) (exploring|investigating|investigation)", re.I)


def extract(records):
    found = []
    for r in records:
        in_section = bool(SECTION.search(r["section"]))
        cue = bool(STRONG.search(r["text"]))
        if (in_section or cue) and len(r["text"].split()) >= 5:
            found.append({
                "direction": r["text"], "quote": r["text"],
                "section": r["section"], "page": r["page"],
                "confidence": "high" if cue else "medium",
            })
    return found
