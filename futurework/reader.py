"""Read searchable PDF text with page-level evidence and section boundaries."""
import re
import unicodedata
import pymupdf

HEADING = re.compile(
    r"^(?:(?:\d+(?:\.\d+)*|[IVX]+|[A-H])[.)]?\s+)?"
    r"((?:abstract|introduction|related work|method\w*|experiments?|results|discussion|"
    r"limitations?|conclusions?|future (?:works?|directions?|research|studies|perspectives?)|"
    r"outlook|summary|perspectives?|concluding remarks|broader impact|ethic\w*|"
    r"open (?:issues|challenges|problems|research)|research (?:gaps|directions|agenda)|"
    r"challenges|references|bibliography|acknowledg\w+|appendi(?:x|ces))\b[^.?!]{0,70})[:.]?$", re.I)
BOUNDARY = re.compile(r'(?<!et al\.)(?<!e\.g\.)(?<!i\.e\.)(?<!Fig\.)(?<!Eq\.)(?<!Dr\.)(?<!Prof\.)(?<!Mrs\.)(?<!Mr\.)(?<!Ms\.)(?<!Figs\.)(?<!Eqs\.)(?<!vs\.)(?<!No\.)(?<!Sec\.)(?<=[.?!])\s+(?=\d+ (?:trials|participants|patients|papers|samples|studies)\b|[A-Z(\["“•])')


def running_lines(doc):
    """Find short identical first or last lines on at least three pages."""
    from collections import Counter
    counts = Counter()
    if len(doc) >= 3:
        for page in doc:
            lines = [line.strip() for line in page.get_text().splitlines() if line.strip()]
            counts.update(set(lines[:1]+lines[-1:]))
    return {t for t,n in counts.items() if n>=3 and n*2>=len(doc) and len(t)<100
            and not HEADING.fullmatch(t) and not t.endswith(('.', '?', '!'))}


def read_paper(path, *, paragraphs=False):
    records, section, buffer = [], "Front matter", []
    in_references = in_appendix = False

    block_id = 0

    def flush():
        text = re.sub(r"(\w)-\n(?=[a-z])", r"\1", "\n".join(buffer))
        for s in BOUNDARY.split(" ".join(text.split())):
            if s:
                records.append({"section": section, "page": number, "text": s})
                if paragraphs:
                    records[-1]['paragraph'] = block_id
        buffer.clear()

    with pymupdf.open(path) as doc:
        repeated = running_lines(doc)
        for number, page in enumerate(doc, 1):
            previous = ""
            def lines():
                nonlocal block_id
                if not paragraphs:
                    yield from page.get_text().splitlines()
                    return
                for block in page.get_text('blocks',sort=True):
                    if block[6]!=0:
                        continue
                    block_id += 1
                    yield from block[4].splitlines()
                    flush()
            page_lines = [t.strip() for t in page.get_text().splitlines() if t.strip()] if repeated else []
            margins = set(page_lines[:1]+page_lines[-1:]) & repeated
            for raw in lines():
                if raw.strip() in margins:
                    continue
                before, previous = previous, raw.strip()
                line = unicodedata.normalize("NFKC", raw).replace("\u00ad", "").strip()
                match = HEADING.fullmatch(line)
                if match:
                    title = match.group(1).strip().rstrip(":")
                    numbered = line != match.group(1) and line[0].isdigit() or bool(re.fullmatch(r"\d+(?:\.\d+)*", before))
                    if re.match("references|bibliography", title, re.I) and not re.fullmatch(
                            r"(?:references|bibliography)(?: and notes)?", title, re.I):
                        match = None
                    elif re.match("conclusion|future |limitation|summary|discussion", title, re.I):
                        if not re.fullmatch(r"(?:conclusions?|limitations?|future (?:works?|directions?|research|studies|perspectives?)|summary|discussion)(?:[, :&]+(?:and |& )?(?:conclusions?|future (?:works?|research|directions?|studies)|limitations?|discussion|outlook|analysis|perspectives?|implications|recommendations?|broader impacts?))*", title, re.I):
                            match = None
                        elif (not numbered and before and not before.endswith((".", "?", "!", ":"))
                              and title.lower() in ("conclusion", "conclusions") and len(before.split()) < 4):
                            match = None
                    elif not numbered and (title[0].islower() and not title.islower() or title.endswith("-") or len(title.split()) > 6):
                        match = None
                if (match and (not line.endswith(".") or (line[0].isupper() and len(line.split()) <= 3))
                        and not re.search(r"\b(?:will|should|could|may|would|can|is|are|we|includes?|involves?)\b", line, re.I)):
                    next_section = match.group(1).strip().rstrip(":")
                    if in_references and not re.fullmatch(r"appendi(?:x|ces)(?: [A-Z])?", next_section, re.I):
                        continue
                    flush()
                    if in_references:
                        in_appendix = True
                    section = ("Appendix / " if in_appendix else "") + next_section
                    in_references = bool(re.match(r"references|bibliography", next_section, re.I))
                elif line and not line.isdigit() and not in_references:
                    if line.startswith(("•", "▪")):
                        flush()
                    buffer.append(line)
            flush()
    return records
