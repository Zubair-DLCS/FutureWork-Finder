"""Read a PDF into (section, page, sentence) records."""
import re
import pymupdf

HEADING = re.compile(
    r"^(?:(?:\d+(?:\.\d+)*|[IVX]+|[A-H])[.)]?\s+)?"
    r"((?:abstract|introduction|related work|method\w*|experiments?|results|discussion|"
    r"limitations?|conclusions?|future|open (?:issues|challenges|problems|research)|"
    r"research (?:gaps|directions|agenda)|challenges|references|bibliography|"
    r"acknowledg\w+|appendix)\b[^.?!]{0,70})$", re.I)


def read_paper(path):
    records, section, buffer, page_no = [], "Front matter", [], 1

    def flush():
        text = re.sub(r"(\w)-\n(?=[a-z])", r"\1", "\n".join(buffer))
        text = " ".join(text.split())
        for s in re.split(r"(?<!et al\.)(?<!e\.g\.)(?<!i\.e\.)(?<=[.?!])\s+(?=[A-Z(\[])", text):
            if s:
                records.append({"section": section, "page": page_no, "text": s})
        buffer.clear()

    with pymupdf.open(path) as doc:
        for number, page in enumerate(doc, 1):
            for line in page.get_text().splitlines():
                line = line.strip()
                match = HEADING.match(line)
                if match and line[0] in "0123456789ABCDEFGHIVXLOR":
                    flush()
                    section = match.group(1).strip()
                    if re.match(r"references|bibliography", section, re.I):
                        section = "References"
                elif line and not line.isdigit():
                    buffer.append(line)
            flush()  # keeps page numbers accurate
            page_no = number + 1

    # Appendices after the references are kept; the reference list is not.
    return [r for r in records if r["section"] != "References"]
