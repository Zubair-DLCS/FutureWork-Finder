"""Fetch the adjudicated Ignorance corpus, pinned by commit and Git blob."""
import hashlib
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import requests

REPO = 'UCDenver-ccp/Ignorance-Question-Work'
REV = 'f3b6b7f6da9836f89ba16219bbe60551ac96bcad'
ROOT = '0_Gold_Standard_Annotation/'
CACHE = Path('ignorance')


def fetch(item):
    target = CACHE / Path(item['path']).name
    for attempt in range(7):
        try:
            if target.exists():
                data = target.read_bytes()
            else:
                response = requests.get(f"https://raw.githubusercontent.com/{REPO}/{REV}/{item['path']}", timeout=60)
                response.raise_for_status()
                data = response.content
            if hashlib.sha1(f'blob {len(data)}\0'.encode()+data).hexdigest() != item['sha']:
                raise ValueError(target)
            target.write_bytes(data)
            return
        except requests.RequestException:
            if attempt == 6:
                raise
            time.sleep(min(30, 2**attempt))


def download():
    import json
    CACHE.mkdir(exist_ok=True)
    files = json.loads(Path(__file__).with_name('ignorance_manifest.json').read_text())
    with ThreadPoolExecutor(2) as pool:
        list(pool.map(fetch, files))


def biomedical():
    """Map explicit cue offsets to the sentence containing the first span."""
    import xml.etree.ElementTree as ET
    import re
    download()
    ontology = ET.parse(CACHE/'Ontology_Of_Ignorance.owl')
    future = {'future_work'}
    for child, parent in ontology.findall('.//{*}SubClassOf'):
        if parent.get('IRI') == '#future_work':
            future.add(child.get('IRI')[1:].lower())
    groups = {}
    idx = 0
    for path in sorted(CACHE.glob('PMC*.txt')):
        key = path.name.split('.')[0]
        doc = ET.parse(next(CACHE.glob(key+'.*xml')))
        text = path.read_text(encoding='utf8')
        offsets = set()
        for a in doc.iter('annotation'):
            s = a.find('span')
            if s is None or a.find('class').get('id').lower() not in future:
                continue
            start = int(s.get('start'))
            if text[start:int(s.get('end'))] != s.text:
                raise ValueError(f'Offset mismatch in {key}')
            offsets.add(start)
        rows = []
        start = 0
        breaks = re.finditer(r'\n+|(?<=[.!?])[ \t]+(?=[A-Z0-9])', text)
        for end in [b.end() for b in breaks]+[len(text)]:
            sentence = text[start:end].strip()
            hits = {k for k in offsets if start <= k < end}
            if sentence:
                rows.append((idx, int(bool(hits)), dict(text=sentence, page=1, section='Article')))
                idx += 1
                offsets -= hits
            start = end
        if offsets:
            raise ValueError('Missing annotated cue')
        groups[key] = rows
    assert len(groups) == 60
    return groups


if __name__ == '__main__':
    data = biomedical()
    print(len(data), sum(map(len, data.values())), sum(y for v in data.values() for _,y,_ in v))
