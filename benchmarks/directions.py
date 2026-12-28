"""Lahav et al. direction labels, kept distinct from challenge labels."""
import hashlib
import io
import re
from .source_data import canonical, sources, summarize

URL = ('https://huggingface.co/datasets/DanL/scientific-challenges-and-directions-dataset/'
       'resolve/4ed6a771c6c5b38cb2c4e84b11fc04646d0818fb/data/')
DIGESTS = {"test":"4c216cfed1a95b7f80bea051d25721a0e4af9739ed7a35c4eb688c18b62e0495","dev":"3dccf67868caa223e6021c238a22ad4dd5cdb998c85cf75f757f3fe2753c1e54","train":"e2fff5db8e641f4f8e6f3dcc4e446eba242a5e3f2d54ebfd69f82e3ffcfbb76e"}
COUNTS = {'test': (1459,332), 'dev': (284,65), 'train': (1151,261)}


def fetch(split):
    import pyarrow.parquet as pq
    import requests
    from requests.adapters import HTTPAdapter
    from urllib3.util.retry import Retry
    session = requests.Session()
    session.mount('https://', HTTPAdapter(max_retries=Retry(
        total=4, backoff_factor=2, status_forcelist=[429,500,502,503,504])))
    response = session.get(URL+split+'-00000-of-00001.parquet', timeout=90)
    response.raise_for_status()
    raw = response.content
    if hashlib.sha256(raw).hexdigest() != DIGESTS[split]:
        raise ValueError('Unexpected direction file')
    rows = pq.read_table(io.BytesIO(raw)).to_pylist()
    print(split, hashlib.sha256(raw).hexdigest(), len(rows), list(rows[0]),
          sum(r['label'][1] for r in rows), flush=True)
    return rows


def paper_id(k):
    match = re.search(r'PMC[0-9]+', k.upper())
    return match[0] if match else k


def extend(data, loader=fetch):
    papers = {paper_id(k) for groups in data.values() for k in groups}
    seen = {canonical(r['text']) for groups in data.values()
            for rows in groups.values() for _, _, r in rows}
    for split, counts in COUNTS.items():
        rows = loader(split)
        if (len(rows), sum(r['label'][1] for r in rows)) != counts:
            raise ValueError('Unexpected source counts')
        groups = {}
        for i, row in enumerate(rows):
            key, number = row['id'].rsplit('_', 1)
            if not key or not number or row['label'][1] not in (0, 1):
                raise ValueError('Invalid direction record')
            text = ' '.join(row['text'].split())
            norm = canonical(text)
            if paper_id(key) in papers or not norm or norm in seen:
                continue
            groups.setdefault(key, []).append((i, int(row['label'][1]),
                                               dict(text=text, page=1, section='Article')))
        papers.update(map(paper_id, groups))
        seen.update(canonical(r['text']) for rs in groups.values() for _, _, r in rs)
        data['cord_'+split] = groups
    return data


def clean(groups):
    labels = {}
    for rows in groups.values():
        for _, y, r in rows:
            labels.setdefault(canonical(r['text']), set()).add(y)
    result = {}
    for k, rows in groups.items():
        for i, y, r in rows:
            if labels.pop(canonical(r['text']), None) == {y}:
                result.setdefault(k, []).append((i, y, r))
    return result


def build():
    data = extend(sources()[0])
    for d in ['bio', 'nlp', 'cord']:
        data[d+'_train'] = clean(data[d+'_train'])
    print(summarize(data), flush=True)
    return data


if __name__ == '__main__':
    build()
