"""Build a frozen, initially unlabeled cross-field review packet."""
import argparse
import json
from pathlib import Path
import re
import time
import xml.etree.ElementTree as ET
from functools import lru_cache
from .source_data import canonical, digest
from .blind_review import export
BOUNDARY = re.compile(r'(?<!et al\.)(?<!e\.g\.)(?<!i\.e\.)(?<!Fig\.)(?<!Eq\.)(?<!Dr\.)(?<=[.?!])\s+(?=[A-Z(\["“•])')

API = 'https://www.ebi.ac.uk/europepmc/webservices/rest/'
TOPICS = {'education':'education','ecology':'biodiversity',
          'computing':'machine learning','energy':'renewable energy'}
SPLITS = ['train']*6 + ['dev']*2 + ['test']*4
FROZEN = Path(__file__).with_name('fresh_manifest.json')


@lru_cache(maxsize=1)
def session():
    import requests
    from requests.adapters import HTTPAdapter
    from urllib3.util.retry import Retry
    client = requests.Session()
    client.mount('https://',HTTPAdapter(max_retries=Retry(total=3,backoff_factor=1,
              status_forcelist=[429,500,502,503,504])))
    return client


def get(path, **params):
    time.sleep(.25)
    response = session().get(API+path,params=params,timeout=35)
    response.raise_for_status()
    return response


def candidates(topic):
    q = f'TITLE:"{topic}" AND OPEN_ACCESS:Y AND FIRST_PDATE:[2025-01-01 TO 2025-12-31] AND LICENSE:"cc by"'
    hits = get('search',query=q,format='json',pageSize=300).json()['resultList']['result']
    ids = {r['pmcid'] for r in hits if r.get('pmcid') and r.get('doi')
           and not re.search(r'correction|retract|editorial|protocol|erratum',r['title'],re.I)}
    print('Candidates',topic,len(ids),flush=True)
    return sorted(ids,key=lambda k:digest('fresh-v1/'+k))


def article_xml(k):
    if not re.fullmatch(r'PMC[0-9]+',k):
        raise ValueError('Invalid PMC identifier')
    base = 'https://pmc-oa-opendata.s3.amazonaws.com/'
    response = session().get(base,params={'list-type':2,'prefix':k+'.'},timeout=12)
    response.raise_for_status()
    keys = [e.text for e in ET.fromstring(response.content).findall('.//{*}Key')
            if e.text.endswith('.xml')]
    if not keys:
        return None
    key = max(keys,key=lambda v:int(v.split('.')[1].split('/')[0]))
    result = session().get(base+key,timeout=15)
    result.raise_for_status()
    return result.content


def words(element):
    return ' '.join(''.join(element.itertext()).split()) if element is not None else ''


def parse(xml):
    article = ET.fromstring(xml)
    if article.get('article-type') != 'research-article':
        return
    meta = article.find('./front/article-meta')
    if meta is None:
        return
    license_node = meta.find('permissions/license')
    if license_node is None:
        return
    urls = [e.get('{http://www.w3.org/1999/xlink}href','') for e in license_node.iter()]
    urls.extend(words(license_node).split())
    if not any(re.fullmatch(r'https?://creativecommons.org/licenses/by/4\.0/?',u.rstrip('.,;)'))
               for u in urls):
        return
    url = 'https://creativecommons.org/licenses/by/4.0/'
    doi = words(meta.find("article-id[@pub-id-type='doi']")).lower()
    authors = [words(a.find('given-names'))+' '+words(a.find('surname'))
               for a in meta.findall(".//contrib[@contrib-type='author']/name")]
    title = words(meta.find('title-group/article-title'))
    if not doi or not authors or not title:
        return
    sentences = []
    for section in article.findall('./body//sec'):
        heading = words(section.find('title'))
        if not re.search(r'\b(conclusions?|discussion|limitations?|future (work|research|directions?|studies))\b',heading,re.I):
            continue
        for p in section.findall('p'):
            for text in BOUNDARY.split(words(p)):
                if 5 <= len(text.split()) <= 100 and len(text)<1200:
                    sentences.append((heading,text))
    return dict(title=title,doi=doi,authors=authors,license=url,
                copyright=words(meta.find('permissions/copyright-statement'))),sentences


def build(folder,discover=False):
    import requests
    from .directions import build as historical, paper_id
    data = historical()
    papers = {paper_id(k) for gs in data.values() for k in gs}
    seen = {canonical(r['text']) for gs in data.values() for rows in gs.values() for _,_,r in rows}
    manifest, items, credits, dois = {}, {}, {}, set()
    fixed = {} if discover else json.loads(FROZEN.read_text())
    for domain,topic in TOPICS.items():
        keys = candidates(topic) if discover else list(fixed[domain])
        chosen = manifest[domain] = {}
        for position,k in enumerate(keys[:60]):
            if k in papers:
                continue
            try:
                xml = article_xml(k)
                if not xml:
                    print(k, 'unavailable',flush=True)
                    continue
                parsed = parse(xml)
                if position<3:
                    root = ET.fromstring(xml)
                    print(k,root.get('article-type'),[n.attrib for n in root.findall('./front/article-meta/permissions/license//*')],len(parsed[1]) if parsed else None,flush=True)
            except (requests.RequestException,ET.ParseError) as error:
                print(k,str(error)[:180],flush=True)
                if discover:
                    continue
                raise
            if not parsed:
                continue
            info, rows = parsed
            if info['doi'] in dois:
                continue
            unique = {}
            for heading,text in rows:
                norm = canonical(text)
                if norm and norm not in seen:
                    unique.setdefault(norm,(heading,text))
            if len(unique)<5:
                continue
            split = SPLITS[len(chosen)]
            signature = digest(json.dumps(list(unique.values()),ensure_ascii=False))
            chosen[k] = dict(split=split,sha256=signature,n=len(unique))
            print('ACCEPT',domain,k,len(unique),flush=True)
            credits[k] = info
            papers.add(k)
            dois.add(info['doi'])
            seen.update(unique)
            for i,(heading,text) in enumerate(unique.values()):
                uid = digest(json.dumps([domain,k,i,text]))
                items[uid] = (domain+'_'+split,k,i,dict(text=text,section=heading))
            if len(chosen)==len(SPLITS):
                break
        print('FIELD',domain,len(chosen),sum(o['n'] for o in chosen.values()),flush=True)
        if len(chosen)!=len(SPLITS):
            raise ValueError('Insufficient eligible papers in '+domain)
    if not discover and manifest!=fixed:
        raise ValueError('Source drift, refusing to change the packet')
    folder.mkdir(exist_ok=False)
    for name,obj in [('manifest',manifest),('credits',credits),('items',items)]:
        (folder/(name+'.json')).write_text(json.dumps(obj,indent=2),encoding='utf8')
    for role in ('A','B'):
        export(folder/(role+'.csv'),items,role)
    print('MANIFEST',json.dumps(manifest,separators=(',',':')))


if __name__=='__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--discover',action='store_true')
    args = parser.parse_args()
    build(Path('fresh-private'),args.discover)
