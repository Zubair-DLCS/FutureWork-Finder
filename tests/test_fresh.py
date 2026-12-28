import csv
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from benchmarks.fresh_finish import check, digest, run
from benchmarks.fresh_review import parse


class ReviewTests(unittest.TestCase):
    def test_license_and_sections(self):
        xml = """<article article-type="research-article" xmlns:xlink="http://www.w3.org/1999/xlink">
        <front><article-meta><permissions><license xlink:href="https://creativecommons.org/licenses/by/4.0/"/></permissions>
        <article-id pub-id-type="doi">10.1/test</article-id><title-group><article-title>Example</article-title></title-group>
        <contrib-group><contrib contrib-type="author"><name><surname>Test</surname></name></contrib></contrib-group>
        </article-meta></front><body><sec><title>Discussion</title><p>We plan to test this in winter.</p></sec>
        <sec><title>Methods</title><p>This study recruited twenty adult participants.</p></sec></body></article>"""
        self.assertEqual(len(parse(xml)[1]),1)
        self.assertIsNone(parse(xml.replace('by/','by-nc/')))

    def test_review(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            items = {}
            rows = [('Discussion',x) for x in ('One','Two','Three')]
            for i,(section,text) in enumerate(rows):
                uid = digest(json.dumps(['energy','P',i,text]))
                items[uid] = ('energy_test','P',i,dict(text=text,section=section))
            manifest = {'energy':{'P':dict(n=3,split='test',sha256=digest(json.dumps(rows)))}}
            for k,obj in [('items',items),('manifest',manifest)]:
                (root/(k+'.json')).write_text(json.dumps(obj))
            for role,labels in [('A','10U'),('B','11U')]:
                with (root/(role+'.csv')).open('w',newline='') as f:
                    w = csv.writer(f)
                    w.writerow(['id','sentence','label','reason'])
                    for uid,y in zip(items,labels):
                        w.writerow([uid,'Text | '+items[uid][-1]['text'],y,'example'])
            run(root,'compare')
            self.assertRaises(ValueError,run,root,'finish')
            path = root/'adjudicate.csv'
            with path.open(encoding='utf-8-sig') as f:
                data = list(csv.reader(f))
            for row in data[1:]:
                row[3] = 'test decision'
                row[2] = 'U' if row[1].endswith('Three') else '0'
            with path.open('w',newline='') as f:
                csv.writer(f).writerows(data)
            run(root,'finish')
            result = json.loads((root/'reviewed.json').read_text())
            self.assertEqual([r['label'] for r in result['rows']],[1,0,None])
            self.assertEqual(result['agreement']['energy']['pending'],2)
            manifest['energy']['P']['split']='train'
            self.assertRaises(ValueError,check,items,manifest)
