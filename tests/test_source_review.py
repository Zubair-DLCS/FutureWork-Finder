import csv
import json
import tempfile
import unittest
from pathlib import Path
from benchmarks.reviewed_training import verified
from benchmarks.source_data import build, canonical
from benchmarks.blind_review import sample, compare, resolve, run, read


def rows(text):
    return [(0,0,dict(text=text)),(1,1,dict(text=text+' newer'))]


class SourceTests(unittest.TestCase):
    def setUp(self):
        self.parts = dict(nlp_test={'p':rows('=test')},bio_train={'m':rows('biology')})
        self.items = sample(self.parts,0)

    def test_paper_overlap(self):
        fws = {'p1':rows('A sentence.'),'n2':rows('A Sentence!'),'d1':rows('Methods')}
        parts,excluded = build(fws,{})
        self.assertEqual(excluded['nlp_dev']['papers'],['n2'])
        self.assertEqual(list(parts['nlp_dev']),['d1'])
        self.assertFalse(parts['nlp_train'])
        self.assertEqual(canonical('Å １２'),canonical('å12'))

    def test_review(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)/'blind'
            run('prepare',folder,self.items)
            a,b = folder/'A.csv',folder/'B.csv'
            self.assertRaises(ValueError,read,a,self.items)
            def answer(path, labels):
                with path.open(encoding='utf-8-sig',newline='') as f:
                    data = list(csv.reader(f))
                self.assertEqual(data[0],['id','sentence','label','reason'])
                for row in data[1:]:
                    self.assertTrue(row[1].startswith('Text | '))
                    row[2:] = [labels[row[0]],'reason']
                with path.open('w',newline='',encoding='utf-8-sig') as f:
                    csv.writer(f).writerows(data)
            ids = list(self.items)
            answer(a,dict(zip(ids,'01U1')))
            answer(b,dict(zip(ids,'11U1')))
            run('compare',folder,self.items)
            self.assertRaises(ValueError,run,'finish',folder,self.items)
            answer(folder/'adjudicate.csv',{ids[0]:'0',ids[2]:'1'})
            run('finish',folder,self.items)
            result = json.loads((folder/'reviewed.json').read_text())
            self.assertEqual([r['label'] for r in result['rows']],[0,1,1,1])
            self.assertNotIn('=test',str(result))
            self.assertEqual(result['agreement']['bio']['uncertain'],1)
            self.assertEqual(verified(folder,self.items)['nlp_test']['p'][0][1],0)
            result['rows'][0]['label'] = 1
            (folder/'reviewed.json').write_text(json.dumps(result))
            self.assertRaises(ValueError,verified,folder,self.items)
            a.write_text(a.read_text().replace('=test','changed'))
            self.assertRaises(ValueError,read,a,self.items)
            self.assertRaises(FileExistsError,run,'prepare',folder,self.items)

    def test_unresolved(self):
        a = dict.fromkeys(self.items,'U')
        pending,stats = compare(self.items,a,a)
        self.assertEqual(pending,self.items)
        self.assertIsNone(stats['nlp']['kappa'])
        self.assertRaises(ValueError,resolve,self.items,a,a,{})
