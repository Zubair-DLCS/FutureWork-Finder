import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
from benchmarks.assist import annotate, priority, decisions, training, digest, canonical


class TestAssist(unittest.TestCase):
    def test_out_of_fold(self):
        def check(train,query):
            self.assertFalse(set(a[0] for a in train)&set(a[0] for a in query))
            self.assertFalse({canonical(a[-1]['text']) for a in train}&{canonical(a[-1]['text']) for a in query})
            return [.6]*len(query)
        groups = {str(k):[(k,0,dict(text=str(k%21)))] for k in range(80)}
        with patch('benchmarks.assist.score',side_effect=check):
            rows = annotate(groups,'bio')
        self.assertEqual(len(rows),80)
        self.assertEqual(len(priority(rows)),20)
        self.assertEqual(len(set(r['uid'] for r in rows)),80)

    def test_exclude_and_verify(self):
        rows = [dict(uid='a'*64,review='conflict',domain='bio',paper='p',row=0,source=0,proposal=1),
                dict(uid='b'*64,review=None,domain='bio',paper='p',row=1,source=1,proposal=0)]
        data = {'bio_train':{'p':[(0,0,dict(text='New experiment')),(1,1,dict(text='Other'))]},
                'bio_test':{'test':[(2,1,dict(text='Hidden'))]}}
        g,w = training(data,rows,{},['bio'])
        self.assertEqual(list(g),['p'])
        self.assertEqual([i for i,_,_ in g['p']],[1])
        self.assertEqual(w,[.65])
        with tempfile.TemporaryDirectory() as td:
            p = Path(td)/'decision.json'
            obj = dict(fingerprint=digest('aaaaaaaaaa New experiment'),labels={'aaaaaaaaaa':'1'})
            p.write_text(json.dumps(obj))
            labels = decisions(p,rows,data)
            self.assertEqual(training(data,rows,labels,['bio'])[0]['p'][0][1],1)
            obj['labels']['aaaaaaaaaa']='U'
            p.write_text(json.dumps(obj))
            self.assertEqual(training(data,rows,decisions(p,rows,data),['bio']),(g,w))
            for key,value in [('labels',{}),('labels',{'aaaaaaaaaa':'yes'}),('fingerprint','incorrect')]:
                p.write_text(json.dumps({**obj,key:value}))
                self.assertRaises(ValueError,decisions,p,rows,data)
