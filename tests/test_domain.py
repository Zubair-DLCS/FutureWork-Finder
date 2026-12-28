from unittest.mock import patch
import unittest
from futurework import domain
from benchmarks.domain_fit import clean


class DomainTests(unittest.TestCase):
    def test_consistency(self):
        texts=['Test it.','Test it!','Conflict','Conflict','Unsure','Hard positive','Hard negative']
        groups={'p':[(i,y,dict(text=t)) for i,(y,t) in enumerate(zip([0,1,1,0,1,1,0],texts))]}
        annotations={('p',i):dict(source=y,uid=i,review=i in (0,4),proposal=1-y)
                     for i,y,_ in groups['p']}
        kept,stats=clean(groups,annotations,{0:'1',4:'U'})
        self.assertEqual(kept,[('p',0,1,False),('p',5,1,True),('p',6,0,True)])
        self.assertEqual(stats,dict(duplicates=1,conflicting=2,ambiguous=1,ai=1,
                                    hard_negative=1,hard_positive=1,n=3,positive=2))

    def test_review_queue_and_source(self):
        records=[dict(text='row'+str(i),section='Discussion',page=i+1) for i in range(4)]
        with patch.object(domain,'scores',return_value=([.1,.6,.4,.9],.6)) as fn:
            queue=[]
            out=domain.extract(records,'bio',queue)
            fn.assert_called_once_with(records,'bio')
            self.assertEqual([x['quote'] for x in out],['row3','row1'])
            self.assertEqual([x['page'] for x in out],[4,2])
            self.assertEqual([x['source_index'] for x in queue],[2,0])

    def test_fail_closed(self):
        with self.assertRaises(ValueError):
            domain.adapter('../nlp')
        with patch.object(domain,'scores',return_value=([float('nan')],.6)):
            with self.assertRaises(ValueError):
                domain.extract([{}],'nlp')

    def test_review_is_train_only(self):
        from benchmarks.domain_review import sample
        data = {d + '_train': {d: [(i, i % 2, dict(text=d+str(i))) for i in range(4)]}
                for d in ('nlp', 'bio')}
        data['bio_test'] = {'held': [(0, 1, dict(text='unseen'))]}

        def proposals(groups, d):
            return [dict(uid=d+str(i), paper=d, row=i, source=y,
                         proposal=1-y if i < 2 else y, score=.5) for i,y,_ in groups[d]]

        with patch('benchmarks.domain_review.annotate', side_effect=proposals):
            items = sample(data, 1)
        self.assertEqual(len(items), 8)
        self.assertEqual({v[0] for v in items.values()}, {'bio_train', 'nlp_train'})
