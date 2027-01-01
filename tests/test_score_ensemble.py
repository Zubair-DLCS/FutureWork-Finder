import unittest
from benchmarks.ensemble import blend, measure, select, predict
from benchmarks.frozen_ensemble import evaluate, fingerprint


class TestFusion(unittest.TestCase):
    def test_scores(self):
        self.assertAlmostEqual(blend(.3,.8,2),.70)
        for invalid in [-.1, 2, float('nan')]:
            with self.assertRaises(ValueError):
                blend(.5,invalid,2)

    def test_ties(self):
        rows = [('paper',y,.6,.6) for y in (1,0)]
        settings = select(rows,range(1,10))
        self.assertNotIn('precision',settings)
        self.assertEqual(predict(rows,settings['balanced']),[True,True])
        self.assertIsNone(measure(rows,[False,False])['precision'])

    def test_sealed(self):
        pred = {str(i):i%2 for i in range(756)}
        rows = [dict(id=k,label=v,split='field_test') for k,v in pred.items()]
        sha = fingerprint(pred)
        rows[0]['label'] = None
        result = evaluate(pred,dict(rows=rows),sha)
        self.assertEqual(result['excluded'],1)
        self.assertEqual(result['metrics']['f1'],100)
        with self.assertRaises(ValueError):
            evaluate(pred,dict(rows=rows[:-1]),sha)
        pred['1'] = 0
        with self.assertRaises(ValueError):
            evaluate(pred,dict(rows=rows),sha)
