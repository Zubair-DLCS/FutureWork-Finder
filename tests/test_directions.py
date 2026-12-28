import unittest
from unittest.mock import patch
from benchmarks.directions import clean, extend


class DirectionTests(unittest.TestCase):
    def test_split_priority(self):
        data = {'bio_train': {'PMC11.nxml': [(1,1,dict(text="Existing"))]}}
        def load(split):
            return [dict(id=k+'_1', text=t, label=[1-y,y]) for k,t,y in [
                ('PMC11','Same paper',1), ('PMC12','Existing!',0),
                ('PMC13','Shared paper '+split,1), ('paper14'+split,'Shared text',0),
                ('paper15'+split,split,1)]]
        with patch('benchmarks.directions.COUNTS', {s:(5,3) for s in ('test','dev','train')}):
            extend(data,load)
        self.assertEqual(set(data['cord_test']), {'PMC13','paper14test','paper15test'})
        self.assertEqual(list(data['cord_train']), ['paper15train'])
        self.assertEqual(data['cord_train']['paper15train'][0][1],1)

    def test_train_conflict(self):
        inputs = {'p':[(0,1,dict(text='A')), (1,0,dict(text='a!')),
                       (2,0,dict(text='B')), (3,0,dict(text='B.'))]}
        self.assertEqual(clean(inputs), {'p':[inputs['p'][2]]})
