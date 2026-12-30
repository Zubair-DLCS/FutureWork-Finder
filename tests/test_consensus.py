from benchmarks.consensus import decision, training
from unittest import TestCase
from unittest.mock import patch


class ConsensusTests(TestCase):


    def test_abstentions(self):
        assert decision(.82,.4,.6)==1
        assert decision(.03,-.4,-.6)==0
        assert decision(.90,-.8,.7)=='split'
        assert decision(.01,-.4,.8)=='split'
        assert decision(.40,.6,.8)=='uncertain'
        assert decision(.02,-.1,-.7)=='uncertain'
        assert decision(.98,.5,.12)=='uncertain'


    @patch('benchmarks.consensus.check')
    def test_split_isolation(self, check):
        items = {str(i): ['field_train',str(i%24),i,{}] for i in range(957)}
        items.update(a=['field_dev','dev',0,{}],b=['field_test','test',0,{}])
        groups = training(items)
        assert len(groups)==24
        assert {uid for rows in groups.values() for _,uid,_ in rows}==set(map(str,range(957)))
        del items['0']
        with self.assertRaises(AssertionError):
            training(items)

    def test_shards(self):
        from benchmarks.consensus_totals import pool
        import json
        lines = [f'SHARD {i} '+json.dumps(dict(tp=300,fp=5,fn=8,tn=2500)) for i in range(7)]
        lines.append('SHARD 7 '+json.dumps(dict(tp=300,fp=5,fn=13,tn=3196)))
        self.assertEqual(pool(lines)['tp'],2400)
        with self.assertRaises(ValueError):
            pool(lines[:-1])
        with self.assertRaises(ValueError):
            pool(lines + lines[:1])
