import unittest
from unittest.mock import patch
from futurework import reranker as engine


class RankingTests(unittest.TestCase):
    def setUp(self):
        self.records = [dict(text=f'Passage {i}', page=i+1, section='Discussion',
                             paragraph=i) for i in range(5)]

    def test_rank_and_preserve_source(self):
        candidates = {i:dict(intent_score=.3) for i in [4,1,2,0]}
        pending = []
        with patch.object(engine.semantic,'embed',return_value=[]), \
             patch.object(engine.semantic,'retrieve',return_value=candidates), \
             patch.object(engine.scibert,'scores',return_value=([.67,.45,.92,.92],.67)) as score, \
             patch.object(engine.semantic.llm,'ask') as ask:
            items = engine.extract(self.records,pending)
            ask.assert_not_called()
            score.assert_called_once_with([self.records[i] for i in (0,1,2,4)])
        self.assertEqual([x['source_index'] for x in items],[2,4,0])
        self.assertEqual([x['source_index'] for x in pending],[1])
        for item in items:
            original = self.records[item['source_index']]
            self.assertEqual(item['quote'],original['text'])
            self.assertEqual(item['direction'],original['text'])
            for field in ('page','section','paragraph'):
                self.assertEqual(item[field],original[field])

    def test_empty(self):
        with patch.object(engine.scibert,'scores') as score:
            self.assertEqual(engine.rank(self.records,{}),[])
            self.assertEqual(engine.extract([]),[])
            score.assert_not_called()

    def test_invalid_scores(self):
        for bad in [([], .6),([.2,.3],.6),([float('nan')],.6),([.1],2),([-.1],.6)]:
            with patch.object(engine.scibert,'scores',return_value=bad):
                with self.assertRaises(ValueError):
                    engine.rank(self.records,{1:{}})
