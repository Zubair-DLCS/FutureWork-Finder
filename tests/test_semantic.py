import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
import pymupdf
from futurework import semantic
from futurework.pipeline import analyze
from futurework.reader import read_paper


def record(text,block=0,page=1):
    return dict(text=text,page=page,section='Discussion',paragraph=block)


class SemanticTests(unittest.TestCase):
    def test_pdf(self):
        with tempfile.TemporaryDirectory() as folder:
            path=Path(folder)/'test.pdf'
            with pymupdf.open() as doc:
                page=doc.new_page()
                page.insert_text((50,75),'Discussion')
                page.insert_text((50,110),'We examined two datasets. We will test a third language.')
                page.insert_text((50,170),'We already ran the baseline.')
                doc.save(path)
            records=read_paper(path,paragraphs=True)
            self.assertEqual(semantic.context(records,1),dict(before='We examined two datasets.',after=''))
            self.assertNotIn('paragraph',read_paper(path)[0])
            with patch.object(semantic,'embed',return_value=[[1.,0.]]*13),patch.object(
                    semantic.llm,'ask',side_effect=lambda prompt,allowed_ids:json.dumps(
                        {i:'FUTURE' if i=='s1' else 'OTHER' for i in allowed_ids})):
                result=analyze([path],'semantic')[0]
            self.assertIsNone(result['error'])
            self.assertEqual(len(result['items']),1)
            item=result['items'][0]
            self.assertEqual(item['source_index'],1)
            self.assertEqual(item['quote'],records[1]['text'])
            self.assertEqual(item['page'],1)
            self.assertEqual(item['section'],'Discussion')

    def test_semantic_only(self):
        vectors = [[1.,0.]]*5+[[0.,1.]]*5+[[1.,0.],[0.,1.]]
        with patch.object(semantic.hybrid,'classify',return_value=(0.,False,False)):
            ids=semantic.retrieve([record('Implicit extension.'),record('Finding.')],vectors)
        self.assertEqual(list(ids),[0])

    def test_no_context_leak(self):
        rows=[record('First.',0),record('Middle.',1),record('Last.',1,2)]
        self.assertEqual(semantic.context(rows,1),dict(before='',after=''))
        del rows[1]['paragraph']
        self.assertEqual(semantic.context(rows,1),{})

    def test_reject_invalid_verdict(self):
        for raw in ['{"s0":"FUTURE","s0":"OTHER"}','{"s0":"FUTURE","s1":"OTHER"}',
                    '{"s0":"invented evidence"}','{}','[]','not JSON']:
            with patch.object(semantic.llm,'ask',return_value=raw):
                with self.assertRaises(ValueError):
                    semantic.verify([record('Test.')],{0:{}})

    def test_no_automatic_bypass(self):
        rows=[record('We will investigate this question in a larger study.')]*9
        queue=[]
        def reject(prompt,allowed_ids):
            return json.dumps(dict.fromkeys(allowed_ids,'OTHER'))
        with patch.object(semantic,'embed',return_value=[[1.,0.]]*19),patch.object(
                semantic.llm,'ask',side_effect=reject) as model:
            self.assertEqual(semantic.extract(rows,queue),[])
            self.assertEqual(model.call_count,2)
            self.assertEqual(len(queue),9)

    def test_embeddings(self):
        with patch.object(semantic.urllib.request,'urlopen') as url:
            stream=url.return_value.__enter__.return_value
            for rows in [[dict(index=1,embedding=[1])],[dict(index=0,embedding=[0])]]:
                stream.read.return_value=json.dumps(dict(data=rows))
                with self.assertRaises(ValueError):
                    semantic.embed(['example'])
            stream.read.return_value=json.dumps(dict(data=[
                dict(index=1,embedding=[0,2]),dict(index=0,embedding=[3,0])]))
            self.assertEqual(semantic.embed(['a','b']),[[1.,0.],[0.,1.]])
