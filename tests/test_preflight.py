import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

import data
import evaluation as ev
import hill
import pipeline as p


class Preflight(unittest.TestCase):
    def test_windows(self):
        for n in (1025, 2300, 10000):
            u = np.arange(n)
            e = u + 50000
            chunks = p.mixed_blocks(u, e, 50, 2*n)
            self.assertTrue(all(2 <= len(x) <= p.CONTEXT and np.all(np.diff(x)==1)
                                and np.array_equal(x,y) for x,y in chunks))
            np.testing.assert_array_equal(np.sort(np.concatenate([x for x,y in chunks])),
                                          np.concatenate([u,e]))

    def test_groups(self):
        rows = [([i]*width, [i]*width) for i,width in enumerate([40]*120+[300]*240+[740]*110)]
        tags = ['en-ur']*60+['ur-en']*60+['qa']*240+['summary']*110
        steps = p.groups(rows.copy(), True, tags)
        self.assertGreater(len(steps), 4)
        self.assertEqual(steps,p.groups(rows.copy(),True,tags))
        self.assertEqual(sorted(x[0] for group in steps for x,y in group),list(range(len(rows))))
        for group in steps:
            self.assertEqual({tags[x[0]] for x,y in group},set(tags))
            self.assertEqual([len(x) for x,y in group],sorted(len(x) for x,y in group))

    def test_schedule(self):
        scale = [p.lr_factor(i,41) for i in range(41)]
        self.assertGreater(min(scale),0)
        self.assertLess(scale[0],scale[1])
        self.assertEqual(max(scale),1)
        self.assertEqual(scale[1:],sorted(scale[1:],reverse=True))

    def test_offset(self):
        index = data.Overlap()
        words = [str(i) for i in range(25)]
        index.add(' '.join(words))
        for i in range(14):
            self.assertTrue(index.matches(' '.join(words[i:i+12])))

    def test_short(self):
        for q,a in [('سلام','وعلیکم السلام'),('Two plus two?', '4'),('ہیلو','سلام')]:
            self.assertTrue(data.valid_pair(q,a))
        for q,a in [('','yes'),('OK',''),('hello','<|im_end|>')]:
            self.assertFalse(data.valid_pair(q,a))
        index = data.Overlap()
        data.reserve_pair(index,'First question','four',False)
        self.assertTrue(index.matches('First question'))
        self.assertFalse(index.matches('four'))
        data.reserve_pair(index,'Second question','four',True)
        self.assertTrue(index.matches('four'))
        long_answer = 'one two three four five six seven eight nine ten eleven twelve'
        data.reserve_pair(index,'Third question',long_answer,False)
        self.assertTrue(index.matches(long_answer))

    def test_copy_and_numbers(self):
        for task,prompt,out,ref,want in [
            ('summary','Summarize: The red car stopped. Then it moved.','The red car stopped. Then it moved.','A car stopped and moved.',0),
            ('qa','What is the capital of Italy?', 'What is the capital of Italy.', 'Rome',0),
            ('translation','Translate: Train left.', 'Train left!', 'The train departed',0),
            ('qa','Two plus two?', '4','4',1),
            ('qa','Two plus two?', '-4','4',0)]:
            row=dict(id='x',lang='en',task=task,turns=[prompt],answer=ref)
            self.assertEqual(hill.assess([row],{'x':out})['score'],want)
            if want==0 and out!='-4':
                self.assertTrue(ev.copied(dict(task=task,prompt=prompt,answer=out,reference=ref)))

    def test_cache(self):
        with tempfile.TemporaryDirectory() as tmp, patch.object(ev,'OUT',Path(tmp)):
            for name in ['F.jsonl','scores.jsonl']:
                path = Path(tmp)/name
                path.write_text('{}\n')
                with self.assertRaises(ValueError):
                    ev.bind_cache(name,{'hash':'old'})
                path.unlink()
                ev.bind_cache(name,{'hash':'old'})
                path.write_text('{}\n')
                ev.bind_cache(name,{'hash':'old'})
                with self.assertRaises(ValueError):
                    ev.bind_cache(name,{'hash':'changed'})
                self.assertEqual(path.read_text(),'{}\n')


if __name__=='__main__':
    unittest.main()
