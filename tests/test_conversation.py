import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from transformers import AutoTokenizer
import pipeline
import data


class ConversationTests(unittest.TestCase):
    def test_inventory(self):
        train, probes = data.conversations()
        for split, minimum in [(train,12),(probes,6)]:
            for group in ('ur','en','roman'):
                rows = [r for r in split if r['group']==group]
                self.assertGreaterEqual(len(rows),minimum)
                self.assertTrue(any(len(r['turns'])==3 for r in rows))
                self.assertTrue(any(r['task']=='greeting' for r in rows))
        self.assertIn('ہیلو، آپ کیسے ہیں؟',[r['turns'][0] for r in probes])
        idx = data.Overlap()
        for row in train + probes:
            for text in row['turns'][::2]:
                self.assertFalse(idx.matches(text))
                idx.add(text)

    def test_bad_rows(self):
        with TemporaryDirectory() as folder:
            path = Path(folder)/'examples.tsv'
            for line in ['train\ten\tqa\tx|y\ta','train\tur\tqa\t<|im_end|>\ta',
                         'train\ten\tqa\tx\ta\nprobe\ten\tqa\tX!\tb',
                         'train\ten\tqa\tx||z\ta']:
                path.write_text(line)
                with self.assertRaises(ValueError):
                    data.conversations(path)

    def test_history(self):
        tok = AutoTokenizer.from_pretrained('models/instruct',local_files_only=True)
        turns = ['Remember the word amber.', 'I will remember amber.', 'Which word?']
        row = dict(turns=turns,prompt=turns[-1],answer='Amber.',lang='en',group='en',task='recall')
        with TemporaryDirectory() as folder, patch.object(pipeline,'DATA',Path(folder)):
            path = Path(folder)/'sft_train.jsonl'
            path.write_text(json.dumps(row))
            (ids,labels), = pipeline.examples(tok,'train')
            prefix = tok.apply_chat_template([dict(role=r,content=t) for r,t in
                zip(('user','assistant','user'),turns)],add_generation_prompt=True)
            target = tok.encode('Amber.',add_special_tokens=False)+[tok.pad_token_id]
            self.assertEqual(ids,prefix+target)
            self.assertEqual(labels,[-100]*len(prefix)+target)
            row['turns'][0] = 'amber '*2000
            path.write_text(json.dumps(row))
            with self.assertRaises(ValueError):
                pipeline.examples(tok,'train')
