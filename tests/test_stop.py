import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from transformers import AutoTokenizer

from pipeline import batch, examples


class StopTest(unittest.TestCase):
    def test_native_terminator(self):
        base = AutoTokenizer.from_pretrained("models/base", local_files_only=True)
        chat = AutoTokenizer.from_pretrained("models/instruct", local_files_only=True)
        with TemporaryDirectory() as folder, patch("pipeline.DATA", Path(folder)):
            Path(folder, "sft_val.jsonl").write_text("\n".join(
                json.dumps(dict(prompt="Name the capital of Pakistan.", answer=answer))
                for answer in ("Islamabad", "پاکستان کا دارالحکومت اسلام آباد ہے۔")))
            pairs = examples(chat, "val")
        ids, labels = batch(pairs, chat.pad_token_id, "cpu")
        self.assertEqual(len(pairs), 2)
        self.assertNotEqual(len(pairs[0][0]), len(pairs[1][0]))
        for i, (row, _) in enumerate(pairs):
            self.assertEqual(ids[i, len(row)-1].item(), base.eos_token_id)
            self.assertEqual(labels[i, len(row)-1].item(), base.eos_token_id)
            self.assertTrue((labels[i, len(row):] == -100).all())
            self.assertEqual(labels[i, 0].item(), -100)
