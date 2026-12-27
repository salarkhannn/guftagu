import json
import unittest
from collections import Counter
from pathlib import Path


class CorpusTests(unittest.TestCase):
    def test_prompt_grid(self):
        path = Path("prompts.jsonl")
        self.assertTrue(path.exists(), "Missing bilingual evaluation prompts")
        rows = [json.loads(line) for line in path.read_text().splitlines()]
        self.assertEqual(len({r["prompt"] for r in rows}), 60)
        self.assertEqual(len({r["id"] for r in rows}), 60)
        grid = Counter((r["lang"], r["task"]) for r in rows)
        self.assertEqual(grid, {(lang, task): 10 for lang in ("ur", "en")
                                for task in ("qa", "summary", "translation")})
        for r in rows:
            self.assertTrue(r["reference"].strip())
            self.assertIn(r["target_lang"], ("en", "ur"))
            self.assertEqual(r["target_lang"] == r["lang"], r["task"] != "translation")

    def test_document_boundaries(self):
        self.assertTrue(Path("data.py").exists(), "Missing corpus preparation")
        from data import documents
        self.assertEqual(list(documents(["متن\n", "اگلی سطر<|endoftext|>\n",
                                         "دوسرا متن<|endoftext|>\n"])),
                         ["متن\nاگلی سطر", "دوسرا متن"])
        with self.assertRaises(ValueError):
            list(documents(["unterminated\n"]))

    def test_overlap(self):
        self.assertTrue(Path("data.py").exists(), "Missing corpus preparation")
        from data import Overlap
        index = Overlap()
        text = "Students collected empty bottles and then carefully weighed the plastic before sorting it by color."
        index.add(text)
        self.assertTrue(index.matches("  " + text.upper()))
        self.assertTrue(index.matches(text.replace("color", "colour")))
        self.assertFalse(index.matches("Temperature in the high mountains fell sharply last night."))
