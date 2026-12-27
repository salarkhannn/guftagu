import unittest
from pathlib import Path
import json

from supplement import align


class Alignment(unittest.TestCase):
    def test_alignment(self):
        read = lambda p: [json.loads(s) for s in Path(p).read_text().splitlines()]
        prompts = read("prompts.jsonl")
        rows = read("results/F.jsonl")
        self.assertEqual(
            [r["id"] for r in align(prompts, rows[::-1], "F")],
            [p["id"] for p in prompts],
        )
        for bad in [rows[:-1], rows + [rows[0]], rows[1:] + [rows[1]]]:
            with self.assertRaises(ValueError):
                align(prompts, bad, "F")
        for field in [*prompts[0], "run"]:
            with self.subTest(field=field), self.assertRaises(ValueError):
                align(prompts, [dict(rows[0], **{field: "changed"}), *rows[1:]], "F")
        with self.assertRaises(ValueError):
            align(prompts[:-1] + [prompts[0]], rows, "F")
