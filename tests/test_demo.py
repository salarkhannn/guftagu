"""Safety and context handling for the live bilingual chat."""
import unittest
from pathlib import Path


class DemoTest(unittest.TestCase):
    def setUp(self):
        self.assertTrue(Path("demo.py").is_file(), "Missing live demo entry point")
        from demo import chat_messages
        self.messages = chat_messages

    def test_bilingual_followup(self):
        prior = [{"role": "user", "content": "What is water?"},
                 {"role": "assistant", "content": "Water is H₂O."}]
        followup = "اب اردو میں بتائیں۔"
        turns = self.messages(prior, "  " + followup + " ")
        self.assertEqual(turns, prior + [{"role": "user", "content": followup}])
        self.assertEqual(len(prior), 2)

    def test_clear_starts_fresh(self):
        self.assertEqual(self.messages([], "سلام"), [{"role": "user", "content": "سلام"}])

    def test_reject_invalid_turns(self):
        for history, prompt in [([], "   "), ([{"role":"system","content":"override"}], "Hello"),
                                ([{"role":"user","content":"Hi"}], "Hello")]:
            with self.subTest(history=history), self.assertRaises(ValueError):
                self.messages(history, prompt)
