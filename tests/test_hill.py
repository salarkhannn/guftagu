import unittest
import hill


class HillTests(unittest.TestCase):
    def setUp(self):
        self.rows = [
            dict(id=str(i), task=task, lang=lang, turns=[f"question {i}"], answer=answer)
            for i, (task, lang, answer) in enumerate([
                ("qa", "en", "The flowers open at sunrise."),
                ("qa", "ur", "سورج مشرق سے نکلتا ہے۔"),
                ("translation", "en", "I need a pen."),
                ("translation", "ur", "آج موسم اچھا ہے۔")])]
        self.right = {r["id"]: r["answer"] for r in self.rows}

    def test_scores(self):
        good = hill.assess(self.rows, self.right)
        self.assertAlmostEqual(good["score"], 1)
        for value in ["", "water flows", "پانی بہتا ہے", "one two three four " * 5]:
            result = hill.assess(self.rows, dict.fromkeys(self.right, value))
            self.assertLess(result["score"], 0.5)
        self.assertEqual(hill.assess(self.rows, self.right), good)
        self.assertEqual(hill.assess(self.rows, dict.fromkeys(self.right, "one two three four " * 5))["loops"], 4)
        self.assertEqual(hill.assess(self.rows, dict.fromkeys(self.right, "hello"))["script"], 2)

    def test_complete(self):
        for rows, answers in [(self.rows, {}), (self.rows + self.rows, self.right),
                              (self.rows, dict(self.right, extra="extra"))]:
            with self.assertRaises(ValueError):
                hill.assess(rows, answers)

    def test_isolation(self):
        for a,b in [(["Translate into Urdu: A train arrived."], ["Translate this: a TRAIN arrived!"]),
                    (["When?", "Tonight", "Repeat in Urdu"], ["When?", "Tonight", "Repeat in Urdu"])]:
            with self.assertRaises(ValueError):
                hill.isolate([a], [b])
        hill.isolate([["Where?", "Here", "Repeat in Urdu"]], [["When?", "Tonight", "Repeat in Urdu"]])

    def test_guard(self):
        ref = dict(score=.3, en=.3, ur=.3, qa=.3, translation=.3)
        self.assertTrue(hill.improves(dict(ref, score=.4), ref, ref))
        for key, val in [("en", .24), ("ur", .24), ("qa", .19), ("translation", .19), ("score", .3)]:
            self.assertFalse(hill.improves({**ref, "score":.4, key:val}, ref, ref))
        self.assertFalse(hill.improves(dict(ref, score=.35), dict(ref, score=.4), ref))


if __name__ == "__main__":
    unittest.main()
