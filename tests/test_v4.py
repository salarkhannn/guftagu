import unittest
import importlib
from collections import Counter


class V4DataTests(unittest.TestCase):
    def test_boundaries(self):
        v4 = importlib.import_module("v4_data")
        def row(family, turns):
            return dict(family=family, turns=turns, group="en", task="recall",
                        prompt=turns[-1], lang="en", answer="Pear")
        a = row("fruit", ["I chose pear", "Okay", "What did I choose?"])
        b = row("fruit", ["I chose mango", "Okay", "What did I choose?"])
        b["answer"] = "Mango"
        v4.validate([a,b],[],set())
        for train,val,blocked in [
            ([a],[row("fruit",["Other prompt"])],set()),
            ([a],[row("other",["I CHOSE PEAR."])],set()),
            ([a,row("different",["I chose pear!", "okay", "What did I choose"])],[],set()),
            ([a],[],{"what did i choose"}),
            ([row("a",["X","Y"])],[],set()),
            ([row("a",["X","","Y"])],[],set()),
            ([dict(a,answer="<|im_end|>")],[],set())]:
            with self.subTest(train=train,val=val), self.assertRaises(ValueError):
                v4.validate(train,val,blocked)

    def test_inventory(self):
        v4 = importlib.import_module("v4_data")
        train,val = v4.inventory()
        for part,limit in [(train,60),(val,8)]:
            counts = Counter(r["group"] for r in part)
            self.assertEqual(set(counts),{"en","ur","roman"})
            self.assertGreaterEqual(min(counts.values()),limit)
            for group in counts:
                rows = [r for r in part if r["group"]==group]
                self.assertTrue(any(len(r["turns"])==3 for r in rows))
                self.assertTrue(any(r["task"]=="greeting" for r in rows))
        self.assertFalse({r["family"] for r in train} & {r["family"] for r in val})
