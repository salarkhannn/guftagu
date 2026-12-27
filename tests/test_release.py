import unittest
import refine


class Selection(unittest.TestCase):
    def test_scores(self):
        rows = [dict(group=g, turns=["Question?"], answer=a,task="qa")
                for g,a in zip(refine.GROUPS,["جی ضرور","Sure","Theek hai","Yes"])]
        good = [r["answer"] for r in rows]
        self.assertEqual(refine.score(rows,good)["mean"],1)
        self.assertEqual(refine.score(rows,["question!"]*4)["mean"],0)
        with self.assertRaises(ValueError):
            refine.score(rows,good[:-1])
        with self.assertRaises(ValueError):
            refine.score(rows[:-1],good[:-1])
        self.assertLess(refine.score(rows,["one two three four "*4]*4)["mean"],.5)

    def test_decision(self):
        base = dict.fromkeys((*refine.GROUPS,"mean"),.4)
        self.assertFalse(refine.better(base,base,base))
        self.assertTrue(refine.better(dict(base,mean=.42,ur=.48),base,base))
        self.assertFalse(refine.better(dict(base,mean=.48,roman=.34),base,base))

    def test_disjoint(self):
        train = [dict(turns=["Hello!","Hi","Remember THIS?"])]
        with self.assertRaises(ValueError):
            refine.disjoint(train,[dict(turns=["remember this"])])
        refine.disjoint(train,[dict(turns=["Are you well?"])])
