import unittest
import recovery


class Recovery(unittest.TestCase):
    def test_gate(self):
        base = [2,1,3]
        self.assertFalse(recovery.improves(base,base,base))
        self.assertFalse(recovery.improves([1,4,4],base,base))
        self.assertTrue(recovery.improves([2,2,3],base,base))
        self.assertFalse(recovery.improves([3,1,3],[2,2,3],base))
        with self.assertRaises(ValueError):
            recovery.improves([2,9,3],base,base)

    def test_reserved(self):
        for s in ["dev","test"]:
            rows=recovery.probes(s)
            self.assertEqual(len(rows),12)
            self.assertEqual([sum(r["group"]==g for r in rows) for g in recovery.GROUPS],[4,4,4])
        rows=recovery.authored()
        self.assertGreater(len(rows),200)
        self.assertEqual(len({r["prompt"] for r in rows}),len(rows))
        recovery.check(rows)
        with self.assertRaises(ValueError):
            recovery.check(rows + [recovery.probes("test")[0]])
