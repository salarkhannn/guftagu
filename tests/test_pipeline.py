import math
import unittest
from pathlib import Path


class PipelineTests(unittest.TestCase):
    def setUp(self):
        self.assertTrue(Path('pipeline.py').exists(), 'Missing training pipeline')
        import pipeline
        self.p = pipeline

    def test_selection(self):
        for a,b,winner in [((10,21),(8,22),'C70'),((7,23),(8,22),'C80'),
                           ((11,20),(9,20),'C80')]:
            self.assertEqual(self.p.choose(20, {'C70':a,'C80':b}), winner)

    def test_token_weighted_ppl(self):
        self.assertAlmostEqual(self.p.perplexity([(3,1),(5,3)]), math.exp(2))

    def test_assistant_labels(self):
        ids, labels = self.p.supervise([11,12,13], [14,15], 99, 10)
        self.assertEqual(ids,[11,12,13,14,15,99])
        self.assertEqual(labels,[-100]*3+[14,15,99])
        self.assertIsNone(self.p.supervise([1]*10,[4],99,10))

    def test_mixture(self):
        import numpy as np
        for pct in (70,80):
            x=self.p.mix(np.ones(900), np.zeros(400), pct, 1000)
            self.assertEqual(len(x),1000)
            self.assertEqual(x.sum(),10*pct)
            self.assertFalse(np.array_equal(x,np.sort(x)))
