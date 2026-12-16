import unittest

import torch

from crossing_sets import cutoff, report, trial


class SetTests(unittest.TestCase):
    def test_finite_sample_rank(self):
        scores = torch.stack((torch.arange(20.), torch.zeros(20)), 1)
        self.assertEqual(cutoff(scores, torch.zeros(20, dtype=torch.long)), 19.)

    def test_ties_and_misses(self):
        scores = torch.tensor([[0., 0.], [1., 0.], [0., 2.], [3., 0.]])
        label = torch.tensor([1, 0, 0, 0])
        r = report(scores, label, 1.)
        self.assertEqual(r["both"], 2)
        self.assertEqual(r["misses"], 1)
        self.assertEqual(r["risk"], .5)
        self.assertEqual(r["paired_coverage"], .75)
        self.assertIsNone(report(scores, label, 4.)["risk"])

    def test_end_to_end(self):
        r = trial(23)
        for split in r["splits"].values():
            for row in split.values():
                self.assertAlmostEqual(row["paired_coverage"], 1-row["unique"]/2)
                self.assertGreaterEqual(row["coverage"], row["top"])
