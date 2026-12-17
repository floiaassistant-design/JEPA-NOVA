import unittest

import torch

from gain_transfer import inputs, relative, splits


class GainTest(unittest.TestCase):
    def test_scale_and_prefix(self):
        x = torch.linspace(.01, 1, 200)
        torch.testing.assert_close(relative(x), relative(4*x))
        torch.testing.assert_close(relative(x[:100]), relative(x)[:100])
        self.assertTrue(torch.isfinite(relative(torch.zeros(100))).all())
        self.assertEqual(relative(torch.tensor([1., 2.])).tolist(), [0., 2.])

    def test_nested_dates(self):
        names = ['2015-03-0'+str(i)+suffix for i in range(1, 5) for suffix in 'ab']
        for _, train, test in splits(names):
            self.assertEqual(len(test), 2)
            for _, inner, held in splits(train):
                dates = [{k[:10] for k in group} for group in (inner, held, test)]
                self.assertEqual([len(s) for s in dates], [2, 1, 1])
                self.assertEqual(len(set.union(*dates)), 4)

    def test_isolated_changes(self):
        x = torch.linspace(.01, 1., 180)
        views = inputs(x, 12)
        for key, levels, peaks in [('levels_only', 'rel_rhythm', 'rhythm'),
                                   ('peaks_only', 'rhythm', 'rel_rhythm')]:
            torch.testing.assert_close(views[key][:, :10], views[levels][:, :10])
            torch.testing.assert_close(views[key][:, 10:], views[peaks][:, 10:])
