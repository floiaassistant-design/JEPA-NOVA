import unittest

import torch

from conditional_vision import bins, weights, folds


class ConditionalTests(unittest.TestCase):
    def test_strata(self):
        x = torch.tensor([[0., 0., 0.], [0., 2., 0.]])
        a = x.repeat_interleave(2, 0)
        v = x.repeat(2, 1)
        torch.testing.assert_close(bins(a, v, torch.ones(2)), torch.arange(4))

    def test_abstain_and_bound(self):
        grouped, scalar = weights([torch.tensor([[-1., 0., 2., 1.], [1., 0., 1., 2.]])])
        torch.testing.assert_close(grouped, torch.tensor([0., 0., 1., .5]))
        self.assertEqual(scalar.item(), .5)

    def test_nested_dates(self):
        keys = [f"2015-01-0{x}-{i}" for i, x in enumerate([1, 2, 3, 4, 5, 5])]
        for learn, hold in folds(keys):
            for train, valid in folds(learn):
                dates = [{s[:10] for s in group} for group in (train, valid, hold)]
                self.assertEqual([len(s) for s in dates], [3, 1, 1])
                self.assertEqual(len(set.union(*dates)), 5)
