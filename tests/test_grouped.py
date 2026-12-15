import unittest

import torch

from experiment import dataset, split_by_reverse
from grouped import grouped_dataset, PeriodicEncoder, trial, VARIANTS


class GroupedTests(unittest.TestCase):
    def test_partition(self):
        for seed in range(10, 15):
            train, test = grouped_dataset(seed)
            seen, unseen = split_by_reverse(train, test)
            self.assertEqual((len(train), len(seen), len(unseen)), (192, 0, 64))
            self.assertEqual(test[:, 1].bincount().tolist(), [16] * 4)
            self.assertEqual(set(map(tuple, torch.cat((train, test)).tolist())),
                             set(map(tuple, torch.cat(dataset(seed)).tolist())))

    def test_scramble_only_reorders_basis(self):
        torch.manual_seed(10)
        spatial = PeriodicEncoder()
        torch.manual_seed(10)
        scrambled = PeriodicEncoder(10)
        torch.testing.assert_close(spatial.projection.weight, scrambled.projection.weight)
        self.assertFalse(torch.equal(spatial.basis, scrambled.basis))
        self.assertEqual(set(map(tuple, spatial.basis.tolist())),
                         set(map(tuple, scrambled.basis.tolist())))

    def test_controls(self):
        for name in VARIANTS:
            r = trial(name, 10, 2)
            self.assertEqual(r["reverse_seen_n"], 0)
            for key in ("accuracy", "opposite_accuracy", "shifted_accuracy"):
                self.assertTrue(0 <= r[key] <= 1)
