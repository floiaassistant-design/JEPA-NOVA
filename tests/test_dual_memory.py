import unittest

import torch

from dual_memory import long_weight, score
from handwriting import Visual


class DualTests(unittest.TestCase):
    def test_delay_and_reset(self):
        short = torch.zeros(6, 2)
        long = torch.ones_like(short)
        target = torch.tensor([1., 0., 0., 0., .5, 1.])[:, None].expand_as(short)
        cuts = torch.tensor([False, False, False, True, False, False])
        w = long_weight(short, long, target, cuts)
        torch.testing.assert_close(w, torch.tensor([.5, 1., .5, .5, 0., .25]))
        changed = target.clone()
        changed[4:] = 20.
        other = long_weight(short, long, changed, cuts)
        torch.testing.assert_close(w[:5], other[:5])
        self.assertEqual(other[-1], 1.)

    def test_equivalent_memories(self):
        same = torch.randn(10, 4)
        w = long_weight(same, same, same, torch.zeros(10, dtype=torch.bool))
        torch.testing.assert_close(w, torch.full((10,), .5))

    def test_annotations_only_change_scoring(self):
        frames = torch.zeros(20, 1, 24, 32)
        frames[8:] = 1.
        model = Visual("spatial")
        row = score(model, frames, (8,))
        self.assertEqual(row["flags"], [8])
        self.assertEqual(row["early_count"], 11)
        self.assertEqual(row["early"]["dual"], 0.)
        self.assertEqual(score(model, frames, (7,))["flags"], [8])

    def test_short_prior_and_penalty(self):
        short = torch.zeros(4, 1)
        long = torch.ones_like(short)
        target = torch.ones_like(short)
        cuts = torch.tensor([False, False, True, False])
        w = long_weight(short, long, target, cuts, initial=0., penalty=.25)
        torch.testing.assert_close(w, torch.tensor([0., .8, 0., .8]))
