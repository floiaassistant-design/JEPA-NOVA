import unittest

import torch

from online_mass import causal_mass
from rolling_mass import RollingMass, replay


class RollingTest(unittest.TestCase):
    def test_reference_and_no_lookahead(self):
        rng = torch.Generator().manual_seed(151)
        points = torch.randn(200, 2, 2, dtype=torch.double, generator=rng)
        outcomes = torch.randn(200, 2, dtype=torch.double, generator=rng)
        data = list(zip(*[p.tolist() for p in points.unbind(-1)], outcomes.tolist()))
        limits = (.43, .54)
        for w in (16, 64):
            values = replay(data, w, limits)
            expected = causal_mass(points, outcomes, w).clamp(*limits)
            torch.testing.assert_close(torch.tensor(values, dtype=torch.double), expected)
            changed = data[:80]+[(a, b, b) for a, b, _ in data[80:]]
            self.assertEqual(values[:81], replay(changed, w, limits)[:81])

    def test_bounded_memory_and_collapse(self):
        model = RollingMass(16, (.45, .55))
        for _ in range(100):
            model.update([0, 0], [0, 0], [1, 0])
        self.assertEqual(len(model.history), 16)
        self.assertEqual(model.predict(), .5)
