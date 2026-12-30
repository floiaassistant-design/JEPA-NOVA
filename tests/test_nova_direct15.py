import unittest

import numpy as np

from nova_direct15 import design, placebo, forecast, train_direct
from nova_dual15 import forecast as dual, train_dual


class DirectTests(unittest.TestCase):
    def test_features(self):
        z = np.arange(12)[None, :]
        x = np.arange(1, 5)[None, :]
        m = np.array([1, 1, 2, 3, 4, 1, 2, 3, 4, 4, 6, 8, 9, 12, 16])
        np.testing.assert_array_equal(design(z, x), (m[:, None]*z).reshape(1, 180))

    def test_placebo(self):
        x = np.ones((8, 4))
        a = placebo(x, np.ones(2), [2, 165])
        x[:, :2] = 100
        np.testing.assert_array_equal(a, placebo(x, np.ones(2), [2, 165]))
        np.testing.assert_array_equal(a[:, 2:], x[:, 2:])

    def test_baselines(self):
        rng = np.random.default_rng(42)
        args = [rng.normal(size=(24, n)) for n in (12, 2, 2)]
        a = forecast(*args, train_direct(3), [3, 166, 10])
        b = dual(*args, train_dual(3))
        for k in ("sensor", "fused"):
            np.testing.assert_allclose(a[k], b[k][0])
