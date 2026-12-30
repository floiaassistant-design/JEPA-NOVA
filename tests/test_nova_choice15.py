import unittest

import numpy as np

from nova_choice15 import estimate, heads, train_models


class ChoiceTests(unittest.TestCase):
    def test_constant_and_scaling(self):
        pair = np.random.default_rng(42).normal(size=(96, 2, 144))
        np.testing.assert_allclose(estimate(pair*2+3), 2*estimate(pair))
        np.testing.assert_array_equal(estimate(np.ones_like(pair)), np.zeros(96))
        self.assertAlmostEqual(estimate(pair).mean(), 1., delta=.08)

    def test_dispatch(self):
        funcs = heads(train_models(4, ablation=True))
        rng = np.random.default_rng(18)
        args = [rng.normal(size=(96, k)) for k in (12, 2, 2)]
        pair = rng.normal(size=(96, 2, 144))
        pair[:40] = 0
        out = funcs["select"](*args, pair)
        for key, sl in (("fused", slice(40)), ("sensor", slice(40, None))):
            np.testing.assert_allclose(out[sl], funcs[key](*args, pair)[sl])
        np.testing.assert_allclose(funcs["select"](*args, pair*0), funcs["fused"](*args, pair))
