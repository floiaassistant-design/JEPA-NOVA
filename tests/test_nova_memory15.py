import unittest

import numpy as np

from nova_memory15 import (delays, heads, predict, prepare, quality,
                           simulate, train_models)


class MemoryTests(unittest.TestCase):
    def test_delay_direction(self):
        clean = (np.arange(2)[:, None]+np.arange(48)//16) % 2 == 0
        use = clean.copy()
        use[:, 16:18] ^= True
        use[:, 32:34] ^= True
        result = delays(use, clean)
        self.assertEqual(result["clear_first"], 2)
        self.assertEqual(result["noisy_stable"], 2)
        self.assertEqual(delays(~clean, clean)["clear_first"], 16)

    def test_causal(self):
        rng = np.random.default_rng(42)
        pixels = rng.normal(size=(8, 49, 144))*.18
        before = quality(pixels, True)
        pixels[:, 25:] *= 10
        after = quality(pixels, True)
        np.testing.assert_array_equal(before[:, :24], after[:, :24])
        self.assertFalse(after[:, 24:].any())

    def test_sensor_and_median_equivalence(self):
        models = train_models(4, ablation=True)
        funcs = heads(models)
        obs, p, *_ = simulate(4, 10, 4, .5, .7, .9)
        pixels = np.random.default_rng(42).normal(size=(4, 49, 144))*.20
        args = obs, p, pixels, dict(short=1., long=1., union=.5), models[0]
        data = prepare(*args, False)
        fast = prepare(*args, True)
        np.testing.assert_allclose(predict("sensor", funcs, *fast)[0],
                                   predict("sensor", funcs, *data)[0])
        pairs = np.stack((pixels[:, :-1], pixels[:, 1:]), axis=2).reshape(-1, 2, 144)
        np.testing.assert_allclose(predict("median", funcs, *data)[0],
                                   funcs["select"](*data[:3], pairs))

    def test_paired_timing_orders(self):
        from nova_memory15 import paired
        calls = []
        result = paired(calls.append)
        blocks = [tuple(calls[i:i+3]) for i in range(3, len(calls), 3)]
        self.assertEqual(len(set(blocks)), 6)
        self.assertEqual(blocks[:6], blocks[6:])
        self.assertEqual(len(result["blocks"]["current"]), 12)

    def test_no_future_measurements(self):
        models = train_models(4, ablation=True)
        funcs = heads(models)
        obs, p, *_ = simulate(4, 10, 4, .5, .7, .9)
        pixels = np.random.default_rng(42).normal(size=(4, 49, 144))*.20
        args = obs, p, pixels, dict(short=1., long=1., union=.5), models[0]
        before = predict("memory", funcs, *prepare(*args, False))[0]
        obs[:, 71:] *= -10
        pixels[:, 25:] *= 10
        after = predict("memory", funcs, *prepare(*args, False))[0]
        np.testing.assert_allclose(before.reshape(4, 48, 12)[:, :24],
                                   after.reshape(4, 48, 12)[:, :24], atol=1e-12)
