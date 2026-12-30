import unittest

import numpy as np

from nova_turn17 import TESTS, classify, scene, passes


class TurnTests(unittest.TestCase):
    def test_variable_speed(self):
        v = np.zeros((24, 2), int)
        v[:2, 1] = 2
        np.testing.assert_array_equal(classify(-v//2, v), [False, False, True, True])
        self.assertFalse(classify(v, v).any())
        self.assertFalse(classify(np.zeros_like(v), v).any())

    def test_angle_and_pair(self):
        u = np.zeros((24, 2), int)
        v = u.copy()
        u[:2] = [1, 0]
        v[0] = [-1, 1]
        v[1] = [-1, -1]
        np.testing.assert_array_equal(classify(u, v), [False, False, True, False])
        v[1] = [-1, 2]
        self.assertFalse(classify(u, v).any())

    def test_exact_and_stop(self):
        for d in [(1, 0), (0, -1)]:
            _, a, b, out = next(scene(np.random.default_rng(42), d, 3, 0, TESTS["E16y"][2], True))
            np.testing.assert_array_equal(out["exact"], a)
            np.testing.assert_array_equal(out["stop"], b)
            self.assertFalse(np.array_equal(out["turn"], a))

    def test_noise_and_motion(self):
        clean, low, high = list(scene(np.random.default_rng(7), (0, 1), 2, 1, TESTS["E17a"][2]))
        self.assertFalse(np.array_equal(low[2], low[3]["stop"]))
        self.assertGreater(np.std(high[1]-clean[1]), np.std(low[1]-clean[1]))

    def test_gate_requires_improvement(self):
        r = dict(turn=45, forward=1, stop=0)
        data = {"combined": dict(angle=r.copy(), pair=r)}
        self.assertFalse(passes("E17c", data))
        data["combined"]["angle"]["stop"] = 1
        self.assertTrue(passes("E17c", data))
