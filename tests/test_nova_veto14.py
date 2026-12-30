import unittest

import numpy as np

from nova_stream14 import streams
from nova_veto14 import corrections, trial


class VetoTests(unittest.TestCase):
    def test_prefix_and_suspension(self):
        obs, p, *_ = streams(77, 15, 32, .5, .7)
        limits = dict(short=1., long=1., union=1.)
        arms, active, veto = corrections(obs, p, limits)
        self.assertTrue(veto.any() and (active & ~veto).any())
        self.assertTrue((arms["checked"][veto] == 1).all())
        np.testing.assert_array_equal(arms["checked"][~veto], arms["decay"][~veto])
        obs[:, 64:] *= -5
        after = corrections(obs, p, limits)[0]["checked"]
        np.testing.assert_array_equal(arms["checked"][:, :47], after[:, :47])

    def test_matched_reference(self):
        from nova_switch14 import trial as reference
        args = (7, 16, 32, 64)
        for a, b in zip(trial(*args)["results"], reference(*args)["results"]):
            for key in a:
                for arm in ("instant", "decay"):
                    self.assertEqual(a[key]["full"][arm]["mse"], b[key]["full"][arm]["mse"])
