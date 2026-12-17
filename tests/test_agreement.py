import unittest

import torch

from motion_agreement import TEST, TRAIN, VALID, decide, decompose, fit_linear, passes
from rhythm_hits import predict
from timing_fusion import TEST as OLD_TEST, VALID as OLD_VALID


class AgreementTests(unittest.TestCase):
    def test_strict_veto_preserves_cooldown(self):
        x = torch.ones(11)
        r, m = x.clone(), x.clone()
        r[0], m[5] = 0., -1.
        self.assertEqual(decide(x, r, m, 1.),
                         dict(immediate=[0, 5, 10], agreement=[10]))
        self.assertEqual(decide(x[:6], r[:6], m[:6], 1.)['agreement'], [])

    def test_reference_and_split(self):
        self.assertFalse(set(TEST + VALID) & set(TRAIN + OLD_TEST + OLD_VALID))
        self.assertFalse(set(TEST) & set(VALID))
        x = torch.tensor([[1., 0.], [2., 1.], [3., 0.]])
        data = {0: ({'fusion': x}, torch.tensor([0., 1., 1.])),
                1: ({'fusion': x + 1, 'rhythm': x[:, :1]+1}, None)}
        fit = fit_linear(data, [0], 'fusion')
        scores, r, m = decompose(data[1][0], fit)
        torch.testing.assert_close(scores, predict(data, [0], [1], 'fusion')[1])
        torch.testing.assert_close(scores, r + m + fit[3])
        torch.testing.assert_close(r, (x[:, 0]+1-fit[0][0])/fit[1][0]*fit[2][0])

    def test_no_trivial_silence(self):
        base = dict(tp=10, false=10)
        gate = dict(tp=9, false=8, false_per_min=10., silent=1)
        self.assertTrue(passes(base, gate))
        for change in (dict(tp=8), dict(false=9), dict(silent=2),
                       dict(false_per_min=10.01)):
            self.assertFalse(passes(base, gate | change))
