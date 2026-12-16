import unittest

import torch

from contacts import calibrate, envelope, splits
from impact_stream import alerts


class ContactTests(unittest.TestCase):
    def test_splits(self):
        groups = splits()
        self.assertEqual([len(groups[k]) for k in ("train", "validation", "test")], [6, 3, 6])
        self.assertEqual(len(set().union(*groups.values())), 15)

    def test_equal_level_and_causal_profile(self):
        samples = torch.arange(200, dtype=torch.float32)
        ends = torch.tensor([100])
        x = envelope(samples, ends, 1000)
        samples[100:] = 0
        torch.testing.assert_close(x, envelope(3*samples, ends, 1000))
        torch.testing.assert_close(x.norm(), torch.tensor(1.))
        self.assertFalse(envelope(samples*0, ends, 1000).any())
        with self.assertRaises(ValueError):
            envelope(samples, torch.tensor([99]), 1000)

    def test_threshold_uses_validation_only(self):
        valid = dict(a=dict(times=torch.tensor([1., 2.]), hits=[2.], other={}))
        predictions = dict(a=(torch.tensor([.1, .375]), None), test=(torch.ones(2), None))
        self.assertEqual(calibrate(valid, predictions), (1., .375))
        self.assertEqual(alerts(torch.tensor([.1, .375]), valid["a"]["times"], .375), [2.])

    def test_rejected_trigger_does_not_block_later_hit(self):
        from confirmation import confirm
        r = dict(times=torch.tensor([1., 1.1]), hits=[1.05], other={})
        p = dict(original=(torch.tensor([.4, .4]), None),
                 profile=(torch.tensor([.1, .4]), None))
        self.assertEqual(confirm(r, p, None)["matched"], 0)
        self.assertEqual(confirm(r, p, .2)["matched"], 1)

    def test_confirmation_tie_retains_original(self):
        from confirmation import choose
        records = dict(a=dict(times=torch.tensor([1.]), hits=[1.], other={}))
        scores = (torch.tensor([.5]), None)
        preds = dict(a=dict(original=scores, profile=scores))
        self.assertIsNone(choose(records, preds)["threshold"])
