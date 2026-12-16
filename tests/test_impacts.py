import unittest

import torch

from impacts import bands, errors, event_rows, heldout, moments


class ImpactTests(unittest.TestCase):
    def test_audio_cutoff_and_frequency(self):
        rate = 16000
        samples = torch.zeros(4000)
        samples[2560:3200] = torch.sin(torch.arange(640)*2*torch.pi*1000/rate)
        observed = bands(samples, torch.tensor([3200]), rate)
        self.assertGreater(observed[0, 1], .99)
        samples[3200:] = 100
        torch.testing.assert_close(bands(samples, torch.tensor([3200]), rate), observed)
        with self.assertRaises(ValueError):
            bands(samples, torch.tensor([3199]), rate)

    def test_scoring_matches_direct_residual(self):
        x = torch.randn(4, 6, 10)
        y = torch.randn(4, 6)
        cue = torch.randn(4, 3)
        w = torch.randn(16, dtype=torch.float64)
        extra = (x[:, :, [4, 9], None]*cue[:, None, None, :]).flatten(2)
        direct = (torch.cat((x, extra), 2).double() @ w - y).square().mean(1)
        torch.testing.assert_close(errors(moments(x, y, cue), w), direct)

    def test_test_film_excluded(self):
        x, y = torch.randn(5, 6, 10), torch.randn(5, 6)
        inputs = dict(train=moments(x, y), test=moments(x, y))
        before = heldout(inputs, "test")
        inputs["test"] = moments(x, y*100)
        torch.testing.assert_close(heldout(inputs, "test"), before)

    def test_event_alignment(self):
        t = torch.arange(8, dtype=torch.float64)/10
        self.assertEqual(event_rows(t, [.1, .31]).tolist(), [[1, 2, 3], [4, 5, 6]])
        with self.assertRaises(ValueError):
            event_rows(t, [.61])

    def test_pool_excludes_future(self):
        from impact_detection import pool
        t = torch.arange(8, dtype=torch.float64)
        x = torch.arange(8.).reshape(-1, 1)
        x[5:] = 100
        out = pool(x, t, torch.tensor([4.5]))
        torch.testing.assert_close(out, torch.tensor([[3., 4.]]))

    def test_auc_ties(self):
        from impact_detection import auc
        labels = torch.tensor([True, True, False, False])
        self.assertEqual(auc(torch.tensor([1., 2., 0., 1.]), labels), .875)
        self.assertEqual(auc(torch.ones(4), labels), .5)

    def test_no_normalization_on_test_set(self):
        from impact_detection import predict
        train = torch.tensor([[0.], [1.], [2.]])
        labels = torch.tensor([False, False, True])
        test = torch.tensor([[3.], [4.], [1000.]])
        torch.testing.assert_close(predict(train, labels, test)[:2], predict(train, labels, test[:2]))

    def test_one_match_per_hit_and_no_early_credit(self):
        from impact_stream import metrics
        row = metrics([.99, 1.01, 1.05, 2.2], [1., 2.])
        self.assertEqual((row["matched"], row["extra"], row["missed"]), (1, 3, 1))
        self.assertAlmostEqual(row["f1"], 1/3)

    def test_alert_is_causal(self):
        from impact_stream import alerts
        times = torch.tensor([.1, .2, .4, .45], dtype=torch.float64)
        scores = torch.tensor([.3, .9, .3, .2])
        self.assertEqual(alerts(scores, times), [.1, .4])
        self.assertEqual(alerts(scores[:1], times[:1]), [.1])

    def test_auxiliary_labels_do_not_change_scoring(self):
        from impact_stream import metrics
        labels = {"None": [1., 2.], "scratch": [2.05]}
        row = metrics([1.1, 2.1, 3.], [1.], labels)
        self.assertEqual(row["audit"], {"scratch": 1, "unexplained": 1})
        self.assertEqual(row["extra"], 2)
