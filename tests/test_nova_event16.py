import unittest

import numpy as np

from nova_event16 import evaluate, summarize


class EventTests(unittest.TestCase):
    def test_net_and_gross(self):
        rows = [dict(index=i, still_mse=2, raw_mse=x) for i, x in enumerate((5, 1, 3))]
        r = summarize(rows)
        self.assertEqual(r["net_share"], 1.)
        self.assertEqual(r["gross_share"], .75)
        self.assertEqual(r["rest_gain"], 0.)
        self.assertEqual(len(r["rows"]), 3)

    def test_static(self):
        r = evaluate(np.zeros((12, 36, 64), np.int32))
        self.assertFalse(r["concentrated"])
        self.assertIsNone(r["odd"]["net_share"])
        self.assertEqual([x["index"] for x in r["even"]["rows"]], [2, 4, 6, 8])
