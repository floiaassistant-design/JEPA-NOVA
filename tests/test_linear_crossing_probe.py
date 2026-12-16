import unittest

import torch

from linear_crossing_probe import Linear, scenes, stress


class LinearTests(unittest.TestCase):
    def test_learn_arbitrary_map(self):
        r = scenes(128, 100, False)
        x = r["history"][:, 0]
        matrix = torch.tensor([[.2, .8], [-.3, 1.4]])
        r["future"][:, 0] = x[:, 1]+(x[:, 1]-x[:, 0])@matrix
        torch.testing.assert_close(Linear(r).matrix, matrix)

    def test_stress_only_changes_future(self):
        r = stress(40)
        base = scenes(1024, 40, True)
        torch.testing.assert_close(r["history"], base["history"])
        torch.testing.assert_close(r["candidates"][torch.arange(1024), r["label"]],
                                   r["future"][:, 0])
        torch.testing.assert_close(r["future"]-base["future"],
                                   r["clean"][:, :, 2]-base["clean"][:, :, 2])
        self.assertLessEqual((r["future"]-base["future"]).abs().max().item(), 1.)
