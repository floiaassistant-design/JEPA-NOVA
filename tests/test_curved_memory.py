import unittest

import torch

from curved_memory import credits, paths, render


class CurvedTests(unittest.TestCase):
    def test_paths(self):
        items = torch.arange(8).reshape(1, 4, 2, 1)
        options = paths(items)
        self.assertEqual(list(options.shape), [1, 8, 2, 4, 1])
        for k in range(8):
            self.assertEqual(options[0, k, 0, :, 0].tolist(),
                             [0, 2+k//4, 4+(k//2)%2, 6+k%2])

    def test_ties_and_failure(self):
        identity, path = credits(torch.zeros(2, 8), torch.tensor([2, 3]),
                                 torch.tensor([True, False]))
        self.assertEqual(identity.tolist(), [.5, 0])
        self.assertEqual(path.tolist(), [.125, 0])

    def test_paired(self):
        a, b, c = render(32, 99, False, 'stable')
        x, y, z = render(32, 99, True, 'swap')
        for left, right in ((a, x), (b, y), (c, z)):
            self.assertTrue(torch.equal(left[:, :3], right[:, :3]))

    def test_four_frame_inference(self):
        from curved_memory import infer
        from torch import nn
        frames, rgb, _ = render(16, 110, False, 'stable')
        net = nn.Sequential(nn.Linear(4, 16), nn.Tanh(), nn.Linear(16, 2))
        idx, _, costs, cue = infer((net, {}), frames, rgb)
        self.assertEqual(list(costs['net'].shape), [16, 8])
        self.assertEqual(cue.shape, costs['net'].shape)
        self.assertTrue(torch.isfinite(costs['net']).all())
        self.assertEqual(idx.shape[1], 4)
