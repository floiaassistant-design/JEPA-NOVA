import unittest

import torch

from moment_transfer import Transfer, correlations, data, project


class TransferTests(unittest.TestCase):
    def test_fft_matches_direct(self):
        for w in (12, 16):
            z = torch.randn(4, 3, 6, w, 4)
            direct = torch.stack([(z[:, :-1]*z[:, 1:].roll(-k, 3)).sum((2, 3)).mean(1)
                                  for k in range(w)], 1)
            torch.testing.assert_close(correlations(z), direct, atol=1e-5, rtol=1e-5)

    def test_coordinates(self):
        c = torch.eye(12).unsqueeze(-1)
        s, d = project(c, False)
        torch.testing.assert_close(s[:, 0], torch.tensor([0,1,2,3,4,5,0,-5,-4,-3,-2,-1])/4)
        self.assertEqual(d[6].item(), 1.5)
        self.assertEqual(project(c, True)[0][8].item(), -.25)

    def test_generator(self):
        for w, speeds in ((12, (1, 4)), (16, (2,)), (16, (3,))):
            a, v, y = data(2, 7, w, speeds)
            self.assertEqual(len(a), 64)
            self.assertEqual(len(y), 64)
            p = v.flatten(2).argmax(-1)
            delta = (p[:, 1:]-p[:, :-1]+w//2) % w - w//2
            self.assertTrue((delta[:, 0] == delta[:, 1]).all())
            self.assertEqual(set(delta.abs().flatten().tolist()), set(speeds))
            self.assertTrue((delta.sum(0) == 0).all())

    def test_frozen_and_reversal(self):
        m = Transfer("frozen")
        self.assertFalse(m.encoder.weight.requires_grad)
        m = Transfer("no_moments")
        x = data(1, 12, 12, (1, 4))[1]
        torch.testing.assert_close(m(x)[0], m(x.flip(1))[0])
