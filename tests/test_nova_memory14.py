import unittest
import torch
from nova_memory14 import ARMS, SEEDS, scene, predict


class MemoryTest(unittest.TestCase):
    def test_delayed_and_missing(self):
        s = torch.ones(1, 6, 3)
        y = torch.ones(1, 6)
        m = torch.ones(1, 6, dtype=torch.bool)
        for a in ARMS:
            base = predict(s, y, m, 2, a)
            altered = y.clone(); altered[:, 1] = -1
            other = predict(s, altered, m, 2, a)
            torch.testing.assert_close(base[:, :3], other[:, :3])
            self.assertNotEqual(base[0, 3], other[0, 3])
            missing = m.clone(); missing[:, 1] = False
            torch.testing.assert_close(predict(s,y,missing,2,a), predict(s,altered,missing,2,a))
            self.assertTrue((base[:, :2] == 0).all())

    def test_permutation_and_prefix(self):
        s,y,m,d = scene(42,'delayed',streams=8)
        for a in ARMS:
            z = predict(s,y,m,d,a)
            torch.testing.assert_close(z,predict(s[:,:,[2,0,1]],y,m,d,a))
            torch.testing.assert_close(z[:,:37],predict(s[:,:37],y[:,:37],m[:,:37],d,a))

    def test_splits(self):
        self.assertEqual(len({s+d for s in SEEDS for d in (0,100,200,300)}),20)
        with self.assertRaises(ValueError):
            predict(torch.ones(1,2,3),torch.ones(1,2),torch.ones(1,2,dtype=torch.bool),0,'window')
