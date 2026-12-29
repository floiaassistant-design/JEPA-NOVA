import unittest
import torch
from nova_depend14 import SEEDS, scene, scores, dependence


class DependenceTest(unittest.TestCase):
    def test_permutation_and_target_isolation(self):
        h,s,y,g=scene(42,64,'copies')
        before=scores(h,s,g,'copies')
        y.mul_(-1)
        perm=[4,2,1,0,3]
        after=scores(h[:,:,perm],s[:,perm],g[:,perm],'copies')
        for a in before:
            torch.testing.assert_close(before[a],after[a])

    def test_correlation(self):
        h=torch.tensor([[[0,0,0],[1,1,0],[0,0,1],[1,1,1]]],dtype=torch.bool)
        c=dependence(h)
        torch.testing.assert_close(c,torch.tensor([[[0.,1.,0.],[1.,0.,0.],[0.,0.,0.]]]))
        self.assertTrue((dependence(torch.ones_like(h))==0).all())

    def test_split(self):
        self.assertEqual(len({s+d for s in SEEDS for d in (0,100,200,300,400)}),25)
