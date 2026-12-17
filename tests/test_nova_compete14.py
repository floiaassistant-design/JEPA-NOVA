import unittest
import torch
from nova_compete14 import ARMS, SEEDS, REGIMES, scene, features, correlations, signed_max


class CompetingWindowTest(unittest.TestCase):
    def test_permutation_and_ties(self):
        past, _, _, _ = scene(42,32,'one')
        p = (past[0],past[1][:,[2,0,1]],past[2][:,[2,0,1]])
        for a in ('maximum','median','sorted'):
            torch.testing.assert_close(features(past,a),features(p,a))
        torch.testing.assert_close(signed_max(torch.tensor([[.9,-.9,.2]])),torch.zeros(1,1))

    def test_causality_and_split(self):
        p,f,d,t=scene(42,32,'one')
        before={a:features(p,a) for a in ARMS}
        f.zero_();d.zero_();t.zero_()
        for a in ARMS:
            torch.testing.assert_close(before[a],features(p,a))
        self.assertEqual(len({s+100*i for s in SEEDS for i in range(len(REGIMES)+1)}),30)
        x=torch.zeros(1,3,24); y=x.clone()
        x[:,:,9]=1; y[:,:,13]=-1
        c=correlations((torch.zeros(1,8),x,y))
        self.assertTrue((c.abs().argmax(-1)==4).all())
        self.assertTrue((c[:,:,4]==-1).all())

    def test_size(self):
        p,_,_,_=scene(42,16,'one')
        self.assertEqual([features(p,a).shape[1] for a in ARMS],[152,23,9,9,11])
