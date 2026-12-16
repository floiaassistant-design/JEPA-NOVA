import unittest
import torch

from learned_vision import Residual, synthetic, temporal_frames, gate


class LearnedVisionTests(unittest.TestCase):
    def test_equal_parameters(self):
        self.assertEqual(sum(p.numel() for p in Residual(True).parameters()),
                         sum(p.numel() for p in Residual(False).parameters()))
        self.assertEqual(sum(p.numel() for p in Residual(True).parameters()),2501)

    def test_shapes(self):
        y,z=Residual(True)(torch.zeros(3,144))
        self.assertEqual(y.shape,(3,5))
        self.assertEqual(z.shape,(3,8))

    def test_seed(self):
        a,b=synthetic(20,100),synthetic(20,100)
        self.assertTrue(all(torch.equal(a[k],b[k]) for k in a))

    def test_target_nonconstant(self):
        a=synthetic(100,100)
        self.assertGreater(a["target"].var(0).mean().item(),.5)

    def test_causal(self):
        frames=torch.arange(10.).reshape(10,1,1,1).expand(-1,1,24,32).clone()
        ends=torch.arange(1,9)*100
        x=temporal_frames(frames,ends,torch.tensor([400]),1000)
        self.assertEqual(x.reshape(3,48)[:,0].tolist(),[4.,3.,2.])
        frames[5:]=1000
        self.assertTrue(torch.equal(x,temporal_frames(frames,ends,torch.tensor([400]),1000)))

    def test_gate_requires_visual_gain(self):
        r=dict(gains={k:dict(mean=.5) for k in ("audio_ridge","audio_neural","vision_delayed")},
               test={"a":dict(latent_dispersion=.1,latent_active=3)})
        self.assertTrue(gate(dict(seeds={"1":r})))
        r["gains"]["vision_delayed"]["mean"]=0.
        self.assertFalse(gate(dict(seeds={"1":r})))
