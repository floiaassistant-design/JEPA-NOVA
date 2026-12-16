import unittest
import torch

from relative_dynamics import relative_audio,audio_extra,motion_code,affine_equivalence,features,add_motion


class RelativeDynamicsTests(unittest.TestCase):
    def test_gain_invariance(self):
        a=torch.arange(45.).reshape(3,15)
        shift=torch.tensor([1.,2.,3.,4.,5.]).repeat(3)
        self.assertTrue(torch.equal(relative_audio(a),relative_audio(a+shift)))
        self.assertTrue(torch.equal(audio_extra(a),audio_extra(a+shift)))

    def test_matched_capacity(self):
        r=dict(audio=torch.zeros(3,15),motion=torch.zeros(3,12),
               motion_delayed=torch.zeros(3,12))
        self.assertEqual(features(r,"audio_matched").shape,features(r,"fusion").shape)

    def test_static_motion(self):
        x=torch.ones(8,1,24,32)
        self.assertEqual(motion_code(x).abs().sum().item(),0.)

    def test_motion_prefix(self):
        x=torch.rand(12,1,24,32,generator=torch.Generator().manual_seed(7))
        self.assertTrue(torch.equal(motion_code(x)[:6],motion_code(x[:8])))

    def test_delay_causal(self):
        x=torch.rand(50,1,24,32,generator=torch.Generator().manual_seed(8))
        ends=torch.arange(1,49)*100
        r=dict(times=torch.tensor([3.,4.],dtype=torch.float64))
        v=add_motion(r,x,ends,1000)
        code=motion_code(x)
        self.assertTrue(torch.equal(v["motion"],code[torch.tensor([29,39])]))
        self.assertTrue(torch.equal(v["motion_delayed"],code[torch.tensor([19,29])]))

    def test_affine_equivalence(self):
        g=torch.Generator().manual_seed(9)
        x=torch.rand(50,15,generator=g)
        y=torch.rand(50,5,generator=g)
        probe=torch.rand(20,15,generator=g)
        self.assertLess(affine_equivalence(x,y,probe),1e-9)
