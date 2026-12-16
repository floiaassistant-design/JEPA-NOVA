import unittest
import torch
from spatial_correlation import data,Correlation,geometry

class SpatialTests(unittest.TestCase):
    def test_invariance(self):
        x=torch.rand(4,3,6,8)
        m=Correlation()
        self.assertTrue(torch.allclose(m(x.flatten(1))[0],m(x.roll(2,-1).flatten(1))[0],atol=1e-6))
    def test_geometry(self):
        d=data(1,1,(1,3))
        self.assertTrue(torch.equal(geometry(d["vision"])[:,:3],d["factors"][:,:3]))
    def test_balanced(self):
        d=data(1,1,(1,3))
        for speed in (1,3):
            v=d["vision"][d["factors"][:,2]==speed]
            for t in range(3):
                counts=torch.bincount(v[:,t].argmax(-1),minlength=48)
                self.assertTrue(torch.all(counts==counts[0]))

    def test_scale_changes_only_intensity_terms(self):
        a=data(1,1,(1,3))
        b=data(1,1,(1,3),1.1/.9)
        torch.testing.assert_close(a["target"]-a["factors"],b["target"]-b["factors"])
        torch.testing.assert_close(a["vision"].amax(-1)+
            (b["factors"][:,3]-a["factors"][:,3])[:,None],b["vision"].amax(-1))
        self.assertEqual(int((b["factors"][:,3]>.9).sum()),192)

    def test_no_corr_blind_to_order(self):
        x=data(1,3,(1,3))["vision"]
        m=Correlation(False)
        torch.testing.assert_close(m(x)[0],m(x.flip(1))[0])
