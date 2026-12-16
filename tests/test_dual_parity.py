import unittest
import torch
from dual_parity import dataset,DualParity,MatchedMLP,view


class DualParityTests(unittest.TestCase):
    def test_positions(self):
        for parity in (0,1):
            d=dataset(1,9,parity,(1,2))
            self.assertTrue(torch.all(d["center"]%8%2==parity))
            self.assertEqual(len(d["target"]),192)

    def test_reverse_pairs(self):
        d=dataset(1,9,1,(1,2))
        v=d["vision"].reshape(24,2,2,2,3,48)
        self.assertTrue(torch.equal(v[:,:,0],v[:,:,1].flip(-2)))
        f=d["factors"].reshape(24,2,2,2,5)
        self.assertTrue(torch.equal(f[:,:,0,:,:2],-f[:,:,1,:,:2]))
        self.assertTrue(torch.equal(f[:,:,0,:,2:],f[:,:,1,:,2:]))

    def test_center_and_unordered(self):
        d=dataset(1,9,0,(1,2))
        for mode in ("static_1","unordered"):
            x=view(d["vision"],mode).reshape(24,2,2,2,144)
            self.assertTrue(torch.allclose(x[:,:,0],x[:,:,1],atol=1e-7))

    def test_marginal_direction(self):
        d=dataset(1,9,1,(1,2))
        x=d["vision"].reshape(24,2,2,2,3,48)
        for t in range(3):
            a,b=x[:,0,0,0,t],x[:,0,1,0,t]
            self.assertTrue(torch.equal(a[a.argmax(1).argsort()],b[b.argmax(1).argsort()]))

    def test_parity(self):
        m=DualParity()
        x=torch.randn(9,3,48)
        a,z=m(x.flatten(1))
        b,w=m(x.flip(1).flatten(1))
        self.assertTrue(torch.allclose(a[:,:2],-b[:,:2],atol=1e-6))
        self.assertTrue(torch.allclose(a[:,2:],b[:,2:],atol=1e-6))
        self.assertTrue(torch.allclose(z[:,:8],-w[:,:8],atol=1e-6))
        self.assertTrue(torch.allclose(z[:,8:],w[:,8:],atol=1e-6))

    def test_capacity(self):
        a=sum(p.numel() for p in DualParity().parameters())
        b=sum(p.numel() for p in MatchedMLP().parameters())
        self.assertLess(abs(a-b)/b,.01)
