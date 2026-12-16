import unittest
import torch
from temporal_order import dataset, static_view, Relational, latent_stats


class TemporalOrderTests(unittest.TestCase):
    def test_exact_reverse_pairs(self):
        v=dataset(2,1)["vision"].reshape(2,48,2,3,48)
        self.assertTrue(torch.equal(v[:,:,0],v[:,:,1].flip(2)))

    def test_exact_static_marginals(self):
        v=dataset(2,1)["vision"].reshape(2,48,2,3,48)
        for t in range(3):
            # Each sign visits all 48 positions, with the same nuisance images.
            a,b=v[:,:,0,t],v[:,:,1,t]
            ia,ib=a.argmax(-1).argsort(1),b.argmax(-1).argsort(1)
            self.assertTrue(torch.equal(a.gather(1,ia[:,:,None].expand_as(a)),
                                        b.gather(1,ib[:,:,None].expand_as(b))))

    def test_audio_pairs(self):
        a=dataset(2,1)["audio"].reshape(2,48,2,15)
        self.assertTrue(torch.equal(a[:,:,0],a[:,:,1]))

    def test_average_invariance(self):
        v=dataset(2,1)["vision"]
        x=static_view(v,"mean").reshape(2,48,2,144)
        self.assertTrue(torch.allclose(x[:,:,0],x[:,:,1],atol=1e-7))

    def test_relation_antisymmetry(self):
        v=dataset(1,1)["vision"]
        m=Relational()
        y,z=m(v.flatten(1))
        rev,rz=m(v.flip(1).flatten(1))
        self.assertTrue(torch.allclose(y,-rev,atol=1e-6))
        self.assertTrue(torch.allclose(z,-rz,atol=1e-6))
        self.assertEqual(sum(p.numel() for p in m.parameters()),936)

    def test_rank(self):
        x=torch.arange(10.).reshape(-1,1).repeat(1,8)
        self.assertAlmostEqual(latent_stats(x)["effective_rank"],1.,places=4)
