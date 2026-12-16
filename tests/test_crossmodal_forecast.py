import unittest
import torch

from crossmodal_forecast import spectral_code, examples, fit, predict, visual_code
from forecast_samples import choose


class CrossmodalTests(unittest.TestCase):
    def test_audio_half_open(self):
        x=torch.zeros(3200)
        ends=torch.tensor([1600])
        y=x.clone()
        y[1600:]=1.
        self.assertTrue(torch.equal(spectral_code(x,ends,16000),
                                    spectral_code(y,ends,16000)))

    def test_nonconstant_target(self):
        x=torch.cat((torch.zeros(1600),torch.randn(1600,
                     generator=torch.Generator().manual_seed(7))))
        z=spectral_code(x,torch.tensor([1600,3200]),16000)
        self.assertGreater((z[1]-z[0]).abs().sum().item(),1.)

    def test_visual_prefix(self):
        x=torch.rand(6,1,24,32,generator=torch.Generator().manual_seed(9))
        self.assertTrue(torch.equal(visual_code(x)[:2],visual_code(x[:4])))

    def test_future_audio_not_context(self):
        rate=16000
        x=torch.randn(64000,generator=torch.Generator().manual_seed(11))
        ends=torch.arange(1,119)*533
        frames=torch.zeros(120,1,24,32)
        a=examples(x,frames,ends,rate,1)
        end=int(round(a["times"][0].item()*rate))
        y=x.clone()
        y[end:end+1600]+=3.
        b=examples(y,frames,ends,rate,1)
        self.assertTrue(torch.equal(a["audio"][0],b["audio"][0]))
        self.assertFalse(torch.equal(a["target"][0],b["target"][0]))

    def test_ridge_shapes(self):
        x=torch.arange(20.).reshape(10,2)
        y=x[:,:1]*2
        p=predict(fit(x,y),x)
        self.assertEqual(p.shape,y.shape)
        self.assertLess((p-y).square().mean().item(),2.)

    def test_selection_days(self):
        ids=["2015-01-01-00-00-00","2015-01-02-00-00-00",
             "2015-01-02-00-00-01","2015-01-03-00-00-00",
             "2015-01-04-00-00-00","2015-01-05-00-00-00"]
        page=" ".join(x+"_denoised_thumb.mp4" for x in ids)
        selected=choose(page,[ids[1]+".mp4"],[ids[0]+".mp4"],3)
        self.assertEqual(len({k[:10] for k in selected}),3)
        self.assertNotIn("2015-01-01",{k[:10] for k in selected})
        self.assertNotIn("2015-01-02",{k[:10] for k in selected})
