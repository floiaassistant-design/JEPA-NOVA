"""E8c: small learned temporal vision residual, fixed spectral target."""
import argparse
import json
from pathlib import Path
import platform
import statistics
import time

import torch
from torch import nn
from torch.nn import functional as F

from crossmodal_forecast import examples, fit, predict
from filmed import decode
from sound_motion import audio_history

SEEDS = (801, 802, 803)
STEPS = 300


class Residual(nn.Module):
    def __init__(self, vision):
        super().__init__()
        dims = (144, 16, 8) if vision else (15, 75, 16)
        self.encoder = nn.Sequential(nn.Linear(dims[0], dims[1]), nn.Tanh(),
                                     nn.Linear(dims[1], dims[2]), nn.Tanh())
        self.head = nn.Linear(dims[2], 5)

    def forward(self, x):
        z = self.encoder(x)
        return self.head(z), z


def synthetic(n, seed):
    g = torch.Generator().manual_seed(seed)
    a = torch.randn(n, 15, generator=g)
    direction = 2*torch.randint(2, (n,), generator=g)-1
    x = torch.randint(2, 6, (n,), generator=g)
    y = torch.randint(0, 6, (n,), generator=g)
    v = .05*torch.rand(n, 3, 6, 8, generator=g)
    for i in range(3):
        v[torch.arange(n), i, y, x+i*direction] += .9
    target = .5*a[:, :5] + direction[:, None]*torch.tensor([1.,-1.,.8,-.8,1.2])
    target += .05*torch.randn(n, 5, generator=g)
    v = v.flatten(1)
    return dict(audio=a, vision=v, delayed=v[torch.randperm(n,generator=g)], target=target)


def temporal_frames(frames, ends, times, rate):
    """Three frames at or before t, t-100ms, t-200ms."""
    pooled = F.avg_pool2d(frames[1:-1], 4, stride=4).flatten(1)
    if len(pooled) != len(ends):
        raise ValueError("frame alignment")
    indices = torch.searchsorted(ends, times[:,None]-torch.arange(3)* (rate//10),
                                right=True)-1
    if indices.min() < 0:
        raise ValueError("missing past frames")
    return pooled[indices].flatten(1)


def extract(path, info):
    frames, meta = decode(path)
    info.update(meta)
    frames = F.interpolate(frames[:1200], (24,32), mode="bilinear",
                           align_corners=False)
    samples, ends, rate, _ = audio_history(path, frames, info)
    r = examples(samples, frames, ends, rate, 1)
    t = (r["times"]*rate).round().long()
    return dict(audio=r["audio"], target=r["target"],
                vision=temporal_frames(frames,ends,t,rate),
                delayed=temporal_frames(frames,ends,t-rate,rate))


def train_network(x, residual, vision, seed):
    torch.manual_seed(seed)
    model = Residual(vision)
    opt = torch.optim.Adam(model.parameters(), lr=.003)
    g = torch.Generator().manual_seed(seed+10000)
    for _ in range(STEPS):
        idx = torch.randint(len(x), (128,), generator=g)
        loss = (model(x[idx])[0]-residual[idx]).square().mean()
        opt.zero_grad()
        loss.backward()
        opt.step()
    return model.eval()


def mse(a,b):
    return (a-b).square().mean().item()


def run(train, test):
    a,v,y = (torch.cat([r[k] for r in train.values()])
             for k in ("audio","vision","target"))
    center, scale = y.mean(0), y.std(0,unbiased=False).clamp_min(1e-6)
    y = (y-center)/scale
    baseline = fit(a,y)
    residual = y-predict(baseline,a)
    linear = fit(v,residual)
    ac, ass = a.mean(0), a.std(0,unbiased=False).clamp_min(1e-6)
    vc, vs = v.mean(0), v.std(0,unbiased=False).clamp_min(.03)
    aa, vv = (a-ac)/ass, (v-vc)/vs
    out = {}
    for seed in SEEDS:
        start = time.process_time()
        audio = train_network(aa,residual,False,seed)
        vision = train_network(vv,residual,True,seed)
        rows = {}
        with torch.no_grad():
            for key,r in test.items():
                target=(r["target"]-center)/scale
                base=predict(baseline,r["audio"])
                ap,_=audio((r["audio"]-ac)/ass)
                vp,z=vision((r["vision"]-vc)/vs)
                dp,_=vision((r["delayed"]-vc)/vs)
                scores=dict(mean=mse(torch.zeros_like(target),target),
                            audio_ridge=mse(base,target),
                            audio_neural=mse(base+ap,target),
                            vision_linear=mse(base+predict(linear,r["vision"]),target),
                            vision_neural=mse(base+vp,target),
                            vision_delayed=mse(base+dp,target))
                rows[key]=dict(mse=scores,count=len(target),
                    latent_dispersion=z.var(0,unbiased=False).mean().item(),
                    latent_active=int((z.std(0,unbiased=False)>.05).sum().item()),
                    target_dispersion=target.var(0,unbiased=False).mean().item(),
                    prediction_dispersion=(base+vp).var(0,unbiased=False).mean().item())
        means={k:statistics.mean(row["mse"][k] for row in rows.values())
               for k in next(iter(rows.values()))["mse"]}
        gains={}
        for k in ("audio_ridge","audio_neural","vision_linear","vision_delayed"):
            g=[1-row["mse"]["vision_neural"]/max(row["mse"][k],1e-12)
               for row in rows.values()]
            gains[k]=dict(mean=statistics.mean(g),wins=sum(x>0 for x in g))
        out[str(seed)]=dict(test=rows,means=means,gains=gains,
            cpu=time.process_time()-start)
    return dict(seeds=out,train_rows=len(y),parameters=dict(
        audio_ridge=80,vision_linear=725,
        audio_neural=sum(p.numel() for p in audio.parameters()),
        vision_neural=sum(p.numel() for p in vision.parameters())))


def gate(report):
    return all(r["gains"][k]["mean"]>=.30
               for r in report["seeds"].values()
               for k in ("audio_ridge","audio_neural","vision_delayed")) and all(
        v["latent_dispersion"]>=.01 and v["latent_active"]>=2
        for r in report["seeds"].values() for v in r["test"].values())


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--directory",type=Path)
    p.add_argument("--manifest",type=Path)
    args=p.parse_args()
    torch.set_num_threads(1)
    start=time.process_time()
    if args.directory is None:
        q=run({"synthetic":synthetic(2048,100)},
              {"synthetic":synthetic(1024,200)})
        result=dict(synthetic=q,gate=gate(q))
    else:
        manifest=json.loads(args.manifest.read_text())
        days={k[:10] for k in manifest["test"]}
        if len(days)<3 or len(days)!=len(manifest["test"]) or days & {k[:10] for k in manifest["train"]}:
            raise ValueError("invalid test dates")
        data,sources,seen={}, {},set()
        for group in ("train","test"):
            data[group]={}
            for k in manifest[group]:
                begin=time.process_time()
                sources[k]={}
                data[group][k]=extract(args.directory/k,sources[k])
                h=sources[k]["sha256"]
                if h in seen or (group=="train" and h!=manifest["train"][k]):
                    raise ValueError("duplicate or changed media")
                if group=="test" and h in manifest["historical_hashes"]:
                    raise ValueError("historical test duplicate")
                seen.add(h)
                sources[k]["cpu"]=time.process_time()-begin
        result=dict(real=run(data["train"],data["test"]),sources=sources,manifest=manifest)
    result.update(python=platform.python_version(),torch=str(torch.__version__),
                  cpu=time.process_time()-start)
    print(json.dumps(result,indent=2,allow_nan=False))


if __name__=="__main__":
    main()
