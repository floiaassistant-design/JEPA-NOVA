"""E8e: learned even/odd temporal representations on paired trajectories."""
import json
import platform
import statistics
import time

import torch
from torch import nn
from crossmodal_forecast import fit, predict
from temporal_order import Relational, latent_stats

SEEDS = (9201, 9202, 9203)
STEPS = 350
FACTORS = ("direction", "signed_speed", "speed", "intensity", "speed_intensity")


def dataset(groups, seed, parity, speeds):
    g = torch.Generator().manual_seed(seed)
    bank = .05 * torch.rand(groups, 48, 48, generator=g)
    pos = torch.tensor([p for p in range(48) if p%8%2 == parity])
    configurations = torch.cartesian_prod(pos, torch.tensor(speeds),
                                          torch.tensor([-1,1]), torch.arange(2))
    p,s,d,i = configurations.T
    indices = (p[:,None]//8)*8 + (p[:,None]%8 +
               s[:,None]*d[:,None]*torch.tensor([-1,0,1]))%8
    intensity = .45 + .45*i
    v = bank[:,indices] + torch.nn.functional.one_hot(indices,48)*intensity[:,None,None]
    a = torch.randn(groups,15,generator=g)
    noise = .05*torch.randn(groups,5,generator=g)
    factors = torch.stack((d,s*d,s,intensity,s*intensity),1)
    target = .5*a[:,None,:5]+noise[:,None]+factors
    return dict(audio=a[:,None,:].expand(-1,len(p),-1).reshape(-1,15),
                vision=v.reshape(-1,3,48), target=target.reshape(-1,5),
                factors=factors.repeat(groups,1),
                center=p.repeat(groups))


class DualParity(nn.Module):
    """Time-even and time-odd channels with exact reversal parity."""
    def __init__(self):
        super().__init__()
        self.frame=nn.Linear(48,8,bias=False)
        self.odd=nn.Linear(64,8,bias=False)
        self.even=nn.Linear(72,8)
        self.odd_head=nn.Linear(8,2,bias=False)
        self.even_head=nn.Linear(8,3)

    def forward(self,x):
        z=self.frame(x.reshape(-1,3,48))
        cross=(z[:,:-1,:,None]*z[:,1:,None,:]).mean(1)
        odd=torch.tanh(self.odd((cross-cross.transpose(-1,-2)).flatten(1)))
        even=torch.tanh(self.even(torch.cat(((cross+cross.transpose(-1,-2)).flatten(1),
                                             z.mean(1)),1)))
        return torch.cat((self.odd_head(odd),self.even_head(even)),1),torch.cat((odd,even),1)


class MatchedMLP(nn.Module):
    def __init__(self):
        super().__init__()
        self.encoder=nn.Sequential(nn.Linear(144,9),nn.Tanh(),nn.Linear(9,14),nn.Tanh())
        self.head=nn.Linear(14,5)

    def forward(self,x):
        z=self.encoder(x)
        return self.head(z),z


def train(model,x,y,seed):
    opt=torch.optim.Adam(model.parameters(),lr=.003)
    g=torch.Generator().manual_seed(seed+50000)
    for _ in range(STEPS):
        ids=torch.randint(len(x),(128,),generator=g)
        loss=(model(x[ids])[0]-y[ids]).square().mean()
        opt.zero_grad()
        loss.backward()
        opt.step()
    return model.eval()


def view(v,mode):
    if mode.startswith("static_"):
        image=v[:,int(mode[-1]):int(mode[-1])+1]
        v=image.expand(-1,3,-1)
    elif mode=="unordered":
        v=v.mean(1,keepdim=True).expand(-1,3,-1)
    return v.reshape(-1,144)


def metrics(pred,truth):
    err=(pred-truth).square()
    return dict(mse=err.mean().item(),
                factors=dict(zip(FACTORS,err.mean(0).tolist())))


def trial(seed):
    tr=dataset(16,seed,0,(1,2))
    tests={"reserved_position":dataset(8,seed+10000,1,(1,2)),
           "unseen_speed":dataset(8,seed+20000,1,(3,))}
    a,v,y=(tr[k] for k in ("audio","vision","target"))
    yc,ys=y.mean(0),y.std(0,unbiased=False).clamp_min(1e-6)
    y=(y-yc)/ys
    base=fit(a,y)
    residual=y-predict(base,a)
    vc,vs=v.mean((0,1)),v.std((0,1),unbiased=False).clamp_min(.03)
    v=(v-vc)/vs
    modes=("static_0","static_1","static_2","unordered","mlp","odd_only","dual")
    models,costs,params={},{},{}
    for mode in modes:
        torch.manual_seed(seed)
        m=DualParity() if mode=="dual" else Relational() if mode=="odd_only" else MatchedMLP()
        start=time.process_time()
        models[mode]=train(m,view(v,mode),residual,seed)
        costs[mode]=time.process_time()-start
        params[mode]=sum(p.numel() for p in m.parameters())
    out={}
    for name,r in tests.items():
        truth=(r["target"]-yc)/ys
        b=predict(base,r["audio"])
        vt=(r["vision"]-vc)/vs
        rows={"audio":metrics(b,truth)}
        latents,timing={},{}
        with torch.no_grad():
            for mode,m in models.items():
                x=view(vt,mode)
                start=time.process_time()
                p,z=m(x)
                timing[mode]=time.process_time()-start
                rows[mode]=metrics(b+p,truth)
                latents[mode]=latent_stats(z)
                if mode in ("mlp","odd_only","dual"):
                    rev,_=m(view(vt.flip(1),mode))
                    expected=p*torch.tensor([-1.,-1.,1.,1.,1.])
                    rows[mode]["reversal_parity_mse"]=(rev-expected).square().mean().item()
                    # Reversal target is computed from paired factors, with
                    # identical audio and nuisance. Normalize with train scale.
                    raw=r["target"].clone()
                    raw[:,:2]-=2*r["factors"][:,:2]
                    rows[mode]["reversed_target_mse"]=metrics(b+rev,(raw-yc)/ys)["mse"]
            best=min(rows[m]["mse"] for m in modes if m.startswith("static_") or m=="unordered")
        out[name]=dict(rows=rows,latent=latents,inference_cpu=timing,count=len(truth),
                       dual_gain_static=1-rows["dual"]["mse"]/max(best,1e-12),
                       dual_gain_mlp=1-rows["dual"]["mse"]/max(rows["mlp"]["mse"],1e-12),
                       dual_gain_odd=1-rows["dual"]["mse"]/max(rows["odd_only"]["mse"],1e-12))
    p=out["reserved_position"]
    q=p["rows"]
    # Primary: beat static, odd-only, and stay within 5% of matched MLP.
    gate=p["dual_gain_static"]>=.30 and p["dual_gain_odd"]>=.20 and (
        q["dual"]["mse"]<=1.05*q["mlp"]["mse"]) and (
        p["latent"]["dual"]["effective_rank"]>=2.) and (
        q["dual"]["reversal_parity_mse"]<1e-10)
    return dict(test=out,parameters=params,training_cpu=costs,
                train_rows=len(a),gate=gate)


def run():
    torch.set_num_threads(1)
    results={}
    for seed in SEEDS:
        start=time.process_time()
        results[str(seed)]=trial(seed)
        results[str(seed)]["cpu"]=time.process_time()-start
    mean={}
    for split in ("reserved_position","unseen_speed"):
        rows=[r["test"][split]["rows"] for r in results.values()]
        mean[split]={k:dict(mse=statistics.mean(r[k]["mse"] for r in rows),
                        factors={f:statistics.mean(r[k]["factors"][f] for r in rows)
                                 for f in FACTORS}) for k in rows[0]}
    return dict(seeds=results,mean=mean,gate=all(r["gate"] for r in results.values()),
                python=platform.python_version(),torch=str(torch.__version__))


if __name__=="__main__":
    print(json.dumps(run(),indent=2,allow_nan=False))
