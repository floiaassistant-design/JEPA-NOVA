"""E8f: spatially shared correlation, controlled transfer."""
import platform
import json
import time
import torch
from torch import nn
from dual_parity import dataset, train, metrics, MatchedMLP, DualParity, view
from temporal_order import Relational, latent_stats
from crossmodal_forecast import fit, predict

def data(groups,seed,speeds,scale=1.):
    a=dataset(groups,seed,0,speeds)
    b=dataset(groups,seed,1,speeds)
    out={k:torch.cat((a[k],b[k])) for k in a}
    old=out["factors"].clone()
    out["vision"] += torch.nn.functional.one_hot(out["vision"].argmax(-1),48)*(old[:,3,None,None]*(scale-1))
    out["factors"][:,3:]*=scale
    out["target"]+=out["factors"]-old
    return out

class Correlation(nn.Module):
    def __init__(self,correlate=True, *, center=False, gain=1):
        super().__init__()
        self.correlate=correlate
        self.center=center
        self.gain=gain
        self.encoder=nn.Linear(1,4)
        self.hidden=nn.Linear(36,16)
        self.head=nn.Linear(16,5)
    def forward(self,x):
        z=torch.tanh(self.encoder(x.reshape(-1,3,6,8,1)))
        pooled=z.mean((1,2,3))
        if self.correlate:
            if self.center:
                z=z-z.mean((2,3),keepdim=True)
            c=self.gain*torch.stack([(z[:,:-1]*torch.roll(z[:,1:],-k,dims=3)).mean((1,2,3)) for k in range(8)],1)
        else:
            c=z.new_zeros(len(z),8,4)
        h=torch.tanh(self.hidden(torch.cat((c.flatten(1),pooled),1)))
        return self.head(h),h

def geometry(v):
    p=v.argmax(-1)%8
    s=((p[:,1:]-p[:,:-1]+4)%8-4).float().mean(1)
    i=v.amax(-1).mean(1)-.025
    return torch.stack((s.sign(),s,s.abs(),i,s.abs()*i),1)

def trial(seed, extra=()):
    tr=data(12,seed,(1,3))
    splits={"known":data(6,seed+10000,(1,3)),
            "interpolation":data(6,seed+20000,(2,)),
            "intensity":data(6,seed+30000,(1,3),1.1/.9)}
    mixed=splits["intensity"]
    high=mixed["factors"][:,3] > .9
    splits["intensity_1.1"]={k:v[high] for k,v in mixed.items()}
    a,v,y=(tr[k] for k in ("audio","vision","target"))
    yc,ys=y.mean(0),y.std(0,unbiased=False).clamp_min(1e-6)
    y=(y-yc)/ys
    base=fit(a,y)
    residual=y-predict(base,a)
    models={}; costs={}; params={}
    for name,cls in [("mlp",MatchedMLP),("dual",DualParity),("odd",Relational),("static_1",MatchedMLP),("corr",Correlation),("no_corr",lambda:Correlation(False)),*extra]:
        torch.manual_seed(seed)
        m=cls()
        t=time.process_time()
        models[name]=train(m,view(v,name),residual,seed)
        costs[name]=time.process_time()-t
        params[name]=sum(p.numel() for p in m.parameters())
    geom=fit(geometry(v),residual)
    out={}
    for name,r in splits.items():
        truth=(r["target"]-yc)/ys
        b=predict(base,r["audio"])
        scores={"audio":metrics(b,truth),"geometry":metrics(b+predict(geom,geometry(r["vision"])),truth)}
        ranks={}; invariance={}
        with torch.no_grad():
            for k,m in models.items():
                p,z=m(view(r["vision"],k))
                scores[k]=metrics(b+p,truth)
                ranks[k]=latent_stats(z)
                shifted=r["vision"].reshape(-1,3,6,8).roll(1,-1).reshape(-1,3,48)
                invariance[k]=(p-m(view(shifted,k))[0]).square().mean().item()
        out[name]={"scores":scores,"latents":ranks,"translation_mse":invariance,"rows":len(truth)}
    s=out["known"]["scores"]
    return dict(splits=out,parameters=params,training_cpu=costs,train_rows=len(a),gate=s["corr"]["mse"]<=.8*min(s["dual"]["mse"],s["static_1"]["mse"],s["no_corr"]["mse"]) and out["known"]["latents"]["corr"]["effective_rank"]>=2)

def run():
    torch.set_num_threads(1)
    results={}
    for seed in (9301,9302,9303):
        t=time.process_time()
        results[str(seed)]=trial(seed)
        results[str(seed)]["cpu"]=time.process_time()-t
    return {"python":platform.python_version(),"seeds":results,"torch":str(torch.__version__)}

if __name__=="__main__":
    print(json.dumps(run(),indent=2,allow_nan=False))
