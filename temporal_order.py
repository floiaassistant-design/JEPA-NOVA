"""E8d: exact static marginal balance and learned temporal relations."""
import json
import platform
import statistics
import time

import torch
from torch import nn
from learned_vision import Residual, train_network
from crossmodal_forecast import fit, predict

SEEDS = (9101, 9102, 9103)
STEPS = 300
DIRECTION_CODE = torch.tensor([1., -1., .8, -.8, 1.2])


def dataset(groups, seed):
    """Enumerate both directions and all positions within each nuisance group."""
    g = torch.Generator().manual_seed(seed)
    bank = .05 * torch.rand(groups, 48, 48, generator=g)
    bank += .9 * torch.eye(48)
    pos = torch.arange(48)
    direction = torch.tensor([-1, 1])
    indices = (pos[:, None, None] // 8)*8 + (
        pos[:, None, None] % 8 + direction[None, :, None] *
        torch.tensor([-1, 0, 1])[None, None, :]) % 8
    v = bank[:, indices].reshape(-1, 3, 48)
    a = torch.randn(groups, 15, generator=g)
    nuisance = .05 * torch.randn(groups, 5, generator=g)
    y = .5*a[:, None, None, :5] + nuisance[:, None, None, :] + (
        direction[None, None, :, None]*DIRECTION_CODE)
    y = y.expand(-1, 48, -1, -1).reshape(-1, 5)
    a = a[:, None, None, :].expand(-1, 48, 2, -1).reshape(-1, 15)
    return dict(audio=a, vision=v, target=y,
                direction=direction.repeat(groups*48))


def static_view(v, index):
    image = v.mean(1, keepdim=True) if index == "mean" else v[:, index:index+1]
    return image.expand(-1, 3, -1).reshape(-1, 144)


class Relational(nn.Module):
    """Shared frame projection, learned antisymmetric bilinear interaction."""
    def __init__(self):
        super().__init__()
        self.frame = nn.Linear(48, 8, bias=False)
        self.latent = nn.Linear(64, 8, bias=False)
        self.head = nn.Linear(8, 5, bias=False)

    def forward(self, x):
        z = self.frame(x.reshape(-1, 3, 48))
        outer = z[:, :-1, :, None] * z[:, 1:, None, :]
        cross = (outer - outer.transpose(-1, -2)).mean(1)
        h = torch.tanh(self.latent(cross.flatten(1)))
        return self.head(h), h


def train_relation(x, target, seed):
    torch.manual_seed(seed)
    model = Relational()
    opt = torch.optim.Adam(model.parameters(), lr=.003)
    g = torch.Generator().manual_seed(seed+10000)
    for _ in range(STEPS):
        idx = torch.randint(len(x), (128,), generator=g)
        loss = (model(x[idx])[0]-target[idx]).square().mean()
        opt.zero_grad()
        loss.backward()
        opt.step()
    return model.eval()


def mse(a, b):
    return (a-b).square().mean().item()


def latent_stats(z):
    centered = z-z.mean(0)
    eig = torch.linalg.eigvalsh(centered.T@centered/len(z)).clamp_min(0)
    p = eig/eig.sum().clamp_min(1e-12)
    return dict(dispersion=eig.mean().item(),
                effective_rank=(-(p*p.clamp_min(1e-12).log()).sum()).exp().item(),
                active=int((z.std(0, unbiased=False)>.05).sum().item()))


def trial(seed):
    train, test = dataset(32, seed), dataset(12, seed+10000)
    a, v, y = (train[k] for k in ("audio","vision","target"))
    yc, ys = y.mean(0), y.std(0,unbiased=False).clamp_min(1e-6)
    y = (y-yc)/ys
    truth = (test["target"]-yc)/ys
    baseline = fit(a,y)
    base = predict(baseline,test["audio"])
    residual = y-predict(baseline,a)
    ac, ass = a.mean(0), a.std(0,unbiased=False).clamp_min(1e-6)
    vc, vs = v.mean((0,1)), v.std((0,1),unbiased=False).clamp_min(.03)
    v, vt = (v-vc)/vs, (test["vision"]-vc)/vs
    scores = dict(audio_ridge=mse(base,truth))
    latents, counts = {}, {}
    audio = train_network((a-ac)/ass,residual,False,seed)
    flat = v.reshape(-1,144)
    ft = vt.reshape(-1,144)
    linear = fit(flat,residual)
    scores["vision_linear"] = mse(base+predict(linear,ft),truth)
    with torch.no_grad():
        scores["audio_neural"] = mse(base+audio((test["audio"]-ac)/ass)[0],truth)
    for index in (0,1,2,"mean","ordered","relation"):
        if index=="relation":
            model = train_relation(flat,residual,seed)
        else:
            x = flat if index=="ordered" else static_view(v,index)
            model = train_network(x,residual,True,seed)
        name = str(index) if index in ("ordered","relation") else "static_"+str(index)
        with torch.no_grad():
            x = ft if index in ("ordered","relation") else static_view(vt,index)
            pred, z = model(x)
            scores[name] = mse(base+pred,truth)
            counts[name] = sum(p.numel() for p in model.parameters())
            latents[name] = latent_stats(z)
            if index in ("ordered","relation"):
                rev = model(vt.flip(1).reshape(-1,144))[0]
                perm = torch.randperm(len(vt), generator=torch.Generator().manual_seed(seed+20000))
                scrambled = model(ft[perm])[0]
                scores[name+"_reversed"] = mse(base+rev,truth)
                scores[name+"_permuted"] = mse(base+scrambled,truth)
                latents[name]["reverse_prediction_correlation"] = (
                    (pred*rev).mean()/((pred.square().mean()*rev.square().mean()).sqrt().clamp_min(1e-12))).item()
    best_static = min(scores[k] for k in ("static_0","static_1","static_2","static_mean"))
    checks = {}
    for mode in ("ordered","relation"):
        refs = [best_static,scores["audio_ridge"],scores["audio_neural"],
                scores[mode+"_reversed"],scores[mode+"_permuted"]]
        checks[mode] = dict(min_gain=min(1-scores[mode]/max(v,1e-12) for v in refs),
                            pass_gate=all(scores[mode]<=.7*v for v in refs)
                            and latents[mode]["dispersion"]>=.01)
    return dict(scores=scores,latents=latents,parameters=counts,checks=checks,
                train_rows=len(a),test_rows=len(truth))


def run():
    torch.set_num_threads(1)
    rows = {}
    for seed in SEEDS:
        start = time.process_time()
        rows[str(seed)] = trial(seed)
        rows[str(seed)]["cpu"] = time.process_time()-start
    return dict(seeds=rows,mean={k:statistics.mean(v["scores"][k] for v in rows.values())
                               for k in next(iter(rows.values()))["scores"]},
                gates={k:all(v["checks"][k]["pass_gate"] for v in rows.values())
                       for k in ("ordered","relation")},
                python=platform.python_version(),torch=str(torch.__version__))


if __name__=="__main__":
    print(json.dumps(run(),indent=2,allow_nan=False))
