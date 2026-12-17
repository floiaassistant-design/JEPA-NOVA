"""E14c: invariant signed pooling, no lag identity in predictor."""
import json
import platform
import resource
import time

import torch
from torch import nn
from nova_sync14 import N, render, stats, fit, accuracy
from nova_lag14 import REGIMES, scene, correlations, controls, decode

SEEDS = (2001, 2002, 2003, 2004, 2005)
ARMS = ("raw", "indexed", "max", "shared")


def features(past, arm):
    image, x, y = past
    if arm == "raw":
        return torch.cat((image, x, y), 1)
    return torch.cat((image, correlations(past)), 1)


def signed_max(c):
    m = c.abs()
    mask = m == m.amax(1, keepdim=True)
    return (c * mask).sum(1, keepdim=True) / mask.sum(1, keepdim=True)


class Predictor(nn.Module):
    def __init__(self, arm):
        super().__init__()
        self.arm = arm
        dim = {"raw": 56, "indexed": 13, "max": 9, "shared": 9}[arm]
        self.head = nn.Sequential(nn.Linear(dim, 48), nn.SiLU(),
                                  nn.Linear(48, 32), nn.SiLU(), nn.Linear(32, 6))
        if arm == "shared":
            self.t = nn.Parameter(torch.tensor(2.))

    def temperature(self):
        return 1 + nn.functional.softplus(self.t)

    def forward(self, v):
        if self.arm in ("max", "shared"):
            c = v[:, N:]
            pooled = signed_max(c) if self.arm == "max" else (
                (self.temperature()*c.abs()).softmax(1)*c).sum(1, keepdim=True)
            v = torch.cat((v[:, :N], pooled), 1)
        return self.head(v)


def trial(seed):
    train, future, _, _ = scene(seed, 4096, .35)
    tests = {k: scene(seed+o, 2048, n, u, i)
             for k, (o, n, u, i) in REGIMES.items()}
    torch.manual_seed(seed)
    encoder = nn.Sequential(nn.Linear(N, 16), nn.SiLU(), nn.Linear(16, 6))
    auto = nn.Sequential(encoder, nn.Linear(6, N))
    fit(auto, train[0], train[0], 200, seed)
    encoder.requires_grad_(False)
    target = encoder(future)
    gallery = encoder(render(torch.arange(N)))
    row = dict(seed=seed, target=stats(target),
               encoder_params=sum(p.numel() for p in encoder.parameters()),
               auto_params=sum(p.numel() for p in auto.parameters()),
               controls={k: controls(p, d, t, seed+REGIMES[k][0])
                         for k, (p, _, d, t) in tests.items()})
    for arm in ARMS:
        torch.manual_seed(seed+500)
        net = Predictor(arm)
        start = time.process_time()
        fit(net, features(train, arm), target, 400, seed+600)
        net.requires_grad_(False)
        result = dict(params=sum(p.numel() for p in net.parameters()),
                      fit_cpu=time.process_time()-start)
        if arm == "shared":
            result["temperature"] = float(net.temperature())
        with torch.no_grad():
            for k, (p, _, dest, turn) in tests.items():
                start = time.process_time()
                z = net(features(p, arm))
                pred, direction = decode(z, gallery, p[0].argmax(1))
                elapsed = time.process_time()-start
                result[k] = dict(direction=accuracy(direction, turn),
                                 destination=accuracy(pred, dest),
                                 cpu=elapsed, **stats(z))
        row[arm] = result
    return row


def check(row, arm):
    a = row[arm]
    gain = a["unseen"]["direction"]-row["indexed"]["unseen"]["direction"]
    gaps = {k: a[k]["direction"]-row["controls"][k]["analytic"]["direction"]
            for k in ("noisy", "unseen")}
    standard = a["standard"]["destination"]-row["raw"]["standard"]["destination"]
    independent = a["independent"]["direction"]
    latent_ok = row["target"]["rank"] >= 2 and all(
        a[k]["rank"] >= 2 and a[k]["variance"] >= .01*row["target"]["variance"]
        for k in gaps)
    passed = (gain >= .05 and min(gaps.values()) >= -.02
              and standard >= -.02 and .45 <= independent <= .55
              and latent_ok and a["params"] <= row["indexed"]["params"])
    return dict(gain_unseen=gain, gaps=gaps, standard_delta=standard,
                independent=independent, latent_ok=latent_ok, passed=bool(passed))


def run():
    torch.set_num_threads(1)
    start = time.process_time()
    rows = [trial(seed) for seed in SEEDS]
    checks = {a: [check(r, a) for r in rows] for a in ("shared", "max")}
    cpu = time.process_time()-start
    return dict(experiment="E14c", rows=rows, checks=checks,
                criteria={a: sum(c["passed"] for c in cs) >= 4 and cpu <= 30
                          for a, cs in checks.items()},
                cpu=cpu, peak_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
                python=platform.python_version(), torch=str(torch.__version__))


if __name__ == "__main__":
    print(json.dumps(run(), indent=2))
