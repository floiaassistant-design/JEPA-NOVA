"""E8t: does a learned linear map suffice for this motion law?"""
import json
import platform
import time

import torch

from identity_crossing import learn, scenes, score
from pixel_association import evaluate, render
from temporal_order import latent_stats


class Linear:
    def __init__(self, train):
        h = train["history"][:, 0]
        x = h[:, 1]-h[:, 0]
        y = train["future"][:, 0]-h[:, 1]
        self.matrix = torch.linalg.lstsq(x, y).solution

    def __call__(self, delta):
        y = delta@self.matrix
        return y, y


def stress(seed):
    r = scenes(1024, seed, True)
    g = torch.Generator().manual_seed(seed+50000)
    shift = 2*torch.rand(r["future"].shape, generator=g)-1
    r["future"] += shift
    r["clean"][:, :, 2] += shift
    label = r["label"]
    r["candidates"] = r["future"][torch.arange(len(label))[:, None],
                                   torch.stack((label, 1-label), 1)]
    return r


@torch.no_grad()
def compare(r, linear, neural):
    last = r["history"][:, :, 1]
    delta = last-r["history"][:, :, 0]
    change = linear(delta)[0]
    return dict(linear=score(last+change, r), neural=score(last+neural(delta)[0], r),
                geometry=score(last+2*delta, r), output_stats=latent_stats(change[:, 0]))


def trial(seed):
    tr = scenes(4096, seed, False)
    start = time.process_time()
    linear = Linear(tr)
    t = time.process_time()
    neural = learn(tr, seed)
    end = time.process_time()
    normal = compare(scenes(1024, seed+10000, True), linear, neural)
    changed = compare(stress(seed+30000), linear, neural)
    pixels = {}
    for key, offset in (("exact", 10000), ("near", 20000)):
        frames, truth = render(1024, seed+offset, key == "near")
        pixels[key] = {k: evaluate(model, frames, truth)
                       for k, model in (("linear", linear), ("neural", neural))}
    s = normal["linear"]
    passed = (s["accuracy"] >= .95 and s["accuracy"] >= normal["geometry"]["accuracy"]-.02
              and s["both"] >= .90 and s["nrmse"] <= .15
              and s["rmse"] <= .75*normal["neural"]["rmse"])
    return dict(normal=normal, changed=changed, pixels=pixels, matrix=linear.matrix.tolist(),
                linear_cpu=t-start, neural_cpu=end-t, gate=passed)


def run():
    torch.set_num_threads(1)
    seeds = {}
    for seed in (10201, 10202, 10203):
        start = time.process_time()
        seeds[str(seed)] = trial(seed)
        seeds[str(seed)]["cpu"] = time.process_time()-start
    return dict(experiment="E8t", seeds=seeds, parameters=dict(linear=4, neural=82),
                ambiguous_constant_brier=.25, python=platform.python_version(),
                torch=str(torch.__version__))


if __name__ == "__main__":
    print(json.dumps(run(), indent=2, allow_nan=False))
