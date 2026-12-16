"""E8x: compensate for quantization in the displacement normal equations."""
import json
import platform
import time

import torch

from acceleration_crossing import design, fit, predict, quantize, scenes


def compensate(xy, step=.5, cross=True):
    history = xy[:, 0, :3]
    x = design(history).double()
    y = (xy[:, 0, 3]-history[:, 2]).double()
    q = step**2/12
    eye = torch.eye(2, dtype=x.dtype)
    noise = torch.kron(x.new_tensor([[2., -1.], [-1., 2.]]), eye)
    shared = torch.cat((torch.zeros_like(eye), -eye))
    gram = x.T@x/len(x) + q*noise
    rhs = x.T@y/len(x) + (q if cross else 0)*shared
    return torch.linalg.solve(gram, rhs).float()


def credit(gap):
    return torch.where(gap.abs() <= 1e-6, .5, (gap > 0).float())


def evaluate(xy, models):
    pixels, visible = quantize(xy)
    x = pixels[visible]
    final = x[:, :, 3]
    predictions = predict(x[:, :, :3], models)
    rows = {}
    for key in ("continuous", "rounded", "corrected", "no_cross", "velocity"):
        pred = predictions[key]
        direct = (pred-final).square().sum(-1)
        swapped = (pred-final.flip(1)).square().sum(-1)
        gap = swapped-direct
        rows[key] = dict(rmse=direct[:, 0].mean().sqrt().item(),
                         identity=credit(gap[:, 0]).mean().item(),
                         total=credit(gap[:, 0]).sum().item()/len(xy),
                         joint_total=credit(gap.sum(1)).sum().item()/len(xy))
    return dict(scores=rows, fused=int((~visible).sum()))


def trial(seed):
    xy, _ = scenes(4096, seed, False)
    start = time.process_time()
    models = dict(continuous=fit(xy)["three"], rounded=fit(quantize(xy)[0])["three"],
                  corrected=compensate(xy), no_cross=compensate(xy, cross=False))
    cost = time.process_time()-start
    normal = evaluate(scenes(1024, seed+10000)[0], models)
    shock = evaluate(scenes(1024, seed+10000, shock=1.)[0], models)
    s = normal["scores"]
    m = s["corrected"]
    passed = (m["rmse"] <= .8*s["continuous"]["rmse"]
              and m["rmse"] <= 1.05*s["rounded"]["rmse"]
              and m["total"] >= s["continuous"]["total"]+.05
              and m["total"] >= s["velocity"]["total"]-.02)
    return dict(normal=normal, shock=shock, gate=passed, fit_cpu=cost,
                matrices={k: v.tolist() for k, v in models.items()})


def run():
    torch.set_num_threads(1)
    seeds = {}
    for seed in (10501, 10502, 10503):
        start = time.process_time()
        seeds[str(seed)] = trial(seed)
        seeds[str(seed)]["cpu"] = time.process_time()-start
    return dict(experiment="E8x", seeds=seeds, coefficients=8,
                python=platform.python_version(), torch=str(torch.__version__))


if __name__ == "__main__":
    print(json.dumps(run(), indent=2, allow_nan=False))
