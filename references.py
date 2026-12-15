"""E2o: noisy external checks and block abstention."""
import json
import math
import platform
import time

import torch

from monitoring import BLOCK, calibrate, evaluate, scenarios, streams
from horizon import FourSteps
from motion import train_model, world


def alerts(answers, targets, draws, mode, n):
    i = torch.arange(n)
    sampled = answers.reshape(-1, BLOCK, 3)[:, i, torch.tensor([0, 2, 1])[i % 3]]
    ref = targets.reshape(-1, BLOCK)[:, :n]
    noise, change, copy = draws[:, :, :n]
    if mode != "exact":
        ref = (ref + (noise < 0.1) * (1 + (3 * change).long())) % 4
    if mode == "dependent":
        ref = torch.where(copy < 0.5, sampled, ref)
    return (sampled != ref).sum(1) >= math.ceil(n * (0.25 if mode == "exact" else 0.35))


def trial(seed, steps=500):
    model, images, test, _, cpu = train_model("diagonal", seed, steps, FourSteps(True, seed))
    _, train, _, _ = world(seed)
    with torch.no_grad():
        z = model.encoder(images)
        forecasts = torch.einsum("bi,aij->baj", z, model.pairs(model.weights))
    start = time.process_time()
    normal, bad, draws, _ = streams(seed, train, forecasts, z, 16)
    baseline = calibrate(torch.where(draws[:, :3] < 0.1, bad, normal))
    stream = streams(seed + 1000, test, forecasts, z, 64)
    draws = torch.rand(3, 8, 24, generator=torch.Generator().manual_seed(seed + 26000))
    report = dict(seed=seed, steps=steps, world_cpu=cpu, distinct=len(torch.unique(z, dim=0)),
                  parameters=sum(p.numel() for p in model.parameters()))
    for name, _, answers in scenarios(stream):
        if name not in ("stable", "shared"):
            continue
        policies = evaluate(answers, stream[-1], baseline, None)["policies"]
        result = dict(accuracy=policies["half"]["accuracy"])
        for n in (12, 24):
            for mode in ("exact", "noisy", "dependent"):
                result[f"{mode}_{n}"] = alerts(answers, stream[-1], draws, mode, n).tolist()
        report[name] = result
    report["cpu"] = time.process_time() - start
    return report


if __name__ == "__main__":
    print(json.dumps(dict(torch=str(torch.__version__), python=platform.python_version(),
                          runs=[trial(s) for s in range(250, 255)]), allow_nan=False))
