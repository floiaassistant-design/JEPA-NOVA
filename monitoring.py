"""E2n: unlabeled rotating checks on synthetic movement sources."""
import argparse
import json
import platform
import time

import torch
from torch.nn import functional as F

from horizon import FourSteps, successors
from motion import train_model, world
from uncertainty import design, votes

PAIRS = torch.tensor([[0, 1], [0, 2], [1, 2]])
BLOCK = 768
POLICIES = ("fixed", "rotate", "half")


def streams(seed, rows, forecasts, z, repeats):
    """Precompute normal and substituted proposals with paired scene draws."""
    _, _, _, actions, target = design(seed, rows, repeats)
    rng = torch.Generator().manual_seed(seed + 24000)
    order = torch.randperm(len(target), generator=rng)
    actions, target = actions[order], target[order]
    starts = rows[:, 0].unique()
    p = starts[torch.randint(len(starts), (len(target), 3, 3), generator=rng)]
    table = successors(rows, len(z))
    priority = torch.rand(len(target), 3, 4, generator=rng)
    observed = actions[:, None].expand_as(p).clone()

    def proposals():
        inferred = votes(forecasts, z, p, table[p, observed])
        return (F.one_hot(inferred, 4).sum(2) + priority).argmin(2)

    normal = proposals()
    observed[:, :, 0] = target[:, None]
    return normal, proposals(), torch.rand(len(target), 4, generator=rng), target


def scenarios(stream):
    normal, bad, draws, _ = stream
    age = (torch.arange(len(normal)) // BLOCK - 1).clamp_min(0)
    base = draws[:, :3] < 0.1
    yield "stable", None, torch.where(base, bad, normal)
    common = (age > 0) & (draws[:, 3] < 0.3)
    yield "shared", None, torch.where(base | common[:, None], bad, normal)
    for name, delta in (("step", 0.3 * (age > 0)), ("ramp", 0.05 * age)):
        for i in range(3):
            mask = base.clone()
            mask[:, i] = draws[:, i] < 0.1 + delta
            yield name + "ABC"[i], i, torch.where(mask, bad, normal)


def calibrate(answers):
    pairs = answers[:, PAIRS]
    return (pairs[:, :, 0] != pairs[:, :, 1]).double().mean(0)


def monitor(block, baseline, policy):
    n = BLOCK // 4 if policy == "half" else BLOCK // 2
    group = torch.arange(n) % (1 if policy == "fixed" else 3)
    samples = block[:n].gather(1, PAIRS[group])
    diff = (samples[:, 0] != samples[:, 1]).double()
    rates = diff.reshape(-1, int(group.max()) + 1).mean(0)
    change = rates - baseline[:len(rates)]
    if change.max() <= 0.10:
        return -1
    if policy == "fixed":
        return 3  # AB disagreement alone cannot identify the faulty member.
    # The least increased pair excludes the suspected source.
    return 2 - int(change.argmin())


def select(flag, n):
    i = torch.arange(n)
    if flag == -1:
        return i % 3
    if flag == 3:
        return torch.full_like(i, 2)
    return (flag + 1 + i % 2) % 3


def evaluate(answers, targets, baseline, faulty):
    report = {}
    blocks = answers.reshape(-1, BLOCK, 3)
    truth = targets.reshape(-1, BLOCK)[:, BLOCK // 2:]
    for policy in (*POLICIES, "none"):
        flags, accuracy = [], []
        for block, y in zip(blocks, truth):
            flag = -1 if policy == "none" else monitor(block[:BLOCK // 2], baseline, policy)
            flags.append(flag)
            choice = select(flag, len(y))
            pred = block[BLOCK // 2:][torch.arange(len(y)), choice]
            accuracy.append((pred == y).double().mean().item())
        report[policy] = dict(flags=flags, accuracy=accuracy)
    return dict(faulty=faulty, policies=report)


def reference_errors(answers, targets):
    # AB, AC, BC repeat. Select A, C, B from the respective pairs.
    idx = torch.arange(24)
    source = torch.tensor([0, 2, 1])[idx % 3]
    samples = answers.reshape(-1, BLOCK, 3)[:, idx, source]
    labels = targets.reshape(-1, BLOCK)[:, idx]
    return (samples != labels).sum(1).tolist()


def trial(seed, steps=500, reference=False):
    model, images, test, _, cpu = train_model("diagonal", seed, steps, FourSteps(True, seed))
    _, train, _, _ = world(seed)
    with torch.no_grad():
        z = model.encoder(images)
        forecasts = torch.einsum("bi,aij->baj", z, model.pairs(model.weights))
    start = time.process_time()
    normal, bad, draws, _ = streams(seed, train, forecasts, z, 16)
    baseline = calibrate(torch.where(draws[:, :3] < 0.1, bad, normal))
    calibration_cpu = time.process_time() - start
    start = time.process_time()
    stream = streams(seed + 1000, test, forecasts, z, 64)
    cases = {}
    for name, faulty, answers in scenarios(stream):
        cases[name] = evaluate(answers, stream[-1], baseline, faulty)
        if reference:
            cases[name]["reference_errors"] = reference_errors(answers, stream[-1])
    return dict(seed=seed, steps=steps, world_cpu=cpu, calibration_cpu=calibration_cpu,
                simulation_cpu=time.process_time() - start, baseline=baseline.tolist(),
                parameters=sum(w.numel() for w in model.parameters()),
                distinct=len(torch.unique(z, dim=0)), cases=cases)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reference", action="store_true")
    ref = parser.parse_args().reference
    first = 245 if ref else 240
    report = dict(python=platform.python_version(), torch=str(torch.__version__), device="cpu",
                  pairs=PAIRS.tolist(), runs=[trial(s, reference=ref) for s in range(first, first + 5)])
    print(json.dumps(report, separators=(",", ":"), allow_nan=False))
