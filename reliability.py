"""E2m: allocate checks using held-out reliability estimates."""
import argparse
import json
import platform
import time

import torch
from torch.nn import functional as F

from horizon import FourSteps, successors
from language import state_scores
from motion import train_model, world
from sources import ALIASES, evidence, normalize
from uncertainty import DICTS, design, metrics, votes


def proposals(seed, rows, forecasts, z, repeats, shifted=False, c_only=False):
    _, _, _, actions, target = design(seed, rows, repeats)
    n = len(target)
    rng = torch.Generator().manual_seed(seed + 21000)
    starts = rows[:, 0].unique()
    p = starts[torch.randint(len(starts), (n, 3, 3), generator=rng)]
    context = torch.arange(n) % 2
    regime = context ^ int(shifted)
    a, b, c, copy = torch.rand(4, n, generator=rng)
    rate = 0.1 + 0.2 * regime
    b = torch.where(copy < 0.85 * regime, a, b)
    c_rate = rate if c_only else 0.4 - rate
    bad = torch.stack((a < rate, b < rate, c < c_rate), 1)
    observed = actions[:, None].expand_as(p).clone()
    observed[:, :, 0] = torch.where(bad, target[:, None], actions[:, :1])
    table = successors(rows, len(z))
    inferred = votes(forecasts, z, p, table[p, observed])
    counts = F.one_hot(inferred, 4).sum(2)
    answers = (counts + torch.rand(n, 1, 4, generator=rng)).argmin(2)
    return context, answers, target


def bins(context, ab):
    return 2 * context + (ab[:, 0] != ab[:, 1]).long()


def calibrate(context, answers, target):
    groups = bins(context, answers[:, :2])
    correct = (answers == target[:, None]).double()
    # Beta(1,1) smoothing, including empty cells.
    successes = torch.zeros(4, 3, dtype=torch.double).index_add_(0, groups, correct)
    counts = groups.bincount(minlength=4)
    return (successes + 1) / (counts[:, None] + 2), counts


def allocate(context, ab, rates, seed):
    local = rates[bins(context, ab)]
    best, choice = local[:, :2].max(1)
    gain = (local[:, 2] - best).clamp_min(0)
    disagreement = (ab[:, 0] != ab[:, 1]).double()
    rng = torch.Generator().manual_seed(seed)
    permutation = torch.randperm(len(ab), generator=rng)
    masks = {}
    for key, priority in (("random", torch.zeros_like(gain)),
                          ("disagreement", disagreement), ("estimated", gain)):
        order = permutation[priority[permutation].argsort(descending=True, stable=True)]
        mask = torch.zeros_like(choice, dtype=torch.bool)
        mask[order[:len(ab) // 4]] = True
        masks[key] = mask
    return choice, local.argmax(1), masks


def compare(context, answers, target, rates, seed):
    choice, checked, masks = allocate(context, answers[:, :2], rates, seed)
    ix = torch.arange(len(target))
    correct = answers == target[:, None]
    result = {k: correct[:, i].double().mean().item() for i, k in enumerate("ABC")}
    result["base"] = correct[ix, choice].double().mean().item()
    for key, mask in masks.items():
        final = torch.where(mask, checked, choice)
        result[key] = dict(accuracy=correct[ix, final].double().mean().item(),
                           checks=mask.sum().item(), used=(final == 2).sum().item(),
                           agreements=(mask & (answers[:, 0] == answers[:, 1])).sum().item())
    return result


def noisy_verbs(seed, family, train, z, forecasts, scores, repeats=8):
    truth = family.repeat_interleave(4 * repeats, dim=0)
    query = torch.arange(4).repeat_interleave(repeats).repeat(len(family))
    other = (query[:, None] + torch.arange(1, 4)) % 4
    target = truth.gather(1, query[:, None]).flatten()
    rng = torch.Generator().manual_seed(seed + 23000)
    starts = train[:, 0].unique()
    p = starts[torch.randint(len(starts), (len(query), 7), generator=rng)]
    clean = torch.cat((truth.gather(1, other), target[:, None].expand(-1, 4)), 1)
    noise = (torch.rand(p.shape, generator=rng) < 0.2) * torch.randint(1, 4, p.shape, generator=rng)
    table = successors(train, len(z))
    obs = votes(forecasts, z, p, table[p, (clean + noise) % 4])
    pristine = votes(forecasts, z, p[:, :3], table[p[:, :3], clean[:, :3]])
    direct = 12. ** F.one_hot(obs[:, 3:], 4).double()
    result = dict(episodes=len(query), single=metrics(normalize(direct[:, 0]), target, scores),
                  four=metrics(normalize(direct.prod(1)), target, scores))
    for key, indirect, odds in (("mixed", obs[:, :3], 12.), ("clean_context", pristine, 97.)):
        prior = sum(evidence(d, other, indirect, query, odds=odds) for d in (DICTS, ALIASES))
        result[key] = metrics(normalize(prior * direct[:, 0]), target, scores)
    return result


def trial(seed, steps=500, repeats=64, verb_repeats=8):
    model, images, test, _, cpu = train_model("diagonal", seed, steps, FourSteps(True, seed))
    _, train, _, _ = world(seed)
    with torch.no_grad():
        z = model.encoder(images)
        forecasts = torch.einsum("bi,aij->baj", z, model.pairs(model.weights))
    scores = state_scores(test, z, forecasts)
    start = time.process_time()
    rates, counts = calibrate(*proposals(seed, train, forecasts, z, repeats // 4))
    result = dict(seed=seed, steps=steps, world_cpu=cpu, distinct=len(torch.unique(z, dim=0)),
                  parameters=sum(w.numel() for w in model.parameters()), rates=rates.tolist(),
                  counts=counts.tolist(), episodes=96 * repeats)
    for shift, name in enumerate(("stable", "shifted")):
        data = proposals(seed + 1000, test, forecasts, z, repeats, bool(shift))
        result[name] = compare(*data, rates, seed + 22000)
    result["source_cpu"] = time.process_time() - start
    start = time.process_time()
    for name, family in (("bijective", DICTS), ("synonyms", ALIASES)):
        result[name] = noisy_verbs(seed, family, train, z, forecasts, scores, verb_repeats)
    result["verb_cpu"] = time.process_time() - start
    return result


def detect_swap(context, ab, counts):
    freq = counts.reshape(2, 2).double()
    expected = freq[:, 1] / freq.sum(1)
    disagreement = (ab[:, 0] != ab[:, 1]).double()
    seen = torch.stack([disagreement[context == i].mean() for i in range(2)])
    cost = (seen - expected).square().sum()
    return int((seen - expected.flip(0)).square().sum() < cost)


def drift_trial(seed, steps=500):
    model, images, test, _, cpu = train_model("diagonal", seed, steps, FourSteps(True, seed))
    _, train, _, _ = world(seed)
    with torch.no_grad():
        z = model.encoder(images)
        forecasts = torch.einsum("bi,aij->baj", z, model.pairs(model.weights))
    start = time.process_time()
    calibration = proposals(seed, train, forecasts, z, 16)
    rates, counts = calibrate(*calibration)
    ctx, answers, truth = calibration
    correct = (answers == truth[:, None]).double()
    best = torch.stack([correct[ctx == i].mean(0).argmax() for i in range(2)])
    result = dict(seed=seed, steps=steps, world_cpu=cpu, distinct=len(torch.unique(z, dim=0)),
                  parameters=sum(w.numel() for w in model.parameters()), best=best.tolist())
    for name in ("stable", "shifted", "c_only"):
        context, answers, target = proposals(seed + 1000, test, forecasts, z, 64,
                                             name == "shifted", name == "c_only")
        swap = detect_swap(context[:256], answers[:256, :2], counts)
        context, answers, target = context[256:], answers[256:], target[256:]
        record = {"swap": swap}
        for key, index in (("fixed", context), ("corrected", context ^ swap)):
            strategies = compare(index, answers, target, rates, seed + 22000)
            direct = answers[torch.arange(len(target)), best[index]]
            record[key] = dict(estimated=strategies["estimated"]["accuracy"],
                               disagreement=strategies["disagreement"]["accuracy"],
                               direct=(direct == target).double().mean().item())
        result[name] = record
    result["cpu"] = time.process_time() - start
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--drift", action="store_true")
    args = parser.parse_args()
    report = dict(python=platform.python_version(), torch=str(torch.__version__), device="cpu",
                  runs=([drift_trial(s) for s in range(230, 235)] if args.drift else
                        [trial(s) for s in range(220, 225)]))
    print(json.dumps(report, indent=2, allow_nan=False))
