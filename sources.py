"""E2l: persistent source errors and non-bijective movement dictionaries."""
from itertools import product
import json
import platform
import time

import torch
from torch.nn import functional as F

from horizon import FourSteps, successors
from language import state_scores
from motion import train_model, world
from uncertainty import DICTS, design, metrics, votes

ALIASES = torch.tensor([d for d in product(range(4), repeat=4) if len(set(d)) == 3])


def consult(proposals, target):
    a, repeat, b, c = proposals.T
    results = {}
    for key, other in (("single", a), ("repeat", repeat), ("second", b), ("third", b)):
        agree = a == other
        answer = a
        queries = 1. if key == "single" else 2.
        if key == "third":
            queries += (~agree).double().mean().item()
            answer = torch.where(agree, a, c)
            agree = agree | (a == c) | (b == c)
        wrong = agree & (answer != target)
        results[key] = dict(coverage=agree.double().mean().item(),
                            errors=wrong.double().mean().item(),
                            risk=wrong.sum().item() / agree.sum().item() if agree.any() else None,
                            sources=queries)
    return results


def source_trials(seed, train, table, forecasts, z, repeats):
    query, _, _, actions, target = design(seed, train, repeats)
    rng = torch.Generator().manual_seed(seed + 18000)
    starts = train[:, 0].unique()
    p = starts[torch.randint(len(starts), (len(query), 4, 3), generator=rng)]
    a, independent, c, copy = torch.rand(4, len(query), generator=rng)
    results = {}
    for rho in (0., 0.5, 1.):
        b = torch.where(copy < rho, a, independent)
        corrupt = torch.stack((a, a, b, c), 1) < 0.2
        observed = actions[:, None].expand_as(p).clone()
        observed[:, :, 0] = torch.where(corrupt, target[:, None], actions[:, :1])
        inferred = votes(forecasts, z, p, table[p, observed])
        # Each source proposes the least represented direction. Break ties
        # by a shared random priority independent of the hidden dictionary.
        counts = F.one_hot(inferred, 4).sum(2)
        priority = torch.rand(len(query), 1, 4, generator=torch.Generator().manual_seed(seed + 19000))
        proposals = (counts + priority).argmin(2)
        results[str(rho)] = consult(proposals, target)
    return results


def evidence(dictionaries, verbs, observed, query, odds=97.):
    """Unnormalized masses for each possible answer, uniform within family."""
    counts = (dictionaries[:, verbs] == observed).sum(-1).T
    mass = odds ** counts.double()
    out = mass.new_zeros((len(query), 4))
    return out.scatter_add_(1, dictionaries[:, query].T, mass) / len(dictionaries)


def normalize(mass):
    return mass / mass.sum(1, keepdim=True)


def verify(mass, direct):
    probs = normalize(mass)
    ask = probs.amax(1) < 0.8
    update = 1 + 96 * F.one_hot(direct, 4) * ask[:, None]
    return normalize(mass * update), ask


def synonym_trials(seed, family, train, table, forecasts, z, scores, repeats):
    truth = family.repeat_interleave(4 * repeats, 0)
    query = torch.arange(4).repeat_interleave(repeats).repeat(len(family))
    verbs = (query[:, None] + torch.arange(1, 4)) % 4
    target = truth.gather(1, query[:, None]).flatten()
    rng = torch.Generator().manual_seed(seed + 20000)
    starts = train[:, 0].unique()
    p = starts[torch.randint(len(starts), (len(query), 4), generator=rng)]
    actions = torch.cat((truth.gather(1, verbs), target[:, None]), 1)
    observed = votes(forecasts, z, p, table[p, actions])
    strict = evidence(DICTS, verbs, observed[:, :3], query)
    aliases = evidence(ALIASES, verbs, observed[:, :3], query)
    checked, ask = verify(strict + aliases, observed[:, 3])
    direct = observed[:, 3]
    baseline = dict(direction=(direct == target).double().mean().item(),
                    state=scores[target, direct].double().mean().item(),
                    changed=(checked.argmax(1) != direct).double().mean().item())
    return dict(episodes=len(query), requested=ask.double().mean().item(), direct=baseline,
                strict=metrics(normalize(strict), target, scores),
                alias_only=metrics(normalize(aliases), target, scores),
                mixture=metrics(normalize(strict + aliases), target, scores),
                checked=metrics(checked, target, scores))


def trial(seed, steps=500, repeats=64, synonym_repeats=8):
    model, images, test, _, cpu = train_model("diagonal", seed, steps, FourSteps(True, seed))
    _, train, _, _ = world(seed)
    with torch.no_grad():
        z = model.encoder(images)
        forecasts = torch.einsum("bi,aij->baj", z, model.pairs(model.weights))
    scores = state_scores(test, z, forecasts)
    table = successors(train, len(z))
    start = time.process_time()
    sources = source_trials(seed, train, table, forecasts, z, repeats)
    source_cpu = time.process_time() - start
    start = time.process_time()
    families = {name: synonym_trials(seed, family, train, table, forecasts, z, scores, synonym_repeats)
                for name, family in (("bijective", DICTS), ("synonyms", ALIASES))}
    return dict(seed=seed, steps=steps, world_cpu=cpu, source_cpu=source_cpu,
                synonym_cpu=time.process_time() - start, source_episodes=96 * repeats,
                parameters=sum(w.numel() for w in model.parameters()),
                distinct=len(torch.unique(z, dim=0)), sources=sources, **families)


if __name__ == "__main__":
    report = dict(python=platform.python_version(), torch=str(torch.__version__), device="cpu",
                  runs=[trial(s) for s in range(210, 215)])
    print(json.dumps(report, indent=2, allow_nan=False))
