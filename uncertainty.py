"""E2k: infer a missing command by marginalizing over four-word dictionaries."""
from itertools import permutations
import argparse
import json
import platform
import time

import torch
from torch.nn import functional as F

from context import fit
from crossed import CompactReader, POSITIONS, corpus, crossed_phrases
from experiment import MOVES, SIDE
from grounding import augmented
from horizon import FourSteps, successors
from language import TEST, state_scores
from motion import train_model, world
from stability import UNSEEN
from transfer import score

WORDS = ("naler", "piver", "sumer", "tolver")
DICTS = torch.tensor(list(permutations(range(4))))


def design(seed, train, repeats=64):
    truth = DICTS.repeat_interleave(4 * repeats, dim=0)
    query = torch.arange(4).repeat_interleave(repeats).repeat(len(DICTS))
    others = (query[:, None] + torch.arange(1, 4)) % 4
    starts = train[:, 0].unique()
    rng = torch.Generator().manual_seed(seed + 16000)
    p = starts[torch.randint(len(starts), others.shape, generator=rng)]
    return query, others, p, truth.gather(1, others), truth.gather(1, query[:, None]).flatten()


def geometry(pairs):
    """Four translated coordinate pairs per scene, no learned parameters."""
    dx, dy = torch.tensor(MOVES).T
    x = (pairs[:, None] % SIDE + dx[:, None]) % SIDE
    y = (pairs[:, None] // SIDE + dy[:, None]) % SIDE
    return (x + SIDE * y).sort(-1).values


def votes(predictions, states, p, q):
    error = (predictions[p] - states[q].unsqueeze(-2)).square().sum(-1)
    return error.argmin(-1)


def posterior(query, verbs, actions, odds=97.0):
    # A missing vote (-1) adds no evidence. Common likelihood factors cancel.
    matches = (DICTS[:, verbs] == actions).sum(-1).T
    mass = odds ** matches.double()
    indicators = F.one_hot(DICTS[:, query].T, 4).double()
    return torch.bmm(mass[:, None], indicators).squeeze(1) / mass.sum(1, keepdim=True)


def metrics(probs, target, scores):
    confidence = probs.amax(1)
    top = probs == confidence[:, None]
    decision = top.double() / top.sum(1, keepdim=True)
    correct = decision.gather(1, target[:, None]).flatten()
    return dict(direction=correct.mean().item(),
                state=(scores[target] * decision).sum(1).mean().item(),
                confidence=confidence.mean().item(),
                abstain=(confidence < 0.8).double().mean().item(),
                bits=-(probs * probs.log2()).sum(1).mean().item(),
                brier=(probs - F.one_hot(target, 4)).square().sum(1).mean().item())


def assess(design_data, table, predictions, states, scores):
    query, verbs, p, actions, target = design_data
    inferred = votes(predictions, states, p, table[p, actions])
    wrong = votes(predictions, states, p[:, 0], table[p[:, 0], target])
    cases = {str(n): (verbs[:, :n], inferred[:, :n]) for n in range(4)}
    cases["conflict"] = (torch.cat((verbs, verbs[:, :1]), 1),
                         torch.cat((inferred, wrong[:, None]), 1))
    cases["silent"] = (verbs, torch.cat((wrong[:, None], inferred[:, 1:]), 1))
    return {name: metrics(posterior(query, v, a), target, scores)
            for name, (v, a) in cases.items()}


def marker_groups():
    hidden, marked = augmented(marker=False), augmented()
    # Duplicate both controls so all three have identical index ranges.
    # Each augmented sentence occurs once per treatment in the mixture.
    return {"hidden": [g * 2 for g in hidden], "marked": [g * 2 for g in marked],
            "mixed": [a + b for a, b in zip(hidden, marked)]}


def marker_trials(seed, train, z, forecasts, scores, steps):
    base = corpus()
    results = {}
    for name, groups in marker_groups().items():
        torch.manual_seed(seed + 12000)
        start = time.process_time()
        reader = CompactReader(base, seed + 13000, two=True)
        fit(reader, train, z, forecasts, seed, steps, groups)
        result = dict(cpu=time.process_time() - start,
                      parameters=sum(p.numel() for p in reader.parameters()))
        reader.eval()
        for key, cues in (("extra", UNSEEN[-1:]), ("ordinary", (UNSEEN[0], *UNSEEN[2:]))):
            values = [score(reader, crossed_phrases(TEST, cue, pos, extra=key == "extra"), scores)
                      for cue in cues for pos in POSITIONS]
            result[key] = torch.tensor(values).mean(0).tolist()
        results[name] = result
    return results


def trial(seed, steps=500, text_steps=300, repeats=64):
    model, images, test, _, cpu = train_model("diagonal", seed, steps, FourSteps(True, seed))
    pairs, train, _, _ = world(seed)
    with torch.no_grad():
        z = model.encoder(images)
        forecasts = torch.einsum("bi,aij->baj", z, model.pairs(model.weights))
    scores = state_scores(test, z, forecasts)
    table = successors(train, len(z))
    episodes = design(seed, train, repeats)
    result = dict(seed=seed, steps=steps, world_cpu=cpu, text_steps=text_steps,
                  episodes=len(episodes[0]), distinct=len(torch.unique(z, dim=0)),
                  parameters=sum(p.numel() for p in model.parameters()))
    for name, pred, states in (("latent", forecasts, z), ("geometry", geometry(pairs), pairs)):
        start = time.process_time()
        result[name] = assess(episodes, table, pred, states, scores)
        result[name]["cpu"] = time.process_time() - start
    result["markers"] = marker_trials(seed, train, z, forecasts, scores, text_steps)
    return result


def verify(query, verbs, target, inferred):
    """Compare policies on the same stream. The target only scores decisions."""
    disagreement = inferred[:, 0] != inferred[:, 1]
    adaptive = inferred.clone()
    adaptive[:, 2].masked_fill_(~disagreement, -1)
    results = {}
    for key, observations in (("single", inferred[:, :1]), ("double", inferred[:, :2]),
                              ("adaptive", adaptive), ("triple", inferred)):
        words = verbs[:, None].expand_as(observations)
        probs = posterior(query, words.flatten(1), observations.flatten(1), odds=27.0)
        confidence = probs.amax(1)
        top = probs == confidence[:, None]
        credit = top.gather(1, target[:, None]).flatten().double() / top.sum(1)
        results[key] = dict(direction=credit.mean().item(),
                            requests=(observations >= 0).sum((1, 2)).double().mean().item(),
                            abstain=(confidence < 0.8).double().mean().item(),
                            confident_error=((1 - credit) * (confidence >= 0.8)).mean().item(),
                            brier=(probs - F.one_hot(target, 4)).square().sum(1).mean().item())
    return results


def verification_trial(seed, steps=500, repeats=64):
    model, images, _, _, cpu = train_model("diagonal", seed, steps, FourSteps(True, seed))
    _, train, _, _ = world(seed)
    with torch.no_grad():
        z = model.encoder(images)
        forecasts = torch.einsum("bi,aij->baj", z, model.pairs(model.weights))
    query, verbs, first, actions, target = design(seed, train, repeats)
    rng = torch.Generator().manual_seed(seed + 17000)
    starts = train[:, 0].unique()
    later = starts[torch.randint(len(starts), (len(query), 2, 3), generator=rng)]
    p = torch.cat((first[:, None], later), dim=1)
    clean = actions[:, None].expand_as(p)
    errors = torch.rand(p.shape, generator=rng) < 0.1
    noisy = (clean + errors * torch.randint(1, 4, p.shape, generator=rng)) % 4
    persistent = clean.clone()
    persistent[:, :, 0] = target[:, None]
    table = successors(train, len(z))
    result = dict(seed=seed, steps=steps, world_cpu=cpu, episodes=len(query),
                  parameters=sum(w.numel() for w in model.parameters()),
                  distinct=len(torch.unique(z, dim=0)))
    for key, a in (("independent", noisy), ("persistent", persistent)):
        start = time.process_time()
        inferred = votes(forecasts, z, p, table[p, a])
        result[key] = verify(query, verbs, target, inferred)
        result[key]["cpu"] = time.process_time() - start
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--verify", action="store_true")
    args = parser.parse_args()
    report = dict(python=platform.python_version(), torch=str(torch.__version__), device="cpu",
                  tokens=WORDS, marker_metrics=["direction", "state"],
                  runs=[])
    if args.verify:
        del report["marker_metrics"]
        report["runs"] = [verification_trial(s) for s in range(200, 205)]
    else:
        report["runs"] = [trial(s) for s in range(190, 195)]
    print(json.dumps(report, indent=2, allow_nan=False))
