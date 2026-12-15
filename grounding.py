"""E2j: infer a two-verb dictionary from observed motion across axes."""
import json
import platform
import time

import torch

from context import fit
from crossed import CompactReader, POSITIONS, corpus, crossed_phrases
from horizon import FourSteps, successors
from language import DIRECTIONS, Features, TEST, TRAIN, UNKNOWN, fit_text, state_scores
from motion import train_model, world
from stability import UNSEEN, VARIED
from transfer import score


def commands(axis, link):
    a, b = UNKNOWN[0][::2]
    for i in (axis, axis + 1):
        for first, second in ((a, b), (b, a)):
            yield f"{first} {DIRECTIONS[i]} {link} {second} {DIRECTIONS[i ^ 1]}"


def translate(sentence, flip):
    a, _, b = UNKNOWN[0]
    x, _, y = TRAIN[0]
    mapping = {a: y, b: x} if flip else {a: x, b: y}
    return " ".join(mapping.get(w, w) for w in sentence.split())


def operators(features, weights, axis, link):
    # The dictionary is the only change to the frozen text reader.
    phrases = [[translate(s, flip) for s in commands(axis, link)] for flip in (0, 1)]
    return (features(phrases) @ weights).argmax(-1)


def labels(axis, flip):
    return torch.tensor([axis, axis + 1, axis + 1, axis]) ^ flip


def infer(predictions, observed, count):
    """One pair of hypothesis errors per demonstration. Split ties evenly."""
    errors = (predictions - observed[:, None, :]).square().mean(-1)
    total = sum(errors.roll(-i, 0) for i in range(count))
    winners = total == total.amin(-1, keepdim=True)
    return winners.float() / winners.sum(-1, keepdim=True)


@torch.no_grad()
def episodes(seed, train, z, forecasts, scores, features, weights):
    rng = torch.Generator().manual_seed(seed + 15000)
    starts = train[:, 0].unique()
    table = successors(train, len(z))
    results = []
    for axis in (0, 2):
        demo = operators(features, weights, axis, "et")
        test = operators(features, weights, axis ^ 2, "puis")
        p = starts[torch.randperm(len(starts), generator=rng)]
        wording = torch.arange(len(p)) % 4
        hypotheses = forecasts[p[:, None], demo[:, wording].T]
        for flip in (0, 1):
            a = labels(axis, flip)[wording]
            observed = z[table[p, a]]
            opposite = z[table[p, a ^ 1]]
            target = labels(axis ^ 2, flip)
            performance = torch.stack(((test == target).float().mean(1),
                                       scores[target, test].mean(1)), dim=1)
            routes = dict(zero=torch.full((2,), 0.5),
                          one=infer(hypotheses, observed, 1).mean(0),
                          three=infer(hypotheses, observed, 3).mean(0),
                          reversed=infer(hypotheses, opposite, 1).mean(0),
                          oracle=torch.eye(2)[flip])
            # Collapse both verbs to one unseen token and run the frozen reader.
            merged = [" ".join("<unk>" if w in UNKNOWN[0][::2] else w for w in s.split())
                      for s in commands(axis ^ 2, "puis")]
            logits = features([merged])[0] @ weights
            best = logits == logits.amax(1, keepdim=True)
            probs = best.float() / best.sum(1, keepdim=True)
            results.append({k: [r[flip].item(), *(r @ performance).tolist()]
                            for k, r in routes.items()})
            results[-1]["merged"] = [0.5, probs[torch.arange(4), target].mean().item(),
                                      (probs * scores[target]).sum(1).mean().item()]
    return {k: torch.tensor([r[k] for r in results]).mean(0).tolist() for k in results[0]}


def augmented(hide=True, marker=True):
    base = corpus()
    extra = [[] for _ in base]
    for cue in VARIED:
        masked = " ".join(["<gap>"] * len(cue.split())) if hide else cue
        for pos in POSITIONS:
            for dest, group in zip(extra, crossed_phrases(TRAIN, masked, pos, extra=marker)):
                dest.extend(s.replace("maintenant", "<gap>") for s in group)
    return [g + g[:len(g) - len(e)] + e for g, e in zip(base, extra)]


def trial(seed, world_steps=500, text_steps=300):
    model, images, test, _, cpu = train_model("diagonal", seed, world_steps, FourSteps(True, seed))
    _, train, _, _ = world(seed)
    with torch.no_grad():
        z = model.encoder(images)
        forecasts = torch.einsum("bi,aij->baj", z, model.pairs(model.weights))
    scores = state_scores(test, z, forecasts)
    start = time.process_time()
    features = Features(2)
    weights = fit_text(features, train, z, forecasts, seed, text_steps)
    text_cpu = time.process_time() - start
    start = time.process_time()
    verbs = episodes(seed, train, z, forecasts, scores, features, weights)
    result = dict(seed=seed, world_cpu=cpu, world_steps=world_steps, text_steps=text_steps,
                  world_parameters=sum(p.numel() for p in model.parameters()),
                  distinct=len(torch.unique(z, dim=0)), text_parameters=weights.numel(),
                  text_cpu=text_cpu, episodes_cpu=time.process_time() - start, verbs=verbs)
    base = corpus()
    for name, groups, caps in (
        ("plain", [g * 2 for g in base], (1, 2)),
        ("augmented", augmented(), (1, 2)),
        ("hide_only", augmented(marker=False), (2,)),
        ("marker_only", augmented(hide=False), (2,)),
    ):
        for cap in caps:
            torch.manual_seed(seed + 12000)
            start = time.process_time()
            reader = CompactReader(base, seed + 13000, two=cap == 2)
            fit(reader, train, z, forecasts, seed, text_steps, groups)
            metrics = dict(cpu=time.process_time() - start,
                           parameters=sum(p.numel() for p in reader.parameters()))
            reader.eval()
            for key, cues in (("extra", UNSEEN[-1:]), ("ordinary", UNSEEN[::2] + UNSEEN[-1:])):
                values = [score(reader, crossed_phrases(TEST, cue, pos, extra=key == "extra"), scores)
                          for cue in cues for pos in POSITIONS]
                metrics[key] = torch.tensor(values).mean(0).tolist()
            result[f"{name}_{cap}"] = metrics
    return result


if __name__ == "__main__":
    report = dict(python=platform.python_version(), torch=str(torch.__version__), device="cpu",
                  verb_metrics=["dictionary", "direction", "future_state"],
                  marker_metrics=["direction", "future_state"],
                  runs=[trial(s) for s in range(180, 185)])
    print(json.dumps(report, indent=2, allow_nan=False))
