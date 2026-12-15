"""E2g: paired cue lengths and a gradual four-step objective."""
import argparse
import json
import platform
import time

import torch

from context import fit
from horizon import FourSteps
from language import TRAIN, TEST, phrases, state_scores
from motion import evaluate, train_model, world
from transfer import LocalReader, incise, score

FIXED = ("sans grand panneau", "malgré le panneau", "sans petit repère", "après un repère")
VARIED = ("sans panneau", "malgré le grand panneau", "sans repère", "après un petit repère")
UNSEEN = ("signal", "nonobstant ce signal", "nonobstant ce tout nouveau signal",
          "nonobstant ce tout nouveau signal visible ici")


def examples(cues):
    groups = [g * 8 for g in phrases(TRAIN)]
    for cue in cues:
        for before in (True, False):
            for dest, group in zip(groups, incise(TRAIN, cue, before)):
                dest.extend(group)
    return groups


class Gradual(FourSteps):
    def prepare(self, train, size):
        super().prepare(train, size)
        self.step = 0

    def weight(self):
        return 0.5 * min(self.step / 149, 1)

    def combine(self, loss, model, images, pred, a, q):
        weight = self.weight()
        self.step += 1
        future = self(model, images, pred, a, q)
        return (1 - weight) * loss + weight * future


class Refocus(Gradual):
    def weight(self):
        if self.step < 400:
            return super().weight()
        return 0.5 - 0.4 * min((self.step - 400) / 99, 1)


def dynamics(seed, steps=500, refocus=False):
    result = {"seed": seed}
    variant = ("refocus", Refocus) if refocus else ("gradual", Gradual)
    for name, objective in (("standard", FourSteps), variant):
        model, images, test, held, cpu = train_model("diagonal", seed, steps, objective(True, seed))
        metrics = evaluate(model, images, test, held)
        metrics.update(cpu=cpu, steps=steps, parameters=sum(p.numel() for p in model.parameters()))
        result[name] = metrics
    return result


def language(seed, world_steps=500, steps=300):
    model, images, test, _, cpu = train_model("diagonal", seed, world_steps, FourSteps(True, seed))
    _, train, _, _ = world(seed)
    with torch.no_grad():
        z = model.encoder(images)
        forecasts = torch.einsum("bi,aij->baj", z, model.pairs(model.weights))
    scores = state_scores(test, z, forecasts)
    result = dict(seed=seed, world_cpu=cpu, world_steps=world_steps, text_steps=steps,
                  categorical=scores.diag().mean().item(), distinct=len(torch.unique(z, dim=0)))
    for name, cues in (("fixed", FIXED), ("varied", VARIED)):
        groups = examples(cues)
        torch.manual_seed(seed + 12000)
        start = time.process_time()
        reader = LocalReader(groups, seed + 13000)
        fit(reader, train, z, forecasts, seed, steps, groups)
        metrics = dict(cpu=time.process_time() - start,
                       parameters=sum(p.numel() for p in reader.parameters()))
        reader.eval()
        for cue in UNSEEN:
            metrics[str(len(cue.split()))] = [score(reader, incise(TEST, cue, before), scores)
                                               for before in (True, False)]
        metrics["plain"] = score(reader, phrases(TEST), scores)
        result[name] = metrics
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--dynamics", action="store_true")
    mode.add_argument("--refocus", action="store_true")
    args = parser.parse_args()
    report = dict(python=platform.python_version(), torch=str(torch.__version__), device="cpu")
    if args.refocus:
        report.update(runs=[dynamics(seed, refocus=True) for seed in range(120, 130)])
    elif args.dynamics:
        report.update(runs=[dynamics(seed) for seed in range(110, 120)], diagnostic=dynamics(100))
    else:
        report.update(order=["before", "after"], metrics=["direction", "future_state"],
                      runs=[language(seed) for seed in range(110, 115)])
    print(json.dumps(report, indent=2, allow_nan=False))
