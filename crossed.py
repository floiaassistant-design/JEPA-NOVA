"""E2h: independent distractors and crossed world-model seeds."""
import argparse
from itertools import product
import json
import platform
import time

import torch

from context import fit
from horizon import FourSteps
from language import TRAIN, TEST, phrases, state_scores
from motion import evaluate, train_model, world
from stability import VARIED, UNSEEN
from transfer import LocalReader, incise, score

POSITIONS = ("BB", "BA", "AB", "AA")  # target clause first, B = before


class SharedReader(LocalReader):
    def read(self, x):
        # Left padding after flipping is equivalent to the causal zero prefix.
        return (super().read(x) + super().read(x.flip(-1))) / 2


class CompactReader(LocalReader):
    def __init__(self, groups, mask_seed, remove=False, two=False):
        super().__init__(groups, mask_seed)
        self.remove = remove
        self.two = two

    def compact(self, x):
        keep = x > 0
        if not self.remove:
            previous = torch.nn.functional.pad(x[..., :-1], (1, 0), value=-1)
            start = (x == 0) & (previous != 0)
            keep = keep | start
            if self.two:
                second = torch.nn.functional.pad(start[..., :-1], (1, 0), value=False)
                keep = keep | ((x == 0) & second)
        # Stable partition preserves word order and pushes padding to the end.
        order = (~keep).long().argsort(dim=-1, stable=True)
        return x.masked_fill(~keep, -1).gather(-1, order)

    def read(self, x):
        return super().read(self.compact(x))


def crossed_phrases(templates, cue, positions, extra=False):
    """Select each clause from aligned before/after variants."""
    variants = {side: incise(templates, cue, side == "B") for side in "BA"}
    positive = {take for take, _, _ in templates}
    width = len(cue.split()) + 3
    groups = []
    for i, group in enumerate(variants["B"]):
        out = []
        for j, sentence in enumerate(group):
            order = positions if sentence.split()[0] in positive else positions[::-1]
            left, right = (variants[side][i][j].split() for side in order)
            words = left[:width + 1] + right[width + 1:]
            if extra:
                for start, side in ((width + 1, order[1]), (0, order[0])):
                    words.insert(start + (width - 1 if side == "B" else 1), "maintenant")
            out.append(" ".join(words))
        groups.append(out)
    return groups


def corpus():
    groups = [g * 16 for g in phrases(TRAIN)]
    for cue, pos in product(VARIED, POSITIONS):
        for dest, examples in zip(groups, crossed_phrases(TRAIN, cue, pos)):
            dest.extend(examples)
    return groups


def language(seed, world_steps=500, steps=300, compact=False, paired=False):
    model, images, test, _, cpu = train_model("diagonal", seed, world_steps, FourSteps(True, seed))
    _, train, _, _ = world(seed)
    with torch.no_grad():
        z = model.encoder(images)
        forecasts = torch.einsum("bi,aij->baj", z, model.pairs(model.weights))
    scores = state_scores(test, z, forecasts)
    result = dict(seed=seed, world_cpu=cpu, world_steps=world_steps,
                  categorical=scores.diag().mean().item(), distinct=len(torch.unique(z, dim=0)))
    groups = corpus()
    modes = [("forward", LocalReader, steps)]
    if paired:
        modes = [("compact", CompactReader, steps), ("two", CompactReader, steps)]
    elif compact:
        modes.extend([("compact", CompactReader, steps), ("remove", CompactReader, steps)])
    else:
        modes.extend([("shared", SharedReader, steps), ("long", LocalReader, 2 * steps)])
    for name, cls, count in modes:
        torch.manual_seed(seed + 12000)
        start = time.process_time()
        if cls is CompactReader:
            reader = cls(groups, seed + 13000, remove=name == "remove", two=name == "two")
        else:
            reader = cls(groups, seed + 13000)
        fit(reader, train, z, forecasts, seed, count, groups)
        metrics = dict(cpu=time.process_time() - start, steps=count,
                       parameters=sum(p.numel() for p in reader.parameters()))
        reader.eval()
        metrics["plain"] = score(reader, phrases(TEST), scores)
        for cue in UNSEEN:
            metrics[str(len(cue.split()))] = [
                score(reader, crossed_phrases(TEST, cue, pos), scores) for pos in POSITIONS]
        if compact or paired:
            metrics["extra"] = [
                score(reader, crossed_phrases(TEST, UNSEEN[-1], pos, extra=True), scores)
                for pos in POSITIONS]
        result[name] = metrics
    return result


def dynamics(init, split, steps=500):
    model, images, test, held, cpu = train_model(
        "diagonal", 100, steps, FourSteps(True, 100), init_seed=init, split_seed=split)
    return dict(init=init, split=split, cpu=cpu, steps=steps,
                parameters=sum(p.numel() for p in model.parameters()),
                **evaluate(model, images, test, held))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--world", action="store_true")
    modes.add_argument("--compact", action="store_true")
    modes.add_argument("--paired", action="store_true")
    args = parser.parse_args()
    report = dict(python=platform.python_version(), torch=str(torch.__version__), device="cpu")
    if args.world:
        seeds = (100, 140, 141, 142)
        report.update(batch_seed=100, runs=[dynamics(i, j) for i, j in product(seeds, repeat=2)])
    else:
        first = 170 if args.paired else 150 if args.compact else 130
        report.update(positions=POSITIONS, metrics=["direction", "future_state"],
                      runs=[language(seed, compact=args.compact, paired=args.paired)
                            for seed in range(first, first + 5)])
    print(json.dumps(report, indent=2, allow_nan=False))
