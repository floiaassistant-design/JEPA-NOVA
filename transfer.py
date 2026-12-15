"""E2e: separate lexical cues from word position on synthetic instructions."""
from itertools import product
import argparse
import json
import platform
import time

import torch
from torch import nn
from torch.nn import functional as F

from context import Reader, distract, fit
from horizon import FourSteps
from language import TRAIN, TEST, phrases, state_scores
from motion import train_model, world


def incise(templates, cue, before):
    groups = distract(phrases(templates), before)
    return [[s.replace("malgré le panneau", cue) for s in g] for g in groups]


def corpus():
    groups = [g * 4 for g in phrases(TRAIN)]
    for cue in ("malgré le panneau", "après un repère"):
        for before in (True, False):
            for dest, examples in zip(groups, incise(TRAIN, cue, before)):
                dest.extend(examples)
    return groups


def conditions():
    pairs = (("malgré", "nonobstant"), ("le", "ce"), ("panneau", "signal"))
    for bits in product("01", repeat=3):
        cue = " ".join(pair[int(bit)] for pair, bit in zip(pairs, bits))
        yield "".join(bits), cue
    yield "long", "nonobstant ce nouveau signal"


class LocalReader(nn.Module):
    """Causal sliding window, no hand-coded verb or direction classes."""

    def __init__(self, groups, mask_seed=None):
        super().__init__()
        words = sorted({w for group in groups for s in group for w in s.split()})
        self.index = {word: i + 1 for i, word in enumerate(words)}
        self.rng = None if mask_seed is None else torch.Generator().manual_seed(mask_seed)
        self.embedding = nn.Embedding(len(words) + 1, 4, padding_idx=0)
        self.net = nn.Sequential(nn.Linear(24, 8), nn.Tanh(), nn.Linear(8, 4, bias=False))

    def encode(self, groups):
        width = max(len(s.split()) for g in groups for s in g)
        rows = [[([self.index.get(w, 0) for w in s.split()] +
                  [-1] * (width - len(s.split()))) for s in g] for g in groups]
        return torch.tensor(rows)

    def forward(self, x):
        if self.training and self.rng is not None:
            mask = torch.rand(len(self.index) + 1, generator=self.rng) < 0.25
            x = x.masked_fill((x > 0) & mask[x.clamp_min(0)], 0)
        return self.read(x)

    def read(self, x):
        tokens = F.pad(x.clamp_min(0), (5, 0)).unfold(-1, 6, 1)
        local = self.net(self.embedding(tokens).flatten(-2))
        return (local * (x >= 0).unsqueeze(-1)).sum(-2)


@torch.no_grad()
def score(reader, groups, scores):
    logits = reader(reader.encode(groups))
    ties = logits == logits.amax(-1, keepdim=True)
    route = (ties / ties.sum(-1, keepdim=True)).mean(1)
    return [route.diag().mean().item(), (route * scores).sum().item() / 4]


def mask_conditions():
    yield "000", "malgré le panneau"
    yield "short", "sans signal"
    yield "111", "nonobstant ce signal"
    yield "long", "nonobstant ce nouveau signal"
    yield "longer", "nonobstant ce tout nouveau signal"


def trial(seed, world_steps=500, text_steps=300, extension=False):
    model, images, test, _, cpu = train_model("diagonal", seed, world_steps, FourSteps(True, seed))
    _, train, _, _ = world(seed)
    with torch.no_grad():
        z = model.encoder(images)
        forecasts = torch.einsum("bi,aij->baj", z, model.pairs(model.weights))
    scores = state_scores(test, z, forecasts)
    result = dict(seed=seed, world_cpu=cpu, world_steps=world_steps, text_steps=text_steps,
                  world_parameters=sum(p.numel() for p in model.parameters()),
                  categorical=scores.diag().mean().item(), distinct=len(torch.unique(z, dim=0)))
    groups = corpus()
    modes = ("local", "masked") if extension else ("filtered", "span", "local")
    for name in modes:
        torch.manual_seed(seed + 12000)
        start = time.process_time()
        if name in ("local", "masked"):
            reader = LocalReader(groups, seed + 13000 if name == "masked" else None)
        else:
            reader = Reader(name, groups)
        fit(reader, train, z, forecasts, seed, text_steps, groups)
        metrics = dict(cpu=time.process_time() - start,
                       parameters=sum(p.numel() for p in reader.parameters()))
        reader.eval()
        for key, cue in (mask_conditions() if extension else conditions()):
            metrics[key] = [score(reader, incise(TEST, cue, before), scores)
                            for before in (True, False)]
        result[name] = metrics
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mask", action="store_true")
    extension = parser.parse_args().mask
    seeds = range(100, 105) if extension else range(90, 95)
    report = dict(python=platform.python_version(), torch=str(torch.__version__), device="cpu",
                  order=["before", "after"], metrics=["direction", "future_state"],
                  conditions=dict(mask_conditions() if extension else conditions()),
                  runs=[trial(s, extension=extension) for s in seeds])
    print(json.dumps(report, indent=2, allow_nan=False))
