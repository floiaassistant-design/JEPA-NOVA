"""E2c: clause-local memory with learned context weights."""
import argparse
import json
import platform
import time

import torch
from torch.nn import functional as F

from horizon import FourSteps
from motion import train_model, world
from language import (DIRECTIONS, TRAIN, TEST, UNKNOWN, Features,
                      insert_words, phrases, state_scores)

VERBS = sorted({word for take, _, skip in TRAIN for word in (take, skip)})
LINKS = {link for _, link, _ in TRAIN}
LEXICON = set(VERBS) | LINKS | set(DIRECTIONS)
MODES = ("words", "window", "filtered", "last", "all", "gated")


def distract(groups, before, cue="panneau", long=False):
    """Use both unused directions, counterbalanced across clauses."""
    def clause(verb, direction, decoy):
        aside = f"malgré le {cue} {decoy}"
        if long:
            aside = f"malgré le grand {cue} {decoy} devant toi"
        return f"{verb} {aside} {direction}" if before else f"{verb} {direction} {aside}"

    def variants(group):
        for sentence in group:
            verb, a, link, other, b = sentence.split()
            c, d = [word for word in DIRECTIONS if word not in (a, b)]
            for left, right in ((c, d), (d, c)):
                yield f"{clause(verb, a, left)} {link} {clause(other, b, right)}"
    return [list(variants(group)) for group in groups]


def training():
    plain = phrases(TRAIN)
    return [base * 2 + pre + post for base, pre, post in
            zip(plain, distract(plain, True), distract(plain, False))]


def cases():
    plain = phrases(TEST)
    return dict(plain=plain, neutral=insert_words(plain, "après une très courte pause"),
                before=distract(plain, True, long=True), after=distract(plain, False, long=True),
                new_before=distract(plain, True, "signal", True),
                new_after=distract(plain, False, "signal", True),
                unknown=phrases(UNKNOWN), absent=[[""] for _ in DIRECTIONS])


def events(sentence, last=False, span=False):
    verb = None
    context = []
    pending = []
    for word in sentence.split():
        if word in VERBS or word in LINKS:
            yield from (pending[-1:] if last else pending)
            pending = []
            verb = word if word in VERBS else None
            context = [word]
        elif word in DIRECTIONS and verb is not None:
            pair = VERBS.index(verb) * 4 + DIRECTIONS.index(word)
            pending.append((pair, tuple(context) if span else tuple(context[-1:])))
            context = [word]
        else:
            context.append(word)
    yield from (pending[-1:] if last else pending)


class Reader(torch.nn.Module):
    def __init__(self, mode, groups=None):
        super().__init__()
        if mode not in MODES + ("span",):
            raise ValueError(mode)
        self.mode = mode
        self.features = None
        width = 16
        if mode in ("words", "window", "filtered"):
            self.features = Features(1) if mode == "words" else Features(2, 3)
            width = len(self.features.vocab)
        self.weights = torch.nn.Parameter(torch.zeros(width, 4))
        if mode in ("gated", "span"):
            self.cues = sorted({
                cue for group in (training() if groups is None else groups) for sentence in group
                for _, cues in events(sentence, span=mode == "span") for cue in cues
            })
            self.gate = torch.nn.Parameter(torch.zeros(len(self.cues)))

    def encode(self, groups):
        if self.features is not None:
            if self.mode == "filtered":
                groups = [[" ".join(w for w in s.split() if w in LEXICON)
                           for s in group] for group in groups]
            return self.features(groups)
        cues = getattr(self, "cues", [])
        index = {word: i for i, word in enumerate(cues)}
        if self.mode == "span":
            return self.encode_spans(groups, index)
        counts = torch.zeros(len(groups), len(groups[0]), 16, len(cues) + 1)
        for i, group in enumerate(groups):
            for j, sentence in enumerate(group):
                for pair, words in events(sentence, last=self.mode == "last"):
                    counts[i, j, pair, index.get(words[-1], len(cues))] += 1
        return counts

    def encode_spans(self, groups, index):
        parsed = [[list(events(s, span=True)) for s in g] for g in groups]
        length = max(len(seq) for g in parsed for seq in g)
        x = torch.zeros(len(groups), len(groups[0]), length, 16 + len(index))
        for i, group in enumerate(parsed):
            for j, seq in enumerate(group):
                for k, (pair, words) in enumerate(seq):
                    x[i, j, k, pair] = 1
                    for word in words:
                        if word in index:
                            x[i, j, k, 16 + index[word]] += 1
        return x

    def forward(self, x):
        if self.mode == "span":
            strength = (x[..., 16:] @ self.gate).sigmoid()
            return (strength.unsqueeze(-1) * x[..., :16]).sum(-2) @ self.weights
        if self.mode == "gated":
            # Unseen cues have logit zero, with no learned fallback.
            x = x @ torch.cat((self.gate, self.gate.new_zeros(1))).sigmoid()
        elif self.features is None:
            x = x.squeeze(-1)
        return x @ self.weights


def fit(reader, train, z, forecasts, seed, steps, groups=None):
    x = reader.encode(training() if groups is None else groups)
    rng = torch.Generator().manual_seed(seed + 11000)
    optimizer = torch.optim.Adam(reader.parameters(), lr=0.05)
    for _ in range(steps):
        p, a, q = train[torch.randint(len(train), (256,), generator=rng)].T
        wording = torch.randint(x.shape[1], a.shape, generator=rng)
        mixture = reader(x[a, wording]).softmax(-1)
        pred = torch.bmm(mixture[:, None], forecasts[p]).squeeze(1)
        loss = F.mse_loss(pred, z[q])
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()


@torch.no_grad()
def evaluate(reader, scores, extension=False):
    results = {}
    groups_by_case = cases()
    if extension:
        for side in ("before", "after"):
            groups_by_case["blind_" + side] = [
                [s.replace("malgré le grand signal", "nonobstant ce signal").replace(
                    "devant toi", "visible ici") for s in g]
                for g in groups_by_case["new_" + side]]
    for label, groups in groups_by_case.items():
        logits = reader(reader.encode(groups))
        tied = logits == logits.amax(-1, keepdim=True)
        route = (tied / tied.sum(-1, keepdim=True)).mean(1)
        results[label] = [route.diag().mean().item(), (route * scores).sum().item() / 4]
    return results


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
    for mode in (("gated", "span") if extension else MODES):
        start = time.process_time()
        reader = Reader(mode)
        fit(reader, train, z, forecasts, seed, text_steps)
        metrics = dict(cpu=time.process_time() - start,
                       parameters=sum(p.numel() for p in reader.parameters()))
        metrics.update(evaluate(reader, scores, extension))
        if mode in ("gated", "span"):
            metrics["cue_weights"] = dict(zip(reader.cues, reader.gate.detach().sigmoid().tolist()))
        result[mode] = metrics
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--extension", action="store_true")
    extension = parser.parse_args().extension
    seeds = range(80, 85) if extension else range(70, 75)
    report = dict(python=platform.python_version(), torch=str(torch.__version__), device="cpu",
                  metrics=["direction", "future_state"], runs=[trial(s, extension=extension) for s in seeds])
    print(json.dumps(report, indent=2, allow_nan=False))
