"""E2a: learn French command routing from frozen latent transitions."""
import json
import platform
import time
from itertools import permutations

import torch
from torch.nn import functional as F

from horizon import FourSteps
from motion import credit, train_model, world

DIRECTIONS = ("droite", "gauche", "bas", "haut")
TRAIN = (("choisis", "et", "évite"), ("prends", "puis", "ignore"))
TEST = (("choisis", "puis", "ignore"), ("prends", "et", "évite"))
UNKNOWN = (("sélectionne", "et", "écarte"),)


def phrases(templates):
    groups = [[] for _ in DIRECTIONS]
    for take, link, skip in templates:
        for i, j in permutations(range(4), 2):
            yes, no = f"{take} {DIRECTIONS[i]}", f"{skip} {DIRECTIONS[j]}"
            groups[i].extend((f"{yes} {link} {no}", f"{no} {link} {yes}"))
    return groups


def tokens(sentence, n):
    words = sentence.split()
    return list(zip(*(words[i:] for i in range(n))))


class Features:
    def __init__(self, n, window=1):
        self.window = window
        self.n = n
        self.vocab = sorted({t for group in phrases(TRAIN) for s in group for t in tokens(s, n)})

    def __call__(self, groups):
        def vector(s):
            items = tokens(s, self.n)
            words = s.split()
            for gap in range(2, self.window + 1):
                items.extend(zip(words, words[gap:]))
            return [items.count(t) for t in self.vocab]
        return torch.tensor([[vector(s) for s in group] for group in groups], dtype=torch.float)


def insert_words(groups, filler):
    def expand(s):
        verb, first, link, other, last = s.split()
        return f"{verb} {filler} {first} {link} {other} {filler} {last}"
    return [[expand(s) for s in group] for group in groups]


def controls(seed):
    rng = torch.Generator().manual_seed(seed + 9000)

    def scramble(s):
        words = s.split()
        return " ".join(words[i] for i in torch.randperm(len(words), generator=rng))

    def swap(s):
        words = s.split()
        words[1], words[4] = words[4], words[1]
        return " ".join(words)

    test = phrases(TEST)
    return dict(known=phrases(TRAIN), novel=test, unknown=phrases(UNKNOWN),
                gap1=insert_words(test, "maintenant"),
                gap2=insert_words(test, "dès maintenant"),
                gap3=insert_words(test, "à cet instant"),
                absent=[[""] for _ in DIRECTIONS],
                shuffled=[[scramble(s) for s in g] for g in test],
                swapped=[[swap(s) for s in g] for g in test])


def fit_text(features, train, z, forecasts, seed, steps):
    x = features(phrases(TRAIN))
    weights = torch.nn.Parameter(torch.zeros(x.shape[-1], 4))
    optimizer = torch.optim.Adam([weights], lr=0.05)
    rng = torch.Generator().manual_seed(seed + 10000)
    for _ in range(steps):
        p, a, q = train[torch.randint(len(train), (256,), generator=rng)].T
        wording = torch.randint(x.shape[1], a.shape, generator=rng)
        # a pairs sentences with observed transitions, never enters the router.
        mixture = (x[a, wording] @ weights).softmax(-1)
        pred = torch.bmm(mixture[:, None], forecasts[p]).squeeze(1)
        loss = F.mse_loss(pred, z[q])
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
    return weights.detach()


def state_scores(rows, z, forecasts):
    # Rows are true commands, columns are selected operators. This permits
    # exact averaging over the full scene x sentence product without repeats.
    scores = torch.empty(4, 4)
    for a in range(4):
        p, _, q = rows[rows[:, 1] == a].T
        for op in range(4):
            scores[a, op] = credit(forecasts[p, op], z, q)
    return scores


def routing(x, weights):
    logits = x @ weights
    tied = logits == logits.amax(-1, keepdim=True)
    return (tied / tied.sum(-1, keepdim=True)).mean(1)


def trial(seed, world_steps=500, text_steps=300):
    model, images, test, _, cpu = train_model(
        "diagonal", seed, world_steps, FourSteps(True, seed))
    _, train, _, _ = world(seed)
    with torch.no_grad():
        z = model.encoder(images)
        forecasts = torch.einsum("bi,aij->baj", z, model.pairs(model.weights))
    scores = state_scores(test, z, forecasts)
    familiar = state_scores(train, z, forecasts)
    result = dict(seed=seed, world_cpu=cpu, world_steps=world_steps, text_steps=text_steps,
                  world_parameters=sum(p.numel() for p in model.parameters()),
                  categorical=scores.diag().mean().item(),
                  categorical_train=familiar.diag().mean().item())
    for name, n, window in (("words", 1, 1), ("bigrams", 2, 1), ("window", 2, 3)):
        features = Features(n, window)
        start = time.process_time()
        weights = fit_text(features, train, z, forecasts, seed, text_steps)
        metrics = dict(text_cpu=time.process_time() - start, parameters=weights.numel())
        for label, groups in controls(seed).items():
            routes = routing(features(groups), weights)
            metrics[label] = dict(direction=routes.diag().mean().item(),
                                  state=(routes * scores).sum().item() / 4)
            if label == "novel":
                metrics["novel_train"] = (routes * familiar).sum().item() / 4
        result[name] = metrics
    return result


if __name__ == "__main__":
    report = dict(python=platform.python_version(), torch=str(torch.__version__),
                  device="cpu", runs=[trial(seed) for seed in range(60, 65)])
    print(json.dumps(report, indent=2, allow_nan=False))
