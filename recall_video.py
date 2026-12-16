"""E6c. Select a stored predictor using observed motion features only."""
import time

import torch

from continual import FILMS, features, run, stream, weights


def normalized(state):
    return state / state[:, :-1].trace().clamp_min(1e-12)


def select(x, grams):
    observed = x.double()
    prefix = (observed.transpose(1, 2) @ observed).cumsum(0)
    trace = prefix.diagonal(dim1=1, dim2=2).sum(1)
    query = prefix / trace.clamp_min(1e-12)[:, None, None]
    return (query[:, None] - grams).square().sum((2, 3)).argmin(1)


def compare(batch, memories, origin):
    x, y, dispersion = batch
    start = time.process_time()
    states = torch.stack([normalized(m) for m in memories])
    slots = select(x, states[:, :, :-1])
    choices = torch.stack([weights(m) for m in memories]).to(x)
    recalled = (x @ choices[slots].unsqueeze(-1)).squeeze(-1)
    cpu = time.process_time()-start
    candidates = dict(recall=recalled, same=x @ choices[origin], mean=x @ choices.mean(0),
                      merged=x @ weights(sum(memories)).to(x),
                      balanced=x @ weights(states.sum(0)).to(x))
    return dict(cpu=cpu, dispersion=dispersion, hit=(slots == origin).float().mean().item(),
                mse={k: (v-y).square().mean().item() for k, v in candidates.items()})


@torch.no_grad()
def evaluate(model, videos, seed, lag, all_films=False):
    states, probes, pairs = {}, {}, {}
    for key, frames in videos.items():
        x, y, _ = features(model, frames[:120])
        _, states[key] = stream(x, y)
        probes[key] = features(model, frames[128:224])
    if all_films:
        memories = [states[k] for k in FILMS]
        return {k: compare(probes[k], memories, i) for i, k in enumerate(FILMS)}
    for a, b in zip(FILMS, FILMS[1:]+FILMS[:1]):
        pairs[a] = dict(next_film=b, first=compare(probes[a], [states[a], states[b]], 0),
                        second=compare(probes[b], [states[a], states[b]], 1))
    return pairs


if __name__ == "__main__":
    run(evaluate, range(505, 510))
