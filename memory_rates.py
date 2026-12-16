"""E6f: two update rates, scored before feedback."""
import time

import torch

from continual import run
from memory_stream import Memory, evaluate as benchmark


def combine(fast, slow, truth, cuts):
    # A missing outcome spanning a cut cannot influence the next plan.
    errors = torch.stack(((fast-truth).square().mean(1), (slow-truth).square().mean(1)), 1)
    valid = ~(cuts[:-1] | cuts[1:])
    history = torch.zeros_like(errors)
    for i in range(1, len(errors)):
        if valid[i-1]:
            history[i] = history[i-1] * (.5**(1/8)) + errors[i-1]
    total = history.sum(1)
    share = torch.where(total > 1e-12, history[:, 0] / total.clamp_min(1e-12), .5)
    return dict(fixed=(fast+slow)/2, weighted=fast+share[:, None]*(slow-fast),
                winner=torch.where((history[:, 1] < history[:, 0])[:, None], slow, fast))


def rates(x, y, cuts):
    start = time.process_time()
    preds = {}
    for mode in ("reset", "decay"):
        memory = Memory(mode)
        preds[mode] = torch.stack([memory.step(row, target, cuts[i], cuts[i+1])[0]
                                   for i, (row, target) in enumerate(zip(x, y))])
    preds.update(combine(preds["reset"], preds["decay"], y, cuts))
    return {k: (v-y).square().mean(1) for k, v in preds.items()}, time.process_time()-start


def evaluate(model, videos, seed, lag):
    return benchmark(model, videos, seed, lag, comparator=rates)


if __name__ == "__main__":
    run(evaluate, range(520, 525))
