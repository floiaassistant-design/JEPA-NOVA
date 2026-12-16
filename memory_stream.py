"""E6e: two bounded online regression states, no source IDs at inference."""
import time

import torch

from continual import FILMS, features, run, weights
from cut_history import detectors
from cut_similarity import similarity


def signature(gram):
    return gram / gram.trace().clamp_min(1e-12)


class Memory:
    def __init__(self, mode):
        self.mode = mode
        self.states = []
        self.counts = []

    def step(self, x, target, cut, next_cut):
        if cut:
            if self.mode == "reset":
                self.states.clear()
                self.counts.clear()
            return torch.zeros_like(x[:, 0]), -1
        f = x.double()
        gram = f.T @ f
        if gram.trace() <= 1e-12:
            return torch.zeros_like(x[:, 0]), -1
        slot = 0
        if self.mode == "dual" and self.states:
            query = signature(gram)
            distances = torch.stack([(query-signature(s[:, :-1])).norm() for s in self.states])
            slot = int(distances.argmin())
            if len(self.states) == 1 and self.counts[0] >= 8 and distances[0] > .20:
                slot = 1
        new = slot == len(self.states)
        state = f.new_zeros((f.size(1), f.size(1)+1)) if new else self.states[slot]
        prediction = x @ weights(state).to(x)
        # Only after forecasting can the next observation affect storage.
        if not next_cut:
            if new:
                self.states.append(state)
                self.counts.append(0)
            if self.mode == "decay":
                state.mul_(.5**(1/32))
            state[:, :-1].add_(gram)
            state[:, -1].addmv_(f.T, target.double())
            self.counts[slot] += 1
        return prediction, slot


def replay(x, y, cuts, mode):
    start = time.process_time()
    memory = Memory(mode)
    errors, slots = [], []
    for i, (row, target) in enumerate(zip(x, y)):
        pred, slot = memory.step(row, target, cuts[i], cuts[i+1])
        errors.append((pred-target).square().mean())
        if slot >= 0:
            slots.append(slot)
    return torch.stack(errors), dict(cpu=time.process_time()-start, counts=memory.counts,
                                     switches=sum(i != j for i, j in zip(slots, slots[1:])))


@torch.no_grad()
def evaluate(model, videos, seed, lag, comparator=None, films=FILMS, detect=True):
    rows = []
    for order in (films, films[::-1]):
        frames = torch.cat([videos[k][start:start+96] for start in (0, 128) for k in order])
        begin = time.process_time()
        cuts = similarity(frames, detectors(frames, spatial=True)["hybrid"], 2) if detect else torch.zeros(len(frames)-1, dtype=torch.bool)
        detection_cpu = time.process_time()-begin
        x, y, dispersion = features(model, frames)
        row = dict(order=order, detection_cpu=detection_cpu, dispersion=dispersion, alerts=(cuts.nonzero().flatten()+1).tolist())
        if comparator is not None:
            results, row["cpu"] = comparator(x, y, cuts)
            modes = ("copy", "single", *results)
        else:
            modes = ("copy", "single", "reset", "decay", "dual")
        for mode in modes:
            if mode == "copy":
                loss, stats = y.square().flatten(1).mean(1), {}
            elif comparator is not None and mode in results:
                loss, stats = results[mode], {}
            else:
                loss, stats = replay(x, y, cuts, mode)
            stats["all"] = loss.mean().item()
            for group, offset, size in (("initial", 0, 94), ("return", len(order), 94), ("early", len(order), 12)):
                stats[group] = {k: loss[i*96:i*96+size].mean().item()
                                for i, k in enumerate(order, offset)}
            row[mode] = stats
        rows.append(row)
    return rows


if __name__ == "__main__":
    run(evaluate, range(515, 520))
