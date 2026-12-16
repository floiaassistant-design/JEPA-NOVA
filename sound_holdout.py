"""E7b: freeze the audiovisual predictor and score later frames."""
import time

import torch

from continual import features, run, weights
from sound_motion import SOUND, augment, prepare


def frozen_losses(x, y, train, test):
    state = torch.zeros(x.size(-1), x.size(-1)+1, dtype=torch.float64)
    prefix = []
    for f, target in zip(x[train], y[train]):
        prediction = f @ weights(state).to(f)
        prefix.append((prediction-target).square().mean())
        state[:, :-1].addmm_(f.double().T, f.double())
        state[:, -1].addmv_(f.double().T, target.double())
    later = x[test] @ weights(state).to(x)
    return torch.stack(prefix)[16:], (later-y[test]).square().mean().item()


@torch.no_grad()
def evaluate(model, videos, seed, lag):
    out = {}
    for key, (frames, keep, aligned, delayed) in videos.items():
        x, y, dispersion = features(model, frames)
        starts = torch.arange(len(x))[keep]
        train, test = starts+2 < 224, starts >= 224
        x, y = x[keep], y[keep]
        prefix = {}
        row = dict(count=test.sum().item(), dispersion=dispersion,
                   copy=y[test].square().mean().item())
        for name, cue in (("vision", None), ("aligned", aligned), ("delayed", delayed)):
            start = time.process_time()
            prefix[name], row[name] = frozen_losses(
                x if cue is None else augment(x, cue), y, train, test)
            row[name+"_cpu"] = time.process_time()-start
        best = (prefix["vision"]-prefix["aligned"]).argmax()
        rest = torch.arange(len(prefix["aligned"])) != best
        row["best_target"] = int(starts[train][16:][best])+2
        row["prefix"] = {k: v.mean().item() for k, v in prefix.items()}
        row["without_best"] = {k: v[rest].mean().item() for k, v in prefix.items()}
        out[key] = row
    return out


if __name__ == "__main__":
    run(evaluate, range(535, 540), SOUND, prepare, limit=300)
