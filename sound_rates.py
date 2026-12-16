"""E7c: audio ablation with two visual memories and causal cut flags."""
import torch

from continual import features, run
from cut_history import detectors
from cut_similarity import similarity
from memory_rates import rates
from sound_motion import SOUND, augment, prepare


@torch.no_grad()
def evaluate(model, videos, seed, lag, manual=False):
    out = {}
    for key, (frames, keep, aligned, delayed) in videos.items():
        x, y, dispersion = features(model, frames)
        x, y = x[keep], y[keep]
        first = int(keep.nonzero()[0].item())
        cuts = similarity(frames, detectors(frames, spatial=True)["hybrid"], 2)
        if manual:
            if key != "nasa_13013.mp4":
                raise ValueError("manual control only defined for NASA")
            cuts[202-1] = True
        row = dict(count=len(y)-16, dispersion=dispersion,
                   alerts=(cuts.nonzero().flatten()+1).tolist())
        for mode, flags in (("enabled", cuts[first:]), ("disabled", torch.zeros_like(cuts[first:]))):
            scores = {}
            for name, cue in (("vision", None), ("aligned", aligned), ("delayed", delayed)):
                losses, elapsed = rates(x if cue is None else augment(x, cue), y, flags)
                scores[name] = losses["weighted"][16:].mean().item()
                scores[name+"_cpu"] = elapsed
            row[mode] = scores
        out[key] = row
    return out


if __name__ == "__main__":
    run(evaluate, range(540, 545), SOUND, prepare)
