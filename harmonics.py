"""E3g: inspect half the dominant frequency before routing by order."""
import json
import platform
import time

import torch
from torch.nn import functional as F

from acoustic import N, evaluate, spectrum, trial
from intervals import NOISE
from motion import credit
from routing import continuous


def select_peak(audio):
    amplitude, index = audio.max(-1)
    center = (index.float() / 2).round().long()
    band = (center[..., None] + torch.arange(-2, 3)).clamp(0, audio.size(-1) - 1)
    lower, offset = audio.gather(-1, band).max(-1)
    candidate = band.gather(-1, offset[..., None]).squeeze(-1)
    return torch.where(lower >= 0.4 * amplitude, candidate, index)


@torch.no_grad()
def probe(model, held, targets, seed, mode):
    start = time.process_time()
    control = evaluate(model, held, targets, seed, mode)
    images = torch.eye(N)
    gallery = model.encode(images)
    p = held.repeat_interleave(64)
    a = torch.arange(4).repeat(len(p) // 4)
    rows = []
    for harmonic in (1, 2, 3):
        for sigma in NOISE:
            raw, freq = continuous(len(p) // 4, seed, harmonic != 1, sigma,
                                   harmonic, return_freq=True)
            base = spectrum(raw, mode)
            row = dict(harmonic=harmonic, sigma=sigma)
            for name, indices in (("fixed", base.argmax(-1)), ("half", select_peak(base))):
                # Preserve the selected bin only. The frozen reader uses its sign.
                x = F.one_hot(indices, base.size(-1)).float()
                audio = torch.stack((x, x.flip(1), x, x.flip(1)), 1).flatten(0, 1)
                pred, _ = model(images[p], a, audio, "fixed")
                gap = indices[:, 1] - indices[:, 0]
                row[name] = dict(accuracy=credit(pred, gallery, targets[p, a]),
                                 mae_hz=(indices * (8000 / 512) - freq).abs().mean().item(),
                                 order=(gap > 0).float().mean().item(),
                                 ties=(gap == 0).float().mean().item())
            rows.append(row)
    return dict(control=control, conditions=rows, evaluation_cpu=time.process_time() - start)


if __name__ == "__main__":
    report = dict(python=platform.python_version(), torch=str(torch.__version__),
                  results=[trial(s, "fine", evaluator=probe) for s in range(285, 290)])
    print(json.dumps(report, indent=2, allow_nan=False))
