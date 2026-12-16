"""E7e. Leave one Greatest Hits recording out. Attribution in docs/RESEARCH.md."""
import json
from pathlib import Path
import time

import torch

from continual import features, run, weights
from sound_motion import amplitude, audio_history

HITS = json.loads(Path(__file__).with_name("hit_times.json").read_text())


def bands(samples, ends, rate):
    width = rate // 50
    if rate % 50 or rate < 16000 or ends.min() < 10*width or ends.max() > len(samples):
        raise ValueError("need complete 200 ms windows and suitable sample rate")
    offsets = torch.arange(-10*width, 0)
    window = torch.hann_window(width)
    rows = []
    for chunk in ends.split(64):
        blocks = samples[chunk[:, None]+offsets].reshape(-1, 10, width)
        power = torch.fft.rfft(blocks*window).abs().square()
        levels = torch.stack([power[..., i:j].sum(-1) for i, j in
                              ((0, 10), (10, 40), (40, 160))], -1)
        recent = levels[:, -2:].mean(1).sqrt()
        past = levels[:, :-2].mean(1).sqrt()
        rows.append((recent-past)/(recent+past+1e-8))
    return torch.cat(rows)


def event_rows(timestamps, times):
    start = torch.searchsorted(timestamps, torch.tensor(times, dtype=torch.float64))
    indices = start[:, None]+torch.arange(3)
    if indices.max() >= len(timestamps):
        raise ValueError("incomplete event")
    return indices


def prepare(path, frames, info):
    samples, ends, rate, keep = audio_history(path, frames, info)
    ends = ends[keep]
    start = time.process_time()
    cues = {}
    for suffix, times in (("", ends), ("_delay", ends-rate)):
        cues["volume"+suffix] = amplitude(samples, times, rate)[:, None]
        cues["bands"+suffix] = bands(samples, times, rate)
    info["cue_cpu"] = time.process_time()-start
    return frames, keep, cues, ends.double()/rate


def moments(x, y, cue=None):
    if cue is not None:
        mod = x[:, :, [4, 9], None]*cue[:, None, None, :]
        x = torch.cat((x, mod.flatten(2)), 2)
    joined = torch.cat((x, y.unsqueeze(-1)), 2).double()
    return joined.transpose(1, 2) @ joined / joined.size(1)


def errors(stats, w):
    v = torch.cat((w, w.new_tensor([-1.])))
    return ((stats @ v)*v).sum(1).clamp_min(0)


def heldout(matrices, key):
    state = sum(m.sum(0) for name, m in matrices.items() if name != key)
    return weights(state[:-1])


@torch.no_grad()
def evaluate(model, videos, seed, lag):
    by_method, rows, markers = {}, {}, {}
    for key, (frames, keep, cues, timestamps) in videos.items():
        x, y, dispersion = features(model, frames)
        x, y = x[keep], y[keep]
        rows[key] = dict(dispersion=dispersion, count=len(x))
        markers[key] = event_rows(timestamps, HITS[key])
        for method, cue in dict(vision=None, **cues).items():
            matrices = [moments(x[i:i+64], y[i:i+64], None if cue is None else cue[i:i+64])
                        for i in range(0, len(x), 64)]
            by_method.setdefault(method, {})[key] = torch.cat(matrices)
    for key, row in rows.items():
        losses = {"copy": by_method["vision"][key][:, -1, -1]}
        for name, matrices in by_method.items():
            losses[name] = errors(matrices[key], heldout(matrices, key))
        row["all"] = {k: v.mean().item() for k, v in losses.items()}
        events = {k: v[markers[key]].mean(1) for k, v in losses.items()}
        row["event"] = {k: v.mean().item() for k, v in events.items()}
        row["hits"] = len(markers[key])
        row["wins"] = (events["bands"] < events["vision"]).sum().item()
    return rows


if __name__ == "__main__":
    run(evaluate, range(545, 550), tuple(HITS), prepare, limit=1200)
