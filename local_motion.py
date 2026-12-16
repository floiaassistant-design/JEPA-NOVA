"""E7l: diagnose local motion, camera translation and audiovisual synchrony."""
import argparse
import json
from pathlib import Path
import platform
import statistics
import time

import torch
from torch.nn import functional as F

from contacts import classify, envelope
from delayed_confirmation import evaluate, summarize
from filmed import decode
from impact_detection import pool
from impacts import bands
from sound_motion import audio_history

RADIUS = 2
MODES = ("original", "profile", "fusion", "blocks", "registered")


def block_features(residual):
    """Same 20x28 support for raw and registered residuals."""
    blocks = F.avg_pool2d(residual, 4, stride=4).flatten(1)
    peak = blocks.amax(1)
    concentration = peak / blocks.sum(1).clamp_min(1e-8)
    return torch.stack((peak, concentration), 1)


def local_motion(previous, current):
    """Estimate a small global translation from past/current frames only.

    Use a clipped absolute difference to limit the influence of moving
    objects. Compare all shifts on exactly the same central support.
    A small displacement penalty favors zero in ambiguous regions.
    """
    if previous.shape != current.shape or previous.ndim != 4 or previous.shape[1:] != (1, 24, 32):
        raise ValueError("expected matching N x 1 x 24 x 32 tensors")
    raw, aligned, offsets = [], [], []
    shifts = sorted(((dy, dx) for dy in range(-2, 3) for dx in range(-2, 3)),
                    key=lambda s: (abs(s[0])+abs(s[1]), s))
    for before, after in zip(previous.split(64), current.split(64)):
        center = after[:, :, 2:22, 2:30]
        best = torch.full((len(before),), float("inf"), dtype=before.dtype)
        chosen = torch.zeros((len(before), 2), dtype=torch.long)
        residue = (center - before[:, :, 2:22, 2:30]).abs()
        plain = residue.clone()
        for dy, dx in shifts:
            diff = (center - before[:, :, 2+dy:22+dy, 2+dx:30+dx]).abs()
            score = diff.clamp_max(.1).flatten(1).mean(1) + .001*(abs(dy)+abs(dx))
            improve = score < best
            best = torch.where(improve, score, best)
            residue = torch.where(improve[:, None, None, None], diff, residue)
            chosen[improve] = torch.tensor([dy, dx])
        raw.append(block_features(plain))
        aligned.append(block_features(residue))
        offsets.append(chosen)
    return torch.cat(raw), torch.cat(aligned), torch.cat(offsets)


def visual_views(frames):
    before, after = frames[:-2], frames[1:-1]
    diff = (after-before).abs().flatten(1)
    raw = torch.stack((diff.mean(1), diff.quantile(.95, dim=1)), 1)
    blocks, registered, shifts = local_motion(before, after)
    return dict(fusion=raw, blocks=blocks, registered=registered), shifts


def visual_windows(values, times, probes, delay=0.):
    if delay < 0:
        raise ValueError("future visual evidence is forbidden")
    return pool(values, times, probes-delay)


@torch.no_grad()
def extract(path, annotations, info):
    frames, meta = decode(path)
    info.update(meta)
    frames = F.interpolate(frames[:1200], (24, 32), mode="bilinear", align_corners=False)
    samples, all_ends, rate, keep = audio_history(path, frames, info)
    ends = all_ends[keep]
    all_times = all_ends.double()/rate
    t = ends.double()/rate
    limit = min(t[-1].item(), 39.95)

    def events(kind):
        return torch.tensor([v for v in annotations[kind] if 2 <= v < limit-.15],
                            dtype=torch.float64)

    hit, scratch = events("hit"), events("scratch")
    mids = (hit[:-1]+hit[1:])/2 + .05
    stream = t[(t >= 2.) & (t < 39.95)]
    probes = torch.cat((hit+.1, mids, scratch+.1, stream))
    labels = torch.arange(len(hit)+len(mids)+len(scratch)) < len(hit)
    sound = pool(bands(samples, ends, rate), t, probes)
    last = torch.searchsorted(t, probes, right=True)-1
    profile = torch.cat((sound, envelope(samples, ends[last], rate)), 1)
    start = time.process_time()
    visual, shifts = visual_views(frames)
    inputs = dict(original=sound, profile=profile)
    for mode, value in visual.items():
        inputs[mode] = torch.cat((profile, visual_windows(value, all_times, probes)), 1)
        inputs[mode+"_delayed"] = torch.cat(
            (profile, visual_windows(value, all_times, probes, 1.)), 1)
    info["visual_cpu"] = time.process_time()-start
    info["shift_fraction"] = (shifts[keep] != 0).any(1).float().mean().item()
    return dict(inputs=inputs, labels=labels, hits=hit.tolist(), other=annotations,
                intervals=len(mids), times=stream)


def predict_views(train, record):
    predictions = {mode: classify(train, record, mode) for mode in MODES}
    for mode in ("fusion", "blocks", "registered"):
        # Same aligned training data and coefficients; alter only test visual inputs.
        shifted = dict(record, inputs=dict(record["inputs"],
                       **{mode: record["inputs"][mode+"_delayed"]}))
        predictions[mode+"_delayed"] = classify(train, shifted, mode)
    return predictions


def run(data):
    train = list(data["train"].values())
    names = (*MODES, "fusion_delayed", "blocks_delayed", "registered_delayed")
    rows = {name: {} for name in names}
    ranking = {name: {} for name in names}
    for key, record in data["test"].items():
        predictions = predict_views(train, record)
        for name in names:
            rows[name][key] = evaluate(record, predictions, name, .2,
                                       0. if name == "original" else .05)
            ranking[name][key] = predictions[name][1]
    summary = {}
    for name in names:
        values = list(rows[name].values())
        scores = [v for v in ranking[name].values() if v is not None]
        summary[name] = dict(summarize(values),
                             f1_sd=statistics.stdev(v["f1"] for v in values),
                             auc=statistics.mean(scores) if scores else None)
    return dict(test=rows, ranking=ranking, summary=summary,
                coefficients={mode: train[0]["inputs"][mode].shape[1] for mode in MODES})


def main():
    from contacts import splits
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("directory", type=Path)
    args = p.parse_args()
    torch.set_num_threads(1)
    root = Path(__file__).parent
    records = dict(train=splits()["train"],
                   test=json.loads((root/"e7k_times.json").read_text()))
    old = json.loads((root/"reports/e7k.json").read_text())["sources"]
    sources, data = {}, {}
    for group, items in records.items():
        data[group] = {}
        for key, labels in items.items():
            begin = time.process_time()
            sources[key] = {}
            data[group][key] = extract(args.directory/key, labels, sources[key])
            if sources[key]["sha256"] != old[key]["sha256"]:
                raise ValueError("source bytes changed: "+key)
            sources[key]["cpu"] = time.process_time()-begin
    begin = time.process_time()
    results = run(data)
    print(json.dumps(dict(python=platform.python_version(), torch=str(torch.__version__),
                          sources=sources, results=results, cpu=time.process_time()-begin),
                     indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
