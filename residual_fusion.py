"""E7m: bounded visual correction of a frozen audio classifier."""
import argparse
import json
from pathlib import Path
import platform
import statistics
import time

import torch

from contacts import classify, splits
from delayed_confirmation import evaluate, summarize
from impact_detection import predict
from local_motion import extract

CAPS = (0., .05, .10, .20)
MIN_GAIN = .01
MAX_RECALL_LOSS = .02


def training_rows(record, mode):
    return record["inputs"][mode][:len(record["labels"])]


def crossfit_residual(train):
    """Learn visual correction on audio errors from held-out training films."""
    if len(train) < 2:
        raise ValueError("need at least two training films")
    visuals, targets = [], []
    for i, record in enumerate(train):
        others = train[:i] + train[i+1:]
        x = torch.cat([training_rows(r, "profile") for r in others])
        y = torch.cat([r["labels"] for r in others])
        audio = predict(x, y, training_rows(record, "profile"))
        targets.append(record["labels"].float()-y.float().mean()-audio)
        visuals.append(training_rows(record, "blocks")[:, -4:])
    v, target = torch.cat(visuals), torch.cat(targets)
    center = v.mean(0)
    scale = v.std(0, unbiased=False).clamp_min(1e-8)
    z = (v-center)/scale
    w = torch.linalg.solve(z.T@z/len(z)+.1*torch.eye(z.shape[1]),
                           z.T@target/len(z))
    return center, scale, w


def residual(model, visual):
    center, scale, w = model
    return ((visual-center)/scale)@w


def corrected(audio, correction, cap):
    if cap < 0 or not torch.isfinite(torch.tensor(cap)):
        raise ValueError("invalid correction bound")
    if audio.shape != correction.shape:
        raise ValueError("misaligned scores")
    if cap == 0:
        return audio
    return audio + correction.clamp(-cap, cap)


def views(train, record, model):
    predictions = {mode: classify(train, record, mode)
                   for mode in ("original", "profile", "blocks")}
    n = len(record["labels"])
    return predictions, residual(model, record["inputs"]["blocks"][n:, -4:]), residual(
        model, record["inputs"]["blocks_delayed"][n:, -4:])


def score(record, view, cap, delayed=False):
    predictions, aligned, shifted = view
    updated = dict(predictions, corrected=(corrected(predictions["profile"][0],
                   shifted if delayed else aligned, cap), None))
    return evaluate(record, updated, "corrected", .2, .05)


def choose_cap(summaries):
    baseline = summaries[0.]
    eligible = [cap for cap in CAPS[1:] if
                summaries[cap]["f1"] >= baseline["f1"] + MIN_GAIN and
                summaries[cap]["recall"] >= baseline["recall"] - MAX_RECALL_LOSS]
    return max(eligible, key=lambda cap: (summaries[cap]["f1"], -cap)) if eligible else 0.


def run(data):
    train = list(data["train"].values())
    model = crossfit_residual(train)
    validation = data["validation"]
    valid_views = {k: views(train, record, model) for k, record in validation.items()}
    curves = {cap: summarize([score(r, valid_views[k], cap)
                             for k, r in validation.items()]) for cap in CAPS}
    selected = choose_cap(curves)
    methods = ("original", "profile", "blocks", "selected", "selected_delayed",
               "fixed_010", "fixed_010_delayed")
    rows = {name: {} for name in methods}
    correction_stats = {}
    for key, record in data["test"].items():
        v = views(train, record, model)
        for name in ("original", "profile", "blocks"):
            rows[name][key] = evaluate(record, v[0], name, .2,
                                       0. if name == "original" else .05)
        for name, cap, delayed in (("selected", selected, False),
                                   ("selected_delayed", selected, True),
                                   ("fixed_010", .1, False),
                                   ("fixed_010_delayed", .1, True)):
            rows[name][key] = score(record, v, cap, delayed)
        correction_stats[key] = dict(mean=v[1].mean().item(),
                                     sd=v[1].std(unbiased=False).item(),
                                     clipped_at_fixed=(v[1].abs()>.1).float().mean().item())
    summary = {}
    for name, group in rows.items():
        values = list(group.values())
        summary[name] = dict(summarize(values),
                             f1_sd=statistics.stdev(v["f1"] for v in values))
    return dict(selected_cap=selected, validation=curves, test=rows, summary=summary,
                correction_stats=correction_stats,
                visual_model=dict(center=model[0].tolist(), scale=model[1].tolist(),
                                  coefficients=model[2].tolist()),
                coefficients=dict(original=6, audio=16, residual=4, fusion=20))


def main():
    from frozen_transfer import check_sources, digest
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("directory", type=Path)
    p.add_argument("annotations", type=Path)
    args = p.parse_args()
    torch.set_num_threads(1)
    root = Path(__file__).parent
    records = splits()
    records["test"] = json.loads(args.annotations.read_text())
    if not 3 <= len(records["test"]) <= 6:
        raise ValueError("need three to six test films")
    historical = {}
    for name in ("e7h", "e7i", "e7k"):
        report = json.loads((root/"reports"/(name+".json")).read_text())
        historical.update({k: v["sha256"] for k, v in report["sources"].items()})
    check_sources({k: digest(args.directory/k) for k in records["test"]}, historical)
    sources, data = {}, {}
    for group, items in records.items():
        data[group] = {}
        for key, labels in items.items():
            start = time.process_time()
            sources[key] = {}
            data[group][key] = extract(args.directory/key, labels, sources[key])
            if group != "test" and sources[key]["sha256"] != historical[key]:
                raise ValueError("historical media changed: "+key)
            sources[key]["cpu"] = time.process_time()-start
    start = time.process_time()
    results = run(data)
    print(json.dumps(dict(python=platform.python_version(), torch=str(torch.__version__),
                          sources=sources, results=results, cpu=time.process_time()-start),
                     indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
