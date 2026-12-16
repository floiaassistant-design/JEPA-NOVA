"""E7j: bounded causal confirmation of annotated contacts (not JEPA prediction)."""
import argparse
import json
import math
from pathlib import Path
import statistics

DELAYS = (0., .05, .10)
THRESHOLDS = tuple(i / 40 for i in range(21))
ORIGINAL = .2


def confirmed_events(scores, evidence, times, threshold, max_wait, onset=ORIGINAL):
    """Emit (candidate time, actual emission time); never backdate an alert."""
    if not (len(scores) == len(evidence) == len(times)):
        raise ValueError("unaligned scores")
    if not math.isfinite(max_wait) or max_wait < 0:
        raise ValueError("invalid waiting budget")
    pending, last, previous = None, -math.inf, -math.inf
    emitted = []
    for score, cue, now in zip(scores, evidence, times):
        now = float(now)
        if not math.isfinite(now) or now <= previous:
            raise ValueError("timestamps must strictly increase")
        previous = now
        if now - last < .2:
            continue
        if pending is not None and now - pending > max_wait + 1e-12:
            pending = None
        if pending is None and score >= onset:
            pending = now
        if pending is not None and cue >= threshold:
            emitted.append((pending, now))
            last, pending = now, None
    return emitted


def evaluate(record, predictions, mode, threshold, wait):
    from impact_stream import metrics
    times = record["times"].tolist()
    scores = predictions["original"][0].tolist()
    evidence = predictions[mode][0].tolist()
    events = confirmed_events(scores, evidence, times, threshold, wait)
    result = metrics([t for _, t in events], record["hits"], record["other"])
    result["waiting"] = [t - start for start, t in events]
    return result


def summarize(rows):
    tp = sum(r["matched"] for r in rows)
    fp = sum(r["extra"] for r in rows)
    fn = sum(r["missed"] for r in rows)
    delays = [d for r in rows for d in r["delays"]]
    waits = [d for r in rows for d in r["waiting"]]
    return dict(matched=tp, extra=fp, missed=fn,
                precision=tp / max(tp + fp, 1),
                recall=tp / (tp + fn),
                f1=statistics.mean(r["f1"] for r in rows),
                scratch=sum(r["audit"].get("scratch", 0) for r in rows),
                median_delay_ms=1000 * statistics.median(delays) if delays else None,
                median_wait_ms=1000 * statistics.median(waits) if waits else None,
                max_wait_ms=1000 * max(waits) if waits else None)


def select(records, predictions, mode, waits):
    """Only validation records are passed here. Prefer shorter waits on ties."""
    best = None
    for wait in waits:
        for threshold in THRESHOLDS:
            rows = [evaluate(r, predictions[k], mode, threshold, wait)
                    for k, r in records.items()]
            s = summarize(rows)
            feasible = s["recall"] >= .75
            rank = (feasible, s["f1"] if feasible else s["recall"],
                    -wait, -threshold)
            if best is None or rank > best[0]:
                best = rank, dict(threshold=threshold, wait=wait, validation=s)
    return best[1]


def run(data):
    from contacts import classify
    train = list(data["train"].values())
    valid = data["validation"]
    modes = ("original", "profile", "fusion")

    def predictions(record):
        return {mode: classify(train, record, mode) for mode in modes}

    pv = {k: predictions(r) for k, r in valid.items()}
    configs = {
        "original": dict(mode="original", threshold=ORIGINAL, wait=0.),
        "e7i": dict(mode="profile", threshold=.2, wait=0.),
    }
    for mode in ("profile", "fusion"):
        configs[mode + "_instant"] = dict(mode=mode, **select(valid, pv, mode, (0.,)))
        configs[mode + "_bounded"] = dict(mode=mode, **select(valid, pv, mode, DELAYS))
    # Freeze all choices before making any test predictions.
    test = {name: {} for name in configs}
    for key, record in data["test"].items():
        preds = predictions(record)
        for name, cfg in configs.items():
            test[name][key] = evaluate(record, preds, cfg["mode"],
                                       cfg["threshold"], cfg["wait"])
    return dict(configs=configs, test=test,
                summary={k: summarize(list(v.values())) for k, v in test.items()})


def groups(extra=None):
    from contacts import splits
    data = splits()
    previous = json.loads(Path(__file__).with_name("confirmation_times.json").read_text())
    known = set(previous).union(*(set(g) for g in data.values()))
    if extra is None:
        data["test"] = previous
    else:
        new = json.loads(Path(extra).read_text())
        if not new or known.intersection(new):
            raise ValueError("independent test must contain only unseen recording IDs")
        if any(Path(k).name != k or not k.endswith(".mp4") or
               not v.get("hit") or "scratch" not in v or "None" not in v
               for k, v in new.items()):
            raise ValueError("invalid test annotation format")
        data["test"] = new
    return data


def main():
    # Keep the original loader/decoder, which also records source fingerprints.
    import sys
    from contacts import main as load_and_run
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--independent-annotations", type=Path)
    args = parser.parse_args()
    data = groups(args.independent_annotations)
    def experiment(records):
        result = run(records)
        result["test_status"] = ("new recording IDs; provenance must be verified"
                                 if args.independent_annotations else
                                 "exploratory reuse of E7i test recordings")
        return result
    sys.argv = [sys.argv[0], str(args.directory)]
    load_and_run(data, experiment)


if __name__ == "__main__":
    main()
