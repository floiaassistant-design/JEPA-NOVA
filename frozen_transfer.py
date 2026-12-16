"""E7k: evaluate E7j with fixed parameters on previously unseen recordings."""
import argparse
import hashlib
import json
from pathlib import Path
import statistics
import sys
import time

# Frozen E7j values; no validation or optimization in this experiment.
CONFIGS = {
    "original": ("original", .2, 0.),
    "profile_instant": ("profile", .2, 0.),
    "profile_bounded": ("profile", .2, .05),
    "fusion_instant": ("fusion", .15, 0.),
    "fusion_bounded": ("fusion", .2, .05),
}


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def check_sources(sources, historical):
    seen = set(historical.values())
    for name, value in sources.items():
        if name in historical or value in seen:
            raise ValueError("duplicate recording: " + name)
        seen.add(value)


def run(data):
    from contacts import classify
    from delayed_confirmation import evaluate, summarize
    train = list(data["train"].values())
    rows = {name: {} for name in CONFIGS}
    for key, record in data["test"].items():
        predictions = {mode: classify(train, record, mode)
                       for mode in ("original", "profile", "fusion")}
        for name, (mode, threshold, wait) in CONFIGS.items():
            rows[name][key] = evaluate(record, predictions, mode, threshold, wait)
    summary = {}
    for key, group in rows.items():
        values = list(group.values())
        summary[key] = dict(summarize(values),
                            f1_sd=statistics.stdev(v["f1"] for v in values))
    return dict(configs=CONFIGS, test=rows, summary=summary)


def main():
    from contacts import main as extract_and_run
    from delayed_confirmation import groups
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("directory", type=Path)
    p.add_argument("annotations", type=Path)
    args = p.parse_args()
    records = groups(args.annotations)
    if len(records["test"]) < 3:
        raise ValueError("need at least three new recordings")
    records.pop("validation")
    historical = {}
    for report in ("e7h", "e7i", "e7j"):
        info = json.loads((Path(__file__).parent / "reports" / (report + ".json")).read_text())
        historical.update({k: v["sha256"] for k, v in info["sources"].items()})
    training = {k: digest(args.directory / k) for k in records["train"]}
    if any(historical[k] != v for k, v in training.items()):
        raise ValueError("training bytes changed")
    check_sources({k: digest(args.directory / k) for k in records["test"]}, historical)
    sys.argv = [sys.argv[0], str(args.directory)]
    extract_and_run(records, run)


if __name__ == "__main__":
    main()
