"""E7i: confirm an onset with the concurrent envelope score."""
import json
from pathlib import Path
import statistics

from contacts import classify, evaluate, main, splits

THRESHOLDS = dict(original=.2, negative=.125, profile=.225)


def confirm(record, predictions, threshold):
    scores, _ = predictions["original"]
    if threshold is not None:
        scores = scores.masked_fill(predictions["profile"][0] < threshold, -float("inf"))
    row = evaluate(record, (scores, None), THRESHOLDS["original"])
    row.pop("auc")
    return row


def choose(records, predictions):
    best = None
    for t in [None]+[i/40 for i in range(21)]:
        rows = [confirm(r, predictions[k], t) for k, r in records.items()]
        recall = sum(r["matched"] for r in rows)/sum(len(r["hits"]) for r in records.values())
        f1 = statistics.mean(r["f1"] for r in rows)
        rank = (recall >= .75, f1 if recall >= .75 else recall)
        if best is None or rank > best[0]:
            best = rank, dict(threshold=t, validation_f1=f1, validation_recall=recall)
    return best[1]


def run(data):
    train = list(data["train"].values())

    def predictions(record):
        return {k: classify(train, record, k) for k in THRESHOLDS}

    valid = data["validation"]
    selected = choose(valid, {k: predictions(v) for k, v in valid.items()})
    test = {}
    for key, record in data["test"].items():
        preds = predictions(record)
        row = {k: evaluate(record, preds[k], t) for k, t in THRESHOLDS.items()}
        row["confirmed"] = confirm(record, preds, selected["threshold"])
        test[key] = row
    return dict(**selected, test=test)


if __name__ == "__main__":
    groups = splits()
    extra = json.loads(Path(__file__).with_name("confirmation_times.json").read_text())
    if set(extra).intersection(set().union(*groups.values())):
        raise ValueError("test source already used")
    groups["test"] = extra
    main(groups, run)
