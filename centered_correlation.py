"""E8g: factorial ablation of centering and correlation scale."""
import json
import platform
import time
from functools import partial

import torch

from spatial_correlation import Correlation, trial


def passes(split):
    scores = split["scores"]
    latent = split["latents"]["centered_sum"]
    error = scores["centered_sum"]["mse"]
    return (error <= .8 * min(scores[k]["mse"] for k in ("corr", "static_1", "no_corr"))
            and error <= 1.05 * scores["dual"]["mse"]
            and latent["effective_rank"] >= 2 and latent["active"] >= 2)


def run():
    torch.set_num_threads(1)
    variants = [("raw_sum", partial(Correlation, gain=48)),
                ("centered_mean", partial(Correlation, center=True)),
                ("centered_sum", partial(Correlation, center=True, gain=48))]
    results = {}
    for seed in (9401, 9402, 9403):
        start = time.process_time()
        row = trial(seed, variants)
        row["raw_gate"] = row.pop("gate")
        row["gate"] = passes(row["splits"]["known"])
        row["cpu"] = time.process_time() - start
        results[str(seed)] = row
    return dict(python=platform.python_version(), torch=str(torch.__version__), seeds=results)


if __name__ == "__main__":
    print(json.dumps(run(), indent=2, allow_nan=False))
