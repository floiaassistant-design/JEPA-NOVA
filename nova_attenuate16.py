"""E16t: does acting on E16s discordance lower image error?"""
import json
from pathlib import Path
import sys

import numpy as np

from nova_consistency16 import crop, features, forecasts, run, vectors


def predictions(a, b, c):
    scores = features(vectors(a, b), vectors(b, c))
    out, _ = forecasts(b, c)
    still = out["still"]
    delta = out["local"]-still

    def damp(index):
        risk = scores[:, index].reshape(4, 6).repeat(8, 0).repeat(8, 1)
        return still+delta/(1+risk)

    return dict(still=still, blend=out["blend"], local=out["local"],
                half=still+.5*delta, speed=damp(2), vector=damp(0))


def evaluate(frames):
    errors = {}
    for a, b, c, d in frames.reshape(-1, 4, 48, 64):
        for key, pred in predictions(a, b, c).items():
            errors.setdefault(key, []).append((pred-crop(d))/255.)
    mse, mae, blocks = {}, {}, {}
    for key, rows in errors.items():
        e = np.stack(rows)
        blocks[key] = (e*e).reshape(-1, 4, 8, 6, 8).mean((2, 4))
        mse[key] = float(blocks[key].mean())
        mae[key] = float(np.abs(e).mean())
    gap = blocks["vector"]-blocks["local"]
    success = (mse["vector"] <= .98*min(mse["local"], mse["blend"])
               and mse["vector"] < mse["speed"] and mae["vector"] <= 1.01*mae["local"])
    return dict(mse=mse, mae=mae, blocks=gap.size, wins=int((gap < 0).sum()),
                losses=int((gap > 0).sum()), saved=float(-gap[gap < 0].sum()),
                added=float(gap[gap > 0].sum()), success=success)


if __name__ == "__main__":
    print(json.dumps(run(Path(sys.argv[1]), evaluate, "E16t"), allow_nan=False, indent=2))
