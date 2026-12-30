"""E16s: rank local prediction failures using two observed motion fields."""
import json
from pathlib import Path
import platform
import resource
import subprocess
import sys
import time

import numpy as np

from nova_real_gain16 import CLIPS, excerpt
from nova_second16 import crop, forecasts, half_steps, predict

SCORES = ("discordance", "amplitude", "speed_change")
ARMS = ("local", "still", "blend")


def vectors(a, b):
    return predict(a, b, refine=half_steps)["half"][::8, ::8].reshape(-1, 2)


def features(u, v):
    p, q = (np.sum(x*x, axis=-1) for x in (u, v))
    denom = np.where(p+q > 0, p+q, 1)
    change = np.sum((v-u)**2, axis=-1)/denom
    speed = (np.sqrt(q)-np.sqrt(p))**2/denom
    return np.round(np.column_stack([change, q, speed]), 10)


def observe(a, b, c, d):
    u, v = vectors(a, b), vectors(b, c)
    scores = features(u, v)
    out, _ = forecasts(b, c)

    def blocks(image):
        return image.reshape(4, 8, 6, 8).transpose(0, 2, 1, 3).reshape(24, 64)

    active = blocks(out["local"] != out["still"]).any(1)
    mse = np.column_stack([np.mean((blocks(out[k]-crop(d))/255.)**2, axis=1) for k in ARMS])
    return scores, mse, active, np.any(u != 0, axis=1), np.any(v != 0, axis=1)


def ranking(score, losses, mse):
    # Each tied group occupies an interval of ranks. Split the whole group
    # proportionally across quartiles, independently of row order or labels.
    _, ids, sizes = np.unique(score, return_inverse=True, return_counts=True)
    end = sizes.cumsum()
    start = end-sizes
    pos = np.bincount(ids, weights=losses)
    neg = sizes-pos
    pairs = pos.sum()*neg.sum()
    auc = float(pos @ (neg.cumsum()-.5*neg)/pairs) if pairs else None
    width = len(score)/4
    quartiles = []
    for i in range(4):
        overlap = np.maximum(0., np.minimum(end, (i+1)*width)-np.maximum(start, i*width))
        weights = (overlap/sizes)[ids]/width
        quartiles.append(dict(loss_rate=float(weights @ losses),
                              **dict(zip(ARMS, (weights @ mse).tolist()))))
    return dict(auc=auc, quartiles=quartiles)


def describe(scores, mse):
    if not len(mse):
        return dict(count=0, losses=0)
    losses = mse[:, 0] > mse[:, 1]
    result = dict(count=len(mse), losses=int(losses.sum()),
                  mse=dict(zip(ARMS, mse.mean(0).tolist())))
    for name, score in zip(SCORES, scores.T):
        result[name] = ranking(score, losses, mse)
    return result


def passes(row):
    if row["count"] < 20 or min(row["losses"], row["count"]-row["losses"]) < 5:
        return False
    auc = row["discordance"]["auc"]
    q = row["discordance"]["quartiles"]
    return (auc >= .60 and auc >= row["amplitude"]["auc"]+.05
            and q[-1]["loss_rate"] >= q[0]["loss_rate"]+.10)


def evaluate(frames):
    rows = [observe(*group) for group in frames.reshape(-1, 4, 48, 64)]
    score, mse, active, prior, moving = map(np.concatenate, zip(*rows))
    main = describe(score[active], mse[active])
    both = active & prior
    return dict(blocks=len(active), repeats=int(np.all(frames[1:] == frames[:-1], (1, 2)).sum()),
                zero_motion=describe(score[~moving], mse[~moving]), active=main,
                both=describe(score[both], mse[both]), success=passes(main))


def run(folder, evaluator=evaluate, experiment="E16s"):
    results = {}
    cpu = 0.
    for name in CLIPS:
        frames = excerpt(folder/name)
        start = time.process_time()
        results[name] = evaluator(frames)
        cpu += time.process_time()-start
    count = sum(x["success"] for x in results.values())
    return dict(experiment=experiment, python=platform.python_version(), numpy=np.__version__,
                ffmpeg=subprocess.check_output(["ffmpeg", "-version"], text=True).splitlines()[0],
                cpu_seconds=cpu, peak_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
                trained_parameters=0, results=results, count=count, passed=count >= 3 and cpu <= 15)


if __name__ == "__main__":
    print(json.dumps(run(Path(sys.argv[1])), allow_nan=False, indent=2))
