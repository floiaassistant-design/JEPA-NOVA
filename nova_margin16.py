"""E16w: selective motion alerts without access to object masks."""
import json
import platform
import resource
import time

import numpy as np

from nova_follow16 import DIRECTIONS, GRID, cases, match

ARMS = ("always", "recent", "both")


def decide(a, b, c):
    v, recent = match(b, c, GRID, with_margin=True)
    u, past = match(a, b, GRID+v, with_margin=True)
    accept = np.stack([np.ones(len(v), bool), recent >= .15, np.minimum(recent, past) >= .15], 1)
    return v, np.any(u != v, axis=1), accept


def occupancy(mask):
    return mask.reshape(4, 8, 6, 8).sum((1, 3)).ravel()


def support(visible, masks, dy, dx):
    common = visible.copy()
    if masks:
        # A pixel now at p was at p-d in B and p-2d in A.
        for t in (1, 2):
            common &= ~np.roll(masks[0], (dy*t, dx*t), (0, 1))[8:-8, 8:-8]
    return occupancy(visible), occupancy(common)


def sample(a, b, c, visible, masks, dy, dx):
    v, false, straight = decide(a, b, c)
    _, true, turn = decide(c, b, c)
    count, shared = support(visible, masks, dy, dx)
    return count, shared, (v == (-dy, -dx)).all(1), false, straight, true, turn


def summarize(rows, detail=False):
    count, shared, exact, false, straight, true, turn = map(np.concatenate, zip(*rows))

    def group(mask):
        n = int(mask.sum())
        result = dict(n=n, pixels=int(count[mask].sum()), shared=int(shared[mask].sum()))
        for i, key in enumerate(ARMS):
            f = mask & straight[:, i]
            t = mask & turn[:, i]
            fp, tp = int((f & false).sum()), int((t & true).sum())
            result[key] = dict(straight=int(f.sum()), turns=int(t.sum()), fp=fp, tp=tp,
                               false_rate=fp/int(f.sum()) if f.any() else None,
                               recall=tp/n if n else None)
        return result

    seen = count > 0
    result = dict(visible=group(seen), exact=group(seen & exact), background=group(~seen))
    if detail:
        for label, region in (("minor", count <= 32), ("major", count > 32)):
            for name, condition in (("lost", shared < count), ("intact", shared == count)):
                result[label+"_"+name] = group(seen & region & condition)
    return result


def passes(row):
    x, ref = row["both"], row["always"]
    return (row["n"] > 0 and min(x["straight"], x["turns"]) >= .7*row["n"]
            and ref["false_rate"] > 0 and x["false_rate"] <= .75*ref["false_rate"]
            and x["recall"] >= ref["recall"]-.05)


def trial(seed):
    rng = np.random.default_rng(seed)
    data = {k: {s: [] for s in (1, 2, 3)} for k in ("clear", "bar")}
    for y, x in DIRECTIONS:
        for s in (1, 2, 3):
            for _ in range(4):
                for key, *args in cases(rng, y*s, x*s):
                    data[key][s].append(sample(*args, y*s, x*s))
    overall = {k: summarize(sum(groups.values(), []), True) for k, groups in data.items()}
    detail = {k: {str(s): summarize(rows) for s, rows in groups.items()} for k, groups in data.items()}
    return dict(seed=seed, overall=overall, by_speed=detail, success=passes(overall["bar"]["visible"]))


def run():
    start = time.process_time()
    trials = [trial(i) for i in range(106131, 106136)]
    cpu = time.process_time()-start
    count = sum(t["success"] for t in trials)
    return dict(experiment="E16w", python=platform.python_version(), numpy=np.__version__,
                cpu_seconds=cpu, peak_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
                trained_parameters=0, trials=trials, count=count, passed=count >= 4 and cpu <= 20)


if __name__ == "__main__":
    print(json.dumps(run(), allow_nan=False, indent=2))
