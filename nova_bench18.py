"""E18a: paired pixel-to-identity evaluation, without training or calibration."""
import argparse
import json
import platform
import resource
import time
import zlib

import numpy as np

from nova_identity17 import GROUPS, patterns
from nova_visual import Tracker

MODES = ("position", "motion", "appearance", "combined")
SHAPE = (40, 80)


def sequence(rng, group, speed, follows, damage):
    """Return observed frames separately from scoring-only annotations."""
    y = int(rng.integers(10, 31))
    last = np.array([[y, 16], [y, 64]])
    first = last+np.array([[0, -speed], [0, speed]])
    swap = int((speed == 6) == follows)
    after = last[::-1] if swap else last
    future = after+(after-last)//8
    future[:, 1] += rng.integers(-1, 2, 2)
    textures = patterns(rng, group)
    frames = rng.integers(0, 25, (10, *SHAPE), dtype=np.uint8)
    side = int(rng.integers(2))
    for t, centers in ((0, first), (1, last), (9, after)):
        for i, (cy, cx) in enumerate(centers):
            if t == 9 and damage == "missing" and i == side:
                continue
            patch = textures[i]
            if t == 9 and group == "reflected":
                patch = patch[:, ::-1]
            patch = np.rint(patch+rng.normal(0, 20, patch.shape)).clip(1, 255)
            if t == 9 and damage == "edge":
                width = int(rng.integers(1, 3))
                cut = slice(0, width) if rng.integers(2) else slice(-width, None)
                patch[:, cut] = 0
            frames[t, cy-6:cy+6, cx-6:cx+6] = patch
    return frames, dict(swap=swap, centers=last, future=future, group=group, damage=damage)


def dataset(seed, balanced):
    rng = np.random.default_rng(seed)
    for group in GROUPS:
        for speed in (1, 6):
            order = rng.permutation(16)
            for i in range(16):
                damage = "missing" if order[i] == 0 else "edge" if order[i] <= 4 else "clean"
                frames, truth = sequence(rng, group, speed, i < (8 if balanced else 12), damage)
                yield [zlib.compress(x.tobytes(), level=1) for x in frames], truth


def infer(packets, mode):
    tracker = Tracker(mode)
    for packet in packets:
        frame = np.frombuffer(zlib.decompress(packet), np.uint8).reshape(SHAPE)
        result = tracker.step(frame)
    return result


def score(result, truth):
    points = np.asarray(result["points"]).reshape(-1, 2)
    distances = np.linalg.norm(truth["centers"][:, None]-points, axis=2)
    missed = int((~(distances <= 3).any(1)).sum())
    valid = not missed and "forced_swap" in result
    row = dict(missed=missed, valid=valid, group=truth["group"], damage=truth["damage"],
               correct=False, accepted=False, margin=-1.)
    if valid:
        row.update(correct=result["forced_swap"] == truth["swap"],
                   accepted=result["state"] == "matched", margin=result.get("margin", 0.))
        for key in ("forced_next", "forced_positions"):
            row[key] = float(np.linalg.norm(np.asarray(result[key])-truth["future"], axis=1).mean())
    return row


def metrics(rows):
    valid = [r for r in rows if r["valid"]]
    accepted = [r for r in valid if r["accepted"]]
    ok = sum(r["correct"] for r in valid)
    selected = sum(r["correct"] for r in accepted)
    result = dict(n=len(rows), missed_objects=sum(r["missed"] for r in rows),
                  no_match=len(rows)-len(valid), swaps=len(valid)-ok, correct=ok,
                  yield_rate=ok/len(rows), accepted=len(accepted), selective_correct=selected,
                  coverage=len(accepted)/len(rows), selective_yield=selected/len(rows),
                  precision=selected/len(accepted) if accepted else None)
    if valid:
        result.update(next_error=float(np.mean([r["forced_next"] for r in valid])),
                      copy_error=float(np.mean([r["forced_positions"] for r in valid])))
    return result


def benchmark(data, mode):
    rows, times, cpu = [], [], 0
    for packets, truth in data:
        start = time.process_time_ns()
        wall = time.perf_counter_ns()
        output = infer(packets, mode)
        times.append((time.perf_counter_ns()-wall)/1e6)
        cpu += time.process_time_ns()-start
        rows.append(score(output, truth))
    valid = [r for r in rows if r["valid"]]
    ranked = sorted(valid, key=lambda x: -x["margin"])
    result = metrics(rows)
    if mode in ("appearance", "combined") and len(valid) >= 2:
        result["top_half"] = metrics(ranked[:len(valid)//2])
    result["groups"] = {g: metrics([r for r in rows if r["group"] == g]) for g in GROUPS}
    result["damage"] = {g: metrics([r for r in rows if r["damage"] == g])
                        for g in ("clean", "edge", "missing")}
    result.update(cpu_ms=cpu/1e6/len(rows), median_ms=float(np.median(times)),
                  p95_ms=float(np.percentile(times, 95)))
    return result


def trial(seed):
    results = {}
    for key, balanced in (("primary", False), ("balanced", True)):
        data = list(dataset(seed+100*balanced, balanced))
        results[key] = {m: benchmark(data, m) for m in MODES}
    p, b = results["primary"], results["balanced"]
    c = p["combined"]
    gates = dict(improvement=c["yield_rate"] >= .03+max(p[m]["yield_rate"] for m in ("motion", "appearance")),
                 forecast=c["next_error"] <= .9*c["copy_error"],
                 cost=c["cpu_ms"] <= 2*p["appearance"]["cpu_ms"],
                 control=b["combined"]["yield_rate"] >= b["appearance"]["yield_rate"]-.03)
    return dict(seed=seed, results=results, gates=gates, success=all(gates.values()))


def run():
    start = time.process_time()
    trials = [trial(i) for i in range(110311, 110316)]
    cpu = time.process_time()-start
    count = sum(x["success"] for x in trials)
    return dict(experiment="E18a", python=platform.python_version(), numpy=np.__version__,
                zlib=zlib.ZLIB_RUNTIME_VERSION, cpu_seconds=cpu,
                peak_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
                trained_parameters=0, trials=trials, count=count, passed=count >= 4 and cpu <= 30)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--demo", help="Save a separate, unscored crossing as .npy")
    args = parser.parse_args()
    if args.demo:
        frames, _ = sequence(np.random.default_rng(42), "distinct", 6, True, "clean")
        np.save(args.demo, frames, allow_pickle=False)
    else:
        print(json.dumps(run(), allow_nan=False, indent=2))
