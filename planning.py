"""E4a: goal-directed search on a frozen predictor's transition graph."""
import argparse
import json
import platform
import statistics
import time
from collections import deque
from functools import partial
from itertools import permutations

import torch

from acoustic import N, evaluate, trial
from intervals import NOISE
from sequences import audio_batch, rollout, vote, votes


def search(graph, start, goal, distances=None):
    """BFS or greedy descent. No simulator transitions enter this routine."""
    queue = deque([(start, ())])
    seen = {start}
    while queue:
        node, path = queue.popleft()
        if node == goal:
            return path
        row = graph[node]
        choices = range(len(row))
        if distances is not None:
            choices = [min(choices, key=lambda a: distances[row[a]][goal])]
        for button in choices:
            nxt = row[button]
            if nxt not in seen:
                seen.add(nxt)
                queue.append((nxt, path + (button,)))
    return None


def actual_graph(targets, axes, steps):
    action = axes * 2 + (steps < 0)
    first = targets[:, action]
    return torch.where(steps.abs() == 2, targets[first, action], first).tolist()


def predicted_graph(model, gallery, axes, decoded):
    count = len(axes)
    p = torch.arange(len(gallery)).repeat_interleave(count)
    end = rollout(model, gallery, p, axes.repeat(len(gallery))[:, None],
                  decoded.repeat(len(gallery))[:, None], True)
    return end.reshape(len(gallery), count).tolist()


def assess(graph, real, pairs, optimum, distances=None):
    start_time = time.process_time_ns()
    plans = [search(graph, s, g, distances) for s, g in pairs]
    ns = (time.process_time_ns() - start_time) / len(pairs)
    success = optimal = absent = 0
    for (node, goal), path, shortest in zip(pairs, plans, optimum):
        if path is None:
            absent += 1
            continue
        for button in path:
            node = real[node][button]
        if node == goal:
            success += 1
            optimal += len(path) == shortest
    n = len(pairs)
    return dict(success=success / n, optimal=optimal / n, absent=absent / n, cpu_ns_query=ns)


def assignment(raw, axes):
    """Assume one button per signed distance on each axis."""
    scores = votes(raw, True).clamp_min(1e-12).log()
    options = torch.tensor(list(permutations(range(4))))
    decoded = torch.empty_like(axes)
    for axis in (0, 1):
        block = scores[axes == axis]
        totals = block[torch.arange(4), options].sum(1)
        decoded[axes == axis] = torch.tensor([-2, -1, 1, 2])[options[totals.argmax()]]
    return decoded


def summarize(rows):
    """Average the eight equally sized decks within each seed and condition."""
    groups = {}
    for row in rows:
        key = tuple(row[k] for k in ("kind", "sigma", "duplicate", "joint"))
        groups.setdefault(key, []).append(row)
    result = []
    for (kind, sigma, duplicate, joint), group in groups.items():
        stats = dict(kind=kind, sigma=sigma, duplicate=duplicate, joint=joint, decks=len(group))
        for key in ("correct_buttons", "edges", "build_ns"):
            stats[key] = statistics.mean(row[key] for row in group)
        for method in ("bfs", "greedy"):
            stats[method] = {k: statistics.mean(row[method][k] for row in group)
                             for k in group[0][method]}
        result.append(stats)
    return result


@torch.no_grad()
def probe(model, held, targets, seed, mode, compare=False):
    start_time = time.process_time()
    control = evaluate(model, held, targets, seed, mode)
    gallery = model.encode(torch.eye(N))
    distances = torch.cdist(gallery, gallery).tolist()
    pairs = list(permutations(held.tolist(), 2))
    rng = torch.Generator().manual_seed(seed + 39000)
    rows = []
    for deck in range(8):
        order = torch.randperm(8, generator=rng)
        axes = order // 4
        steps = torch.tensor([-2, -1, 1, 2])[order % 4]
        for duplicate in ((False, True) if compare else (False,)):
            moves = steps.clone()
            if duplicate:
                # Alternate which two-step button is replaced on each axis.
                for axis in (0, 1):
                    sign = 1 if (axis + deck) % 2 else -1
                    moves[(axes == axis) & (steps == 2 * sign)] = sign
            real = actual_graph(targets, axes, moves)
            optimum = [len(search(real, s, g)) for s, g in pairs]
            for kind, sigma in [("ideal", 0.)] + [(k, s) for k in ("pure", "missing") for s in NOISE]:
                raw = audio_batch(1000 + seed * 8 + deck, moves, False, kind == "missing", sigma)
                for joint in ((False, True) if compare and kind != "ideal" else (False,)):
                    begin = time.process_time_ns()
                    if kind == "ideal":
                        decoded = moves
                    else:
                        decoded = assignment(raw, axes) if joint else vote(raw, True)
                    graph = predicted_graph(model, gallery, axes, decoded)
                    ns = time.process_time_ns() - begin
                    rows.append(dict(deck=deck, kind=kind, sigma=sigma, build_ns=ns,
                                     duplicate=duplicate, joint=joint,
                                     correct_buttons=int((decoded == moves).sum()),
                                     edges=(torch.tensor(real) == torch.tensor(graph)).float().mean().item(),
                                     bfs=assess(graph, real, pairs, optimum),
                                     greedy=assess(graph, real, pairs, optimum, distances)))
    return dict(control=control, pairs=len(pairs), conditions=summarize(rows),
                evaluation_cpu=time.process_time() - start_time)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--compare", action="store_true")
    compare = parser.parse_args().compare
    seeds = range(350, 355) if compare else range(345, 350)
    evaluator = partial(probe, compare=compare)
    report = dict(python=platform.python_version(), torch=str(torch.__version__),
                  results=[trial(s, "fine", evaluator=evaluator) for s in seeds])
    print(json.dumps(report, indent=2, allow_nan=False))
