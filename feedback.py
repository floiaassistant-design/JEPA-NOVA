"""E4c: online correction from observed endpoints, reset for every goal."""
import argparse
import json
import random
import platform
import time
from functools import partial
from itertools import permutations

import torch

from acoustic import N, evaluate, trial
from planning import actual_graph, predicted_graph, search
from sequences import audio_batch, vote

LIMIT = 12


def exploratory_button(graph, options, memory, node, goal):
    # Every virtual edge keeps the identity of its physical button.
    buttons = [b for b, group in enumerate(options) for _ in range(max(1, len(group)))]
    expanded = [[memory.get((i, b), column[i] if column else row[b])
                 for b, group in enumerate(options) for column in (group or [None])]
                for i, row in enumerate(graph)]
    path = search(expanded, node, goal)
    return buttons[path[0]] if path else None


def navigate(initial, candidates, observe, start, goal, policy, limit=LIMIT, rng=None):
    graph = [row.copy() for row in initial]
    options = [list(group) for group in candidates]
    memory = {}
    node = start
    used = errors = transfers = probes = 0
    while node != goal and used < limit:
        path = search(graph, node, goal)
        button = path[0] if path else None
        if button is None:
            if policy == "explore":
                button = exploratory_button(graph, options, memory, node, goal)
            elif policy == "random":
                unseen = [b for b in range(len(options)) if (node, b) not in memory]
                button = rng.choice(unseen) if unseen else None
            if button is None:
                return "absent", used, errors, transfers, probes
            probes += 1
        reached = observe(node, button)
        used += 1
        mismatch = reached != graph[node][button]
        errors += mismatch
        if policy in ("transfer", "explore", "random"):
            remaining = [column for column in options[button] if column[node] == reached]
            newly_unique = len(options[button]) > 1 and len(remaining) == 1
            options[button] = remaining
            if newly_unique and any(graph[i][button] != v for i, v in enumerate(remaining[0])):
                transfers += 1
                for state, value in enumerate(remaining[0]):
                    graph[state][button] = memory.get((state, button), value)
        if policy != "replan":
            memory[node, button] = reached
            graph[node][button] = reached
        node = reached
    return ("success" if node == goal else "limit"), used, errors, transfers, probes


def assess(initial, candidates, real, pairs, optimum, policy, seed):
    start_time = time.process_time()
    rng = random.Random(seed)
    counts = dict(probes=0, success=0, limit=0, absent=0, optimal=0, commands=0, errors=0, transfers=0)
    extra = 0
    for (start, goal), shortest in zip(pairs, optimum):
        status, used, errors, transfers, probes = navigate(
            initial, candidates, lambda node, key: real[node][key], start, goal, policy, rng=rng)
        counts["probes"] += probes
        counts[status] += 1
        counts["commands"] += used
        counts["errors"] += errors
        counts["transfers"] += transfers
        if status == "success":
            counts["optimal"] += used == shortest
            extra += used - shortest
    return dict(**counts, extra=extra, cpu=time.process_time() - start_time)


@torch.no_grad()
def probe(model, held, targets, seed, mode, explore=False):
    start = time.process_time()
    gallery = model.encode(torch.eye(N))
    control = evaluate(model, held, targets, seed, mode)
    pairs = list(permutations(held.tolist(), 2))
    rng = torch.Generator().manual_seed(seed + 40000)
    moves = torch.tensor([-2, -1, 1, 2])
    library = predicted_graph(model, gallery, torch.arange(8) // 4, moves.repeat(2))
    columns = list(zip(*library))
    groups = {}
    policies = ("transfer", "random", "explore") if explore else ("replan", "local", "transfer")
    for deck in range(8):
        order = torch.randperm(8, generator=rng)
        axes = order // 4
        candidates = [columns[4 * ax:4 * ax + 4] for ax in axes.tolist()]
        for duplicate in (False, True):
            steps = moves[order % 4]
            if duplicate:
                for ax in (0, 1):
                    sign = 1 if (ax + deck) % 2 else -1
                    steps[(axes == ax) & (steps == 2 * sign)] = sign
            real = actual_graph(targets, axes, steps)
            optimum = [len(search(real, s, g)) for s, g in pairs]
            for missing, sigma in ((False, 0.1), (True, 0.4)):
                raw = audio_batch(5000 + seed * 8 + deck, steps, False, missing, sigma)
                decoded = vote(raw, True)
                initial = predicted_graph(model, gallery, axes, decoded)
                for policy in policies:
                    result = assess(initial, candidates, real, pairs, optimum, policy, seed * 8 + deck)
                    row = groups.setdefault((duplicate, missing, policy),
                                            dict(duplicate=duplicate, missing=missing,
                                                 sigma=sigma, policy=policy))
                    for key, value in result.items():
                        row[key] = row.get(key, 0) + value
    return dict(control=control, trials_per_condition=len(pairs) * 8,
                conditions=list(groups.values()), evaluation_cpu=time.process_time() - start)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--explore", action="store_true")
    explore = parser.parse_args().explore
    seeds = range(360, 365) if explore else range(355, 360)
    evaluator = partial(probe, explore=explore)
    report = dict(python=platform.python_version(), torch=str(torch.__version__), limit=LIMIT,
                  results=[trial(s, "fine", evaluator=evaluator) for s in seeds])
    print(json.dumps(report, indent=2, allow_nan=False))
