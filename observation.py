"""E4e–g: noisy position reports, with simulator state isolated from navigation."""
import argparse
import json
import platform
import random
import time
from functools import partial
from itertools import permutations

import torch

from acoustic import N, evaluate, trial
from feedback import LIMIT
from planning import actual_graph, predicted_graph, search
from sequences import audio_batch, vote


class World:
    def __init__(self, real, neighbors, start, faults, seed):
        self.real = real
        self.neighbors = neighbors
        self.position = start
        self.faults = faults
        self.rng = random.Random(seed)
        self.used = 0
        self.checks = 0
        self.wait = 0

    def reread(self, delay=1):
        self.checks += 1
        self.wait += delay
        for _ in range(delay - 1):
            next(self.reports)
        return next(self.reports)

    def step(self, button):
        self.position = self.real[self.position][button]
        self.used += 1
        if isinstance(self.faults, float):
            choices = [x for x in self.neighbors[self.position] if x != self.position]
            reports = []
            for t in range(7):
                keep, error, side = (self.rng.random() for _ in range(3))
                fresh = choices[int(side * len(choices))] if error < 0.15 else self.position
                reports.append(reports[-1] if t and keep < self.faults else fresh)
            self.reports = iter(reports[1:])
            return reports[0]
        if isinstance(self.faults, str):
            # Draw all three reports even if the policy requests only one.
            choices = [x for x in self.neighbors[self.position] if x != self.position]
            reports = [self.rng.choice(choices) if self.rng.random() < 0.15 else self.position
                       for _ in range(3)]
            if self.faults == "repeated":
                reports[1] = reports[0]
            self.reports = iter(reports[1:])
            return reports[0]
        if self.used in self.faults:
            choices = [x for x in self.neighbors[self.position] if x != self.position]
            return self.rng.choice(choices)
        return self.position


def update(graph, options, memory, node, button, reached, confirm):
    remaining = [col for col in options[button] if col[node] == reached]
    options[button] = remaining
    if len(remaining) == 1 and (not confirm or any(b == button for _, b in memory)):
        for i, value in enumerate(remaining[0]):
            graph[i][button] = memory.get((i, button), value)
    memory[node, button] = reached
    graph[node][button] = reached


def navigate(initial, candidates, step, start, goal, policy, reread=None):
    graph = [row.copy() for row in initial]
    options = list(candidates)
    memory = {}
    node = start
    undo = None
    revoked = 0
    for _ in range(LIMIT):
        if node == goal:
            break
        path = search(graph, node, goal)
        if not path:
            break
        button = path[0]
        reached = step(button)
        surprise = reached != graph[node][button] or reached == goal
        if policy == "always" or (surprise and policy in ("select", "spaced", "early")):
            delayed = policy in ("spaced", "early")
            second = reread(3) if delayed else reread()
            if policy != "early" or reached != second:
                third = reread(3) if delayed else reread()
                if second == third:
                    reached = second
        if policy == "rollback":
            if not any(col[node] == reached for col in candidates[button]):
                if undo is not None:
                    graph, options, memory = undo
                    revoked += 1
                undo = None
                node = reached
                continue
            undo = [row.copy() for row in graph], options.copy(), memory.copy()
        update(graph, options, memory, node, button, reached, policy == "confirm")
        node = reached
    return node, graph, revoked


def assess(initial, candidates, real, neighbors, pairs, optimum, policy, faults, seed):
    begin = time.process_time()
    counts = dict(wait=0, checks=0, success=0, optimal=0, false_stop=0, damaged=0, revoked=0,
                  commands=0, failed_commands=0, extra=0)
    for i, ((start, goal), shortest) in enumerate(zip(pairs, optimum)):
        world = World(real, neighbors, start, faults, seed * 100 + i)
        node, graph, revoked = navigate(initial, candidates, world.step, start, goal, policy, world.reread)
        counts["wait"] += world.wait
        counts["checks"] += world.checks
        counts["commands"] += world.used
        counts["revoked"] += revoked
        counts["false_stop"] += node == goal and world.position != goal
        counts["damaged"] += any(old == truth and new != truth
                                 for a, b, c in zip(initial, graph, real) if a != b
                                 for old, new, truth in zip(a, b, c))
        if world.position == goal:
            counts["success"] += 1
            counts["optimal"] += world.used == shortest
            counts["extra"] += world.used - shortest
        else:
            counts["failed_commands"] += world.used
    return dict(**counts, cpu=time.process_time() - begin)


@torch.no_grad()
def probe(model, held, targets, seed, mode, check=False, spaced=False):
    begin = time.process_time()
    gallery = model.encode(torch.eye(N))
    control = evaluate(model, held, targets, seed, mode)
    pairs = list(permutations(held.tolist(), 2))
    rng = torch.Generator().manual_seed(seed + 41000)
    moves = torch.tensor([-2, -1, 1, 2])
    library = predicted_graph(model, gallery, torch.arange(8) // 4, moves.repeat(2))
    columns = list(zip(*library))
    groups = {}
    regimes = ("independent", "repeated") if check else ((), (1,))
    policies = ("immediate", "rollback", "always", "select") if check else ("immediate", "confirm", "rollback")
    if spaced:
        regimes = (0.65, 0.9)
        policies = ("immediate", "select", "spaced", "early")
    for deck in range(8):
        order = torch.randperm(8, generator=rng)
        axes = order // 4
        steps = moves[order % 4]
        candidates = [columns[4 * ax:4 * ax + 4] for ax in axes.tolist()]
        real = actual_graph(targets, axes, steps)
        optimum = [len(search(real, s, g)) for s, g in pairs]
        for missing, sigma in ((False, 0.1), (True, 0.4)):
            raw = audio_batch(6000 + seed * 8 + deck, steps, False, missing, sigma)
            initial = predicted_graph(model, gallery, axes, vote(raw, True))
            for faults in regimes:
                for policy in policies:
                    result = assess(initial, candidates, real, targets.tolist(), pairs,
                                    optimum, policy, faults, seed * 8 + deck)
                    row = groups.setdefault((missing, faults, policy),
                                            dict(missing=missing, sigma=sigma, faults=faults, policy=policy))
                    for key, value in result.items():
                        row[key] = row.get(key, 0) + value
    return dict(control=control, trials_per_condition=len(pairs) * 8,
                conditions=list(groups.values()), evaluation_cpu=time.process_time() - begin)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--check", action="store_true")
    group.add_argument("--spaced", action="store_true")
    args = parser.parse_args()
    check = args.check
    seeds = range(370, 375) if check else range(365, 370)
    if args.spaced:
        seeds = range(375, 380)
    evaluator = partial(probe, check=check, spaced=args.spaced)
    report = dict(python=platform.python_version(), torch=str(torch.__version__), limit=LIMIT,
                  results=[trial(s, "fine", evaluator=evaluator) for s in seeds])
    print(json.dumps(report, indent=2, allow_nan=False))
