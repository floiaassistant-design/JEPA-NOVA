"""E4h: charge movement and waiting to the same simulated clock."""
import argparse
import json
import platform
import random
import time
from functools import partial
from itertools import permutations

import torch

from acoustic import N, evaluate, trial
from observation import update
from planning import actual_graph, predicted_graph, search
from sequences import audio_batch, vote


class Clock:
    def __init__(self, real, adjacent, start, budget, drift, seed, motion=0.):
        self.real, self.adjacent = real, adjacent
        self.position, self.left, self.drift = start, budget, drift
        self.rng = random.Random(seed)
        self.motion = motion
        self.motion_rng = random.Random(seed + 50000000) if motion else None
        self.moves = self.wait = self.checks = self.shifts = 0

    def neighbor(self, side):
        row = self.adjacent[self.position]
        return row[int(side * len(row))]

    def step(self, button):
        if self.left < 1:
            raise ValueError("No movement budget")
        self.left -= 1
        self.moves += 1
        self.elapsed = 0
        self.position = self.real[self.position][button]
        if self.motion_rng is not None:
            move, dest = self.motion_rng.random(), self.motion_rng.random()
            if move < self.motion:
                self.position = self.neighbor(dest)
                self.shifts += 1
        # Draw a fixed block per command irrespective of policy and drift.
        self.draws = iter([self.rng.random() for _ in range(32)])
        error, side = next(self.draws), next(self.draws)
        self.report = self.neighbor(side) if error < 0.15 else self.position
        return self.report

    def check(self, delay):
        if delay < 1 or delay > self.left or self.elapsed + delay > 6:
            raise ValueError("Invalid waiting time")
        self.checks += 1
        self.elapsed += delay
        self.left -= delay
        self.wait += delay
        for _ in range(delay):
            move, dest, keep, error, side = (next(self.draws) for _ in range(5))
            if move < self.drift:
                self.position = self.neighbor(dest)
                self.shifts += 1
            if keep >= 0.65:
                self.report = self.neighbor(side) if error < 0.15 else self.position
        return self.report


def navigate(initial, candidates, start, goal, clock, policy):
    graph = [row.copy() for row in initial]
    options, memory = list(candidates), {}
    node = start
    while node != goal and clock.left:
        path = search(graph, node, goal)
        if not path:
            break
        button = path[0]
        reached = clock.step(button)
        surprise = reached != graph[node][button]
        if policy in ("fresh", "late", "once"):
            delay = 3 if policy == "late" else 1
            if reached == goal and (surprise or policy == "once") and clock.left >= delay:
                latest = clock.check(delay)
                if latest != reached:
                    node = latest
                    continue
        verify = reached == goal or (policy == "surprise" and surprise)
        if policy in ("arrival", "surprise") and verify and clock.left >= 6:
            second = clock.check(3)
            if second != reached and clock.check(3) == second:
                reached = second
        update(graph, options, memory, node, button, reached, False)
        node = reached
    return node


def assess(initial, candidates, real, adjacent, pairs, policy, budget, drift, seed, motion=0.):
    begin = time.process_time()
    counts = dict(success=0, false_stop=0, exhausted_fail=0, moves=0, wait=0, checks=0, shifts=0)
    for i, (start, goal) in enumerate(pairs):
        clock = Clock(real, adjacent, start, budget, drift, seed * 100 + i, motion)
        node = navigate(initial, candidates, start, goal, clock, policy)
        counts["success"] += clock.position == goal
        counts["false_stop"] += node == goal and clock.position != goal
        counts["exhausted_fail"] += clock.left == 0 and clock.position != goal
        for key in ("moves", "wait", "checks", "shifts"):
            counts[key] += getattr(clock, key)
    return dict(**counts, cpu=time.process_time() - begin)


@torch.no_grad()
def probe(model, held, targets, seed, mode, compare=False, moving=False):
    begin = time.process_time()
    gallery = model.encode(torch.eye(N))
    control = evaluate(model, held, targets, seed, mode)
    pairs = list(permutations(held.tolist(), 2))
    adjacent = [[x for x in row if x != i] for i, row in enumerate(targets.tolist())]
    rng = torch.Generator().manual_seed(seed + 42000)
    moves = torch.tensor([-2, -1, 1, 2])
    library = predicted_graph(model, gallery, torch.arange(8) // 4, moves.repeat(2))
    columns = list(zip(*library))
    groups = {}
    policies = ("immediate", "arrival", "fresh", "late") if compare else ("immediate", "arrival", "surprise")
    regimes = ((0., 0.), (0.1, 0.))
    if moving:
        policies = ("immediate", "once", "fresh")
        regimes = ((0.1, 0.), (0.1, 0.1))
    for deck in range(8):
        order = torch.randperm(8, generator=rng)
        axes, steps = order // 4, moves[order % 4]
        candidates = [columns[4 * ax:4 * ax + 4] for ax in axes.tolist()]
        real = actual_graph(targets, axes, steps)
        raw = audio_batch(7000 + seed * 8 + deck, steps, False, True, 0.4)
        initial = predicted_graph(model, gallery, axes, vote(raw, True))
        for budget in (12, 24):
            for drift, motion in regimes:
                for policy in policies:
                    result = assess(initial, candidates, real, adjacent, pairs, policy,
                                    budget, drift, seed * 8 + deck, motion)
                    row = groups.setdefault((budget, drift, motion, policy),
                                            dict(budget=budget, drift=drift, policy=policy))
                    if moving:
                        row["motion"] = motion
                    for key, value in result.items():
                        row[key] = row.get(key, 0) + value
    return dict(control=control, trials_per_condition=len(pairs) * 8,
                conditions=list(groups.values()), evaluation_cpu=time.process_time() - begin)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--compare", action="store_true")
    group.add_argument("--moving", action="store_true")
    args = parser.parse_args()
    compare = args.compare
    seeds = range(385, 390) if compare else range(380, 385)
    if args.moving:
        seeds = range(390, 395)
    evaluator = partial(probe, compare=compare, moving=args.moving)
    report = dict(python=platform.python_version(), torch=str(torch.__version__),
                  results=[trial(s, "fine", evaluator=evaluator) for s in seeds])
    print(json.dumps(report, indent=2, allow_nan=False))
