"""E4m: stale edge memory in mixed layouts with temporary closures."""
import argparse
import json
import platform
import random
import time
from functools import partial
from itertools import permutations

import torch

from acoustic import N, evaluate, trial
from obstacles import close_links, edge, graph_for, infer_block, layout
from planning import predicted_graph, search

LIMIT = 12


def mixed(neighbors, reserved, rng):
    walls = layout(neighbors, reserved, rng, 5)
    pool = sorted({edge(i, j) for i, row in enumerate(neighbors) for j in row
                   if i != j and i not in walls and j not in walls})
    for _ in range(1000):
        chosen = rng.sample(pool, 18)
        graph = graph_for(close_links(neighbors, set(chosen)), walls)
        seen = {reserved[0]}
        todo = list(seen)
        while todo:
            for nxt in graph[todo.pop()][:4]:
                if nxt not in seen:
                    todo.append(nxt)
                    seen.add(nxt)
        if len(seen) == len(graph) - len(walls):
            return walls, set(chosen[:6]), set(chosen[6:])
    raise RuntimeError("No connected layout")


def refresh(memory, node, t, policy, is_open):
    checks = 0
    for link, when in list(memory.items()):
        if policy == "expire" and t - when > 2:
            del memory[link]
        elif policy in ("local", "double", "repeat") and node in link:
            checks += 1
            opened = is_open(link)
            if opened and policy in ("double", "repeat"):
                checks += 1
                opened = is_open(link)
            if opened:
                del memory[link]
    return checks


def navigate(predicted, initial, start, goal, policy, step, sense):
    node, graph, memory = start, initial, {}
    checks = rebuilds = 0
    dirty = False
    for t in range(LIMIT):
        if node == goal:
            break
        size = len(memory)
        checks += refresh(memory, node, t, policy, lambda link: sense(t, link))
        if dirty or len(memory) != size:
            graph = graph_for(close_links(predicted, memory), set()) if memory else initial
            rebuilds += 1
            dirty = False
        path = search(graph, node, goal)
        if not path:
            break
        action = path[0]
        reached = step(t, node, action, memory)
        if reached != graph[node][action]:
            blocked = infer_block(predicted, node, action, reached)
            if blocked is not None:
                memory[edge(reached, blocked)] = t
                dirty = True
        node = reached
    return node == goal, checks, rebuilds


def traversable(graph, link):
    a, b = link
    return b in graph[a][:4] and a in graph[b][:4]


def assess(predicted, initial, free, pairs, before, after, opened, distances, policy, noise_seed=None):
    counts = dict(success=0, checks=0, rebuilds=0, commands=0, collisions=0,
                  later=0, detours=0, stale_detours=0)
    if noise_seed is not None:
        counts.update(false_open=0, true_open=0)
    begin = time.process_time()

    def sense(t, link):
        graph = before if t < 2 else after
        opened = traversable(graph, link)
        if noise_seed is None:
            return opened
        key = (t, link)
        second = key in queried
        queried.add(key)
        attempt = int(second and policy != "repeat")
        index = (((noise_seed * 100 + pair_id) * LIMIT + t) * N + link[0]) * N + link[1]
        answer = opened != (random.Random(index * 2 + attempt).random() < 0.1)
        if answer and (policy == "local" or second):
            counts["true_open" if opened else "false_open"] += 1
        return answer

    def step(t, node, action, memory):
        reached = (before if t < 2 else after)[node][action]
        counts["commands"] += 1
        counts["collisions"] += reached != free[node][action]
        if t >= 2:
            counts["later"] += 1
            if distances[goal][reached] >= distances[goal][node]:
                counts["detours"] += 1
                counts["stale_detours"] += not opened.isdisjoint(memory)
        return reached

    for pair_id, (start, goal) in enumerate(pairs):
        queried = set()
        success, checks, rebuilds = navigate(predicted, initial, start, goal, policy, step, sense)
        counts["success"] += success
        counts["checks"] += checks
        counts["rebuilds"] += rebuilds
    return dict(**counts, cpu=time.process_time() - begin)


@torch.no_grad()
def probe(model, held, targets, seed, mode, noisy=False):
    begin = time.process_time()
    control = evaluate(model, held, targets, seed, mode)
    gallery = model.encode(torch.eye(N))
    predicted = predicted_graph(model, gallery, torch.tensor([0, 0, 1, 1]),
                                torch.tensor([1, -1, 1, -1]))
    neighbors = targets.tolist()
    initial, free = graph_for(predicted, set()), graph_for(neighbors, set())
    pairs = list(permutations(held.tolist(), 2))
    rng = random.Random(seed + 44000)
    rows = []
    policies = ("permanent", "local", "double", "repeat") if noisy else ("permanent", "expire", "local")
    for number in range(8):
        walls, fixed, temporary = mixed(neighbors, held.tolist(), rng)
        before = graph_for(close_links(neighbors, fixed | temporary), walls)
        row = dict(walls=sorted(walls), fixed=sorted(fixed), temporary=sorted(temporary))
        for dynamic in (False, True):
            opened = temporary if dynamic else set()
            after = graph_for(close_links(neighbors, fixed | (temporary - opened)), walls)
            distances = {g: {i: len(search(after, i, g)) for i in range(N) if i not in walls}
                         for g in held.tolist()}
            row["dynamic" if dynamic else "static"] = {
                policy: assess(predicted, initial, free, pairs, before, after, opened, distances, policy,
                               seed * 8 + number if noisy else None)
                for policy in policies}
        rows.append(row)
    return dict(control=control, maps=rows, evaluation_cpu=time.process_time() - begin)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--noisy", action="store_true")
    noisy = parser.parse_args().noisy
    seeds = range(410, 415) if noisy else range(405, 410)
    evaluator = partial(probe, noisy=noisy)
    report = dict(python=platform.python_version(), torch=str(torch.__version__), limit=LIMIT,
                  results=[trial(s, "fine", evaluator=evaluator) for s in seeds])
    print(json.dumps(report, indent=2, allow_nan=False))
