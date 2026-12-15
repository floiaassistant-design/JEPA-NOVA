"""E4k: infer blocked cells from action outcomes on an unseen map."""
import argparse
import json
import platform
import random
import time
from functools import partial
from itertools import permutations

import torch

from acoustic import N, evaluate, trial
from planning import predicted_graph, search


def layout(neighbors, reserved, rng, count=10):
    pool = sorted(set(range(len(neighbors))) - set(reserved))
    for _ in range(1000):
        walls = set(rng.sample(pool, count))
        seen = {reserved[0]}
        todo = list(seen)
        while todo:
            for nxt in neighbors[todo.pop()]:
                if nxt not in walls and nxt not in seen:
                    todo.append(nxt)
                    seen.add(nxt)
        if len(seen) + count == len(neighbors):
            return walls
    raise RuntimeError("No connected layout found")


def edge(a, b):
    return min(a, b), max(a, b)


def close_links(neighbors, links):
    return [[i if edge(i, j) in links else j for j in row]
            for i, row in enumerate(neighbors)]


def barriers(neighbors, rng, count=16):
    pool = sorted({edge(i, j) for i, row in enumerate(neighbors) for j in row if i != j})
    for _ in range(1000):
        links = set(rng.sample(pool, count))
        graph = close_links(neighbors, links)
        seen = {0}
        todo = [0]
        while todo:
            for nxt in graph[todo.pop()]:
                if nxt not in seen:
                    todo.append(nxt)
                    seen.add(nxt)
        if len(seen) == len(neighbors):
            return links
    raise RuntimeError("No connected barrier layout found")


def graph_for(neighbors, walls):
    graph = []
    for node, row in enumerate(neighbors):
        first = [node if x in walls else x for x in row]
        second = [neighbors[x][a] for a, x in enumerate(first)]
        graph.append(first + [x if y in walls else y for x, y in zip(first, second)])
    return graph


def infer_block(neighbors, node, action, reached):
    direction = action % 4
    first = neighbors[node][direction]
    if reached == node and first != node:
        return first
    if action >= 4 and reached == first:
        second = neighbors[first][direction]
        if second != first:
            return second
    return None


def navigate(predicted, initial, observe, start, goal, policy, limit=12):
    graph = [row.copy() for row in initial]
    node = start
    inferred = set()
    for used in range(limit):
        if node == goal:
            return True, used, inferred
        path = search(graph, node, goal)
        if not path:
            return False, used, inferred
        action = path[0]
        reached = observe(node, action)
        if reached != graph[node][action]:
            if policy == "local":
                graph[node][action] = reached
            if policy in ("infer", "link"):
                wall = infer_block(predicted, node, action, reached)
                if wall is not None:
                    if policy == "link":
                        inferred.add(edge(reached, wall))
                        graph = graph_for(close_links(predicted, inferred), set())
                    else:
                        inferred.add(wall)
                        graph = graph_for(predicted, inferred)
                else:
                    graph[node][action] = reached
        node = reached
    return node == goal, limit, inferred


def assess(predicted, real, free, walls, pairs, optimum, policy, links):
    begin = time.process_time()
    initial = graph_for(predicted, walls if policy == "known" else set())
    blocked = links | {edge(i, j) for i in walls for j in free[i][:4] if j != i}
    counts = dict(success=0, optimal=0, collisions=0, inferred=0, false=0, commands=0)

    def observe(node, action):
        counts["collisions"] += real[node][action] != free[node][action]
        return real[node][action]

    for (start, goal), shortest in zip(pairs, optimum):
        success, used, found = navigate(predicted, initial, observe, start, goal, policy)
        counts["success"] += success
        counts["optimal"] += success and used == shortest
        counts["commands"] += used
        counts["inferred"] += len(found)
        counts["false"] += len(found - (blocked if policy == "link" else walls))
    return dict(**counts, cpu=time.process_time() - begin)


@torch.no_grad()
def probe(model, held, targets, seed, mode, compare=False):
    begin = time.process_time()
    gallery = model.encode(torch.eye(N))
    control = evaluate(model, held, targets, seed, mode)
    predicted = predicted_graph(model, gallery, torch.tensor([0, 0, 1, 1]),
                                torch.tensor([1, -1, 1, -1]))
    neighbors = targets.tolist()
    free = graph_for(neighbors, set())
    pairs = list(permutations(held.tolist(), 2))
    rng = random.Random(seed + 43000)
    rows = []
    policies = ("local", "infer", "link") if compare else ("replan", "local", "infer", "known")
    for index in range(16 if compare else 8):
        walls = layout(neighbors, held.tolist(), rng) if index < 8 else set()
        links = barriers(neighbors, rng) if index >= 8 else set()
        real = graph_for(close_links(neighbors, links), walls)
        optimum = [len(search(real, a, b)) for a, b in pairs]
        row = dict(walls=sorted(walls), shortest=sum(optimum))
        if compare:
            row["links"] = sorted(links)
        for policy in policies:
            row[policy] = assess(predicted, real, free, walls, pairs, optimum, policy, links)
        rows.append(row)
    return dict(control=control, pairs=len(pairs), maps=rows, evaluation_cpu=time.process_time() - begin)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--compare", action="store_true")
    compare = parser.parse_args().compare
    seeds = range(400, 405) if compare else range(395, 400)
    evaluator = partial(probe, compare=compare)
    report = dict(python=platform.python_version(), torch=str(torch.__version__), limit=12,
                  results=[trial(s, "fine", evaluator=evaluator) for s in seeds])
    print(json.dumps(report, indent=2, allow_nan=False))
