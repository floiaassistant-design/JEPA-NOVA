"""E1b: exact collisions of spatial summaries before latent projection."""
import json
import time
from collections import Counter
from itertools import combinations

from experiment import N, SIDE


def signature(pair, diagonal):
    x, y = zip(*[(p % SIDE, p // SIDE) for p in pair])
    axes = [x, y]
    if diagonal:
        axes.append([(i + j) % SIDE for i, j in zip(x, y)])
    return tuple(tuple(sorted(axis)) for axis in axes)


def audit(diagonal):
    start = time.process_time()
    counts = Counter(signature(pair, diagonal) for pair in combinations(range(N), 2))
    total = sum(counts.values())
    return dict(scenes=total, signatures=len(counts), max_group=max(counts.values()),
                ceiling=len(counts) / total, cpu_seconds=time.process_time() - start)


if __name__ == "__main__":
    print(json.dumps({"axes": audit(False), "plus_diagonal": audit(True)}, indent=2))
