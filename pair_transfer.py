"""E8z: stress the shared-center assumption, without refitting."""
import json
import math
import platform
import statistics
import time
from pathlib import Path

from pair_rank import scenes, evaluate, credit, contrast, dot


def stress(seed, models):
    start = time.process_time()
    models = dict(models, triple=[-1, 0, 6])
    rows = {}
    for offset in (0, 1, 3):
        batch = list(scenes(4096, seed+20000, offset=offset))
        row = evaluate(batch, models)
        differences = []
        for scene in batch:
            if scene is None:
                differences.append(0.)
                continue
            histories, options, label = scene
            x = contrast(histories[0], options)
            a, b = [credit((1-2*label)*dot(x, models[k]))
                    for k in ('rank', 'velocity')]
            differences.append(a-b)
        row.update(delta=statistics.mean(differences),
                   se=statistics.stdev(differences)/math.sqrt(len(batch)))
        rows[offset] = row
    return dict(offsets=rows, gate=all(rows[d]['delta'] >= .02 for d in (1, 3)),
                cpu=time.process_time()-start)


if __name__ == '__main__':
    source = json.loads(Path('reports/e8y.json').read_text())
    print(json.dumps(dict(experiment='E8z', python=platform.python_version(),
                          seeds={s: stress(int(s), r['models'])
                                 for s, r in source['seeds'].items()}),
                     indent=2, allow_nan=False))
