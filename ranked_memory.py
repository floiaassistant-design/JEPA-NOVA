"""E10d: path supervision versus displacement regression on matched crossings."""
import json
import platform
import time

import torch
from torch import nn

from acceleration_crossing import design, quantize, scenes
from curved_memory import evaluate, paths, render


def train_paths(seed):
    xy, visible = quantize(scenes(4096, seed)[0])
    options = paths(xy[visible].transpose(1, 2))
    h = options[..., :3, :]
    features = design(h)
    targets = options[..., 3, :]-h[..., -1, :]
    penalty = h.diff(n=2, dim=-2).square().sum((2, 3, 4))
    models = {}
    for key in ('regression', 'ranking'):
        torch.manual_seed(seed)
        model = nn.Sequential(nn.Linear(4, 16), nn.Tanh(), nn.Linear(16, 2))
        opt = torch.optim.Adam(model.parameters(), lr=.003)
        g = torch.Generator().manual_seed(seed+50000)
        for _ in range(350):
            idx = torch.randint(len(options), (128,), generator=g)
            if key == 'ranking':
                error = model(features[idx])-targets[idx]
                logits = -penalty[idx]-error.square().sum((2, 3))
                loss = nn.functional.cross_entropy(logits, torch.zeros(len(idx), dtype=torch.long))
            else:
                loss = (model(features[idx, 0, 0])-targets[idx, 0, 0]).square().mean()
            opt.zero_grad()
            loss.backward()
            opt.step()
        models[key] = model.eval()
    return models, len(options)


def trial(seed):
    start = time.process_time()
    models, count = train_paths(seed)
    train_cpu = time.process_time()-start
    rows = {}
    for shock in (False, True):
        for mode in ('stable', 'same', 'swap'):
            batch = render(1024, seed+20000, shock, mode)
            measures = {key: evaluate((m, {}), *batch) for key, m in models.items()}
            ref = measures['regression']
            scores = {cost: dict(velocity=values['velocity'],
                                 **{k: v['scores'][cost]['net'] for k, v in measures.items()})
                      for cost, values in ref['scores'].items()}
            rows[('shock_' if shock else '')+mode] = dict(
                fused=ref['fused'], errors=ref['errors'], scores=scores,
                se_velocity=measures['ranking']['se']['velocity'])
            del batch
    s = rows['stable']['scores']['bound']
    gain = s['ranking'][0]-s['regression'][0]
    return dict(rows=rows, train_n=count, gain=gain, gate=gain >= .01 and
                s['ranking'][0] >= s['velocity'][0], train_cpu=train_cpu,
                cpu=time.process_time()-start)


def run():
    torch.set_num_threads(1)
    return dict(experiment='E10d', python=platform.python_version(), torch=str(torch.__version__),
                parameters_per_net=114, seeds={s: trial(s) for s in range(12201, 12204)})


if __name__ == '__main__':
    print(json.dumps(run(), indent=2, allow_nan=False))
