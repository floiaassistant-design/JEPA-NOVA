"""E10c: accelerated crossings with a single initial marker."""
import json
import platform
import time

import torch
from torch import nn

from acceleration_crossing import design, fit, predict, quantize, scenes
from pixel_memory import bound


def train(seed):
    xy = quantize(scenes(4096, seed, False)[0])[0]
    return fit_motion(xy, seed)


class VelocityResidual(nn.Module):
    def __init__(self, correction):
        super().__init__()
        self.correction = correction

    def forward(self, x):
        return 2*x[..., -2:]+self.correction(x)


def fit_motion(xy, seed, residual=False):
    x = design(xy[:, 0, :3])
    y = xy[:, 0, 3]-xy[:, 0, 2]
    torch.manual_seed(seed)
    net = nn.Sequential(nn.Linear(4, 16), nn.Tanh(), nn.Linear(16, 2))
    if residual:
        net = VelocityResidual(net)
    opt = torch.optim.Adam(net.parameters(), lr=.003)
    g = torch.Generator().manual_seed(seed+50000)
    for _ in range(350):
        idx = torch.randint(len(x), (128,), generator=g)
        loss = (net(x[idx])-y[idx]).square().mean()
        opt.zero_grad()
        loss.backward()
        opt.step()
    return net.eval(), {'linear': fit(xy)['three']}


def render(n, seed, shock, mode):
    xy = scenes(n, seed, shock=float(shock))[0]
    pixels = (2*quantize(xy)[0]+23.5).long()
    idx = (48*pixels[..., 0]+pixels[..., 1]).transpose(1, 2)
    g = torch.Generator().manual_seed(seed+50000)
    frames = .05*torch.rand(n, 4, 2304, generator=g)
    levels = torch.full((n, 4, 2), .7)
    levels[:, 0, 0] = 1.
    frames.scatter_add_(2, idx, levels)
    colors = torch.rand(n, 1, 2, 3, generator=g).repeat(1, 4, 1, 1)
    if mode == 'same':
        colors[:, :, 1] = colors[:, :, 0]
    elif mode == 'swap':
        colors[:, -1] = colors[:, -1].flip(1)
    elif mode != 'stable':
        raise ValueError(mode)
    colors += .1*torch.randn(colors.shape, generator=g)
    rgb = torch.zeros(n, 4, 2304, 3)
    rgb.scatter_add_(2, idx[..., None].expand_as(colors), colors)
    return frames.view(n, 4, 48, 48), rgb, idx


def paths(items):
    return torch.stack([torch.stack([items[:, 0]]+[
        items[:, t].roll((i >> (3-t)) & 1, 1) for t in (1, 2, 3)], 2)
        for i in range(8)], 1)


def path_inputs(frames, rgb):
    values, idx = frames.flatten(2).topk(2)
    visible = (values[:, :, 1] > .5).all(1)
    side = frames.shape[-1]
    points = paths(torch.stack((idx//side, idx % side), -1).float()/(side/24))
    colors = paths(rgb.gather(2, idx[..., None].expand(-1, -1, -1, 3)))
    cue = 30*(colors-colors.mean(3, keepdim=True)).square().sum((2, 3, 4))
    return idx, visible, points, cue


def infer(models, frames, rgb):
    net, linear = models
    idx, visible, points, cue = path_inputs(frames, rgb)
    h = points[..., :3, :]
    pred = predict(h, linear)
    del pred['still']
    pred['net'] = h[..., -1, :]+net(design(h))
    penalty = h.diff(n=2, dim=-2).square().sum((2, 3, 4))
    motion = {k: penalty+(v-points[..., 3, :]).square().sum((2, 3))
              for k, v in pred.items()}
    return idx, visible, motion, cue


def credits(cost, truth, valid):
    best = (cost-cost.amin(1, keepdim=True) <= 1e-5).float()
    weights = best/best.sum(1, keepdim=True)
    ids = torch.arange(8)
    identity = (weights*(ids % 2 == truth[:, None] % 2)).sum(1)*valid
    path = (weights*(ids == truth[:, None])).sum(1)*valid
    return identity, path


@torch.no_grad()
def evaluate(models, frames, rgb, index):
    idx, visible, motion, cue = infer(models, frames, rgb)
    fused = (index[:, :, 0] == index[:, :, 1]).any(1)
    match = (idx.sort(2).values == index.sort(2).values).all(2).all(1)
    valid = ~fused & visible & match & (idx[:, 0, 0] == index[:, 0, 0])
    truth = (idx[:, 1:, 1] == index[:, 1:, 0]).long() @ torch.tensor([4, 2, 1])
    rows = {}
    for key, extra in [('none', 0), ('raw', cue), ('bound', bound(cue))]:
        scores = {k: credits(v+extra, truth, valid) for k, v in motion.items()}
        rows[key] = {k: [x.mean().item(), y.mean().item()] for k, (x, y) in scores.items()}
        if key == 'bound':
            se = {k: (x-scores['net'][0]).std().item()/len(idx)**.5
                  for k, (x, _) in scores.items() if k != 'net'}
    return dict(fused=int(fused.sum()), errors=int((~fused & ~valid).sum()), scores=rows, se=se)


def trial(seed):
    start = time.process_time()
    models = train(seed)
    trained = time.process_time()
    rows = {name: {mode: evaluate(models, *render(1024, seed+10000, shock, mode))
                   for mode in ('stable', 'same', 'swap')}
            for name, shock in [('normal', False), ('shock', True)]}
    s = rows['normal']['stable']['scores']['bound']
    swap = rows['normal']['swap']['scores']
    gain = s['net'][0]-max(v[0] for k, v in s.items() if k != 'net')
    recovery = swap['bound']['net'][0]-swap['raw']['net'][0]
    return dict(rows=rows, gain=gain, recovery=recovery, gate=gain >= .01,
                train_cpu=trained-start, cpu=time.process_time()-start)


def run():
    torch.set_num_threads(1)
    return dict(experiment='E10c', python=platform.python_version(), torch=str(torch.__version__),
                net_parameters=114, linear_parameters=8,
                seeds={s: trial(s) for s in range(12101, 12104)})


if __name__ == '__main__':
    print(json.dumps(run(), indent=2, allow_nan=False))
