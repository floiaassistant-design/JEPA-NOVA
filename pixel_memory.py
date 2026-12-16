"""E10a: joint path assignment using noisy raster appearance and E8s motion."""
import json
import platform
import time

import torch

from identity_crossing import learn, scenes
from pixel_association import assignments, detect


def render(n, seed, near, mode='stable'):
    data = scenes(n, seed, True)
    g = torch.Generator().manual_seed(seed+50000)
    xy = torch.cat((data['history'], data['future'][:, :, None]), 2)
    if near:
        xy[:, 1] += 2*torch.rand(n, 1, 2, generator=g)-1
    pixels = (15.5+1.5*xy).round().long()
    if pixels.min() < 0 or pixels.max() >= 32:
        raise ValueError('outside raster')
    index = (32*pixels[..., 0]+pixels[..., 1]).transpose(1, 2)
    frames = .05*torch.rand(n, 3, 1024, generator=g)
    levels = torch.full((n, 3, 2), .7)
    levels[:, 0, 0] = 1.
    frames.scatter_add_(2, index, levels)
    colors = torch.rand(n, 1, 2, 3, generator=g).repeat(1, 3, 1, 1)
    if mode == 'same':
        colors[:, :, 1] = colors[:, :, 0]
    elif mode == 'swap':
        colors[:, 2] = colors[:, 2].flip(1)
    elif mode != 'stable':
        raise ValueError(mode)
    colors += .1*torch.randn(colors.shape, generator=g)
    rgb = torch.zeros(n, 3, 1024, 3)
    rgb.scatter_add_(2, index[..., None].expand_as(colors), colors)
    return frames.view(n, 3, 32, 32), rgb.view(n, 3, 32, 32, 3), index


def appearance(colors):
    first, middle, last = colors.unbind(1)
    terms = []
    for i in range(2):
        for j in range(2):
            path = torch.stack((first, middle.roll(i, 1), last.roll(j, 1)), 1)
            terms.append((path-path.mean(1, keepdim=True)).square().sum((1, 2, 3)))
    return torch.stack(terms, 1)*30


def bound(cue):
    shifted = cue-cue.amin(1, keepdim=True)
    return shifted/shifted.amax(1, keepdim=True).clamp_min(1)


def infer(model, frames, rgb, bounded=False):
    points, idx, visible = detect(frames)
    colors = rgb.flatten(2, 3).gather(2, idx[..., None].expand(-1, -1, -1, 3))
    motion = assignments(points, model)
    cue = appearance(colors)
    if bounded:
        cue = bound(cue)
    return idx, visible, dict(net=motion['joint'], velocity=motion['geometry'],
                              cue=cue, fused=motion['joint']+cue,
                              velocity_cue=motion['geometry']+cue)


@torch.no_grad()
def evaluate(model, frames, rgb, index, bounded=False):
    idx, visible, costs = infer(model, frames, rgb, bounded)
    fused = (index[:, :, 0] == index[:, :, 1]).any(1)
    match = (idx.sort(2).values == index.sort(2).values).all(2).all(1)
    valid = ~fused & visible & match & (idx[:, 0, 0] == index[:, 0, 0])
    truth = (idx[:, 1:, 1] == index[:, 1:, 0]).long()
    ids = torch.arange(4)
    final = ids % 2 == truth[:, 1:]
    path = final & (ids // 2 == truth[:, :1])
    totals, metrics = {}, {}
    for key, cost in costs.items():
        best = (cost-cost.amin(1, keepdim=True) <= 1e-5).float()
        weights = best/best.sum(1, keepdim=True)
        totals[key] = (weights*final).sum(1)*valid
        metrics[key] = dict(total=totals[key].mean().item(),
                            path=((weights*path).sum(1)*valid).mean().item())
    delta = totals['fused']-totals['net']
    return dict(n=len(idx), fused_pixels=int(fused.sum()),
                detection_errors=int((~fused & ~valid).sum()), scores=metrics,
                paired_se=delta.std().item()/len(idx)**.5)


def trial(seed, bounded=False):
    start = time.process_time()
    model = learn(scenes(4096, seed, False), seed)
    train_cpu = time.process_time()-start
    rows = {}
    offset_base = 20000 if bounded else 0
    for mode in ('stable', 'same', 'swap'):
        rows[mode] = [evaluate(model, *render(1024, seed+offset_base+offset, near, mode), bounded=bounded)
                      for offset, near in ((10000, False), (20000, True))]
    def average(key, metric='total', mode='stable'):
        return sum(row['scores'][key][metric] for row in rows[mode])/2
    gate = (average('fused') >= max(average('net'), average('velocity'))+.02 and
            average('fused', 'path') >= average('net', 'path'))
    if bounded:
        gate = all(average('fused', mode=k)-average('net', mode=k) >= threshold
                   for k, threshold in [('stable', .02), ('same', -.01), ('swap', -.05)])
    return dict(rows=rows, gate=gate, train_cpu=train_cpu, cpu=time.process_time()-start)


def run(bounded=False):
    torch.set_num_threads(1)
    return dict(experiment='E10b' if bounded else 'E10a', python=platform.python_version(), torch=str(torch.__version__),
                parameters=82, seeds={s: trial(s, bounded) for s in range(12001, 12004)})


if __name__ == '__main__':
    print(json.dumps(run(), indent=2, allow_nan=False))
