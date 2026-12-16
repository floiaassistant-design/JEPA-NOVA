"""E10e: paired grid precision, with and without refitting."""
import json
import platform
import time

import torch

from acceleration_crossing import design, predict, scenes
from curved_memory import credits, fit_motion, infer
from pixel_memory import bound

SIDES = (48, 96, 192)


def grid(xy, side):
    scale = side/24
    center = (side-1)/2
    pixels = (center+xy*scale).round().long()
    if pixels.min() < 0 or pixels.max() >= side:
        raise ValueError('outside image')
    index = (side*pixels[..., 0]+pixels[..., 1]).transpose(1, 2)
    return (pixels-center)/scale, index


def raster(index, colors, side):
    n = len(index)
    levels = torch.full(index.shape, .7)
    levels[:, 0, 0] = 1.
    frames = torch.zeros(n, 4, side*side)
    frames.scatter_add_(2, index, levels)
    rgb = torch.zeros(n, 4, side*side, 3)
    rgb.scatter_add_(2, index[..., None].expand_as(colors), colors)
    return frames.view(n, 4, side, side), rgb


def visibility(index):
    return (index[:, :, 0] != index[:, :, 1]).all(1)


@torch.no_grad()
def measure(models, frozen, xy, colors, side, common, names=('net', 'frozen')):
    observed, index = grid(xy, side)
    visible = visibility(index)
    h = observed[:, 0, :3]
    pred = predict(h, models[1])
    del pred['still']
    for name, net in [('net', models[0]), ('frozen', frozen)]:
        pred[name] = h[:, -1]+net(design(h))
    rmse = {k: (v-xy[:, 0, 3]).square().sum(1).mean().sqrt().item()
            for k, v in pred.items()}
    parts = {k: [] for k in pred}
    errors = 0
    for ids, rgb in zip(index.split(16), colors.split(16)):
        frames, image = raster(ids, rgb, side)
        idx, ok, motion, cue = infer(models, frames, image)
        motion['frozen'] = infer((frozen, {}), frames, image)[2]['net']
        valid = visibility(ids) & ok & (idx[:, 0, 0] == ids[:, 0, 0])
        valid &= (idx.sort(2).values == ids.sort(2).values).all(2).all(1)
        errors += int((visibility(ids) & ~valid).sum())
        truth = (idx[:, 1:, 1] == ids[:, 1:, 0]).long() @ torch.tensor([4, 2, 1])
        extra = bound(cue)
        for k, cost in motion.items():
            parts[k].append(torch.stack([credits(c, truth, valid)[0]
                                         for c in (cost, cost+extra)], 1))
    values = {k: torch.cat(v) for k, v in parts.items()}
    scores = {k: dict(total=v.mean(0).tolist(), common=v[common].mean(0).tolist(),
                      rmse=rmse[k]) for k, v in values.items()}
    delta = (values['acceleration']-values['velocity'])[common, 1]
    row = dict(scores=scores, fused=int((~visible).sum()), errors=errors,
               delta=delta.mean().item(), se=delta.std().item()/len(delta)**.5)
    if names != ('net', 'frozen'):
        net_delta = (values['net']-values['frozen'])[:, 1]
        row['net_delta_se'] = net_delta.std().item()/len(xy)**.5
        scores[names[0]] = scores.pop('net')
        scores[names[1]] = scores.pop('frozen')
    return row


def dataset(seed, offset, sides):
    train = scenes(4096, seed, False)[0]
    xy = scenes(1024, seed+offset)[0]
    g = torch.Generator().manual_seed(seed+60000)
    colors = torch.rand(len(xy), 1, 2, 3, generator=g)+.1*torch.randn(len(xy), 4, 2, 3, generator=g)
    common = torch.stack([visibility(grid(xy, s)[1]) for s in sides]).all(0)
    return train, xy, colors, common


def trial(seed):
    start = time.process_time()
    train, xy, colors, common = dataset(seed, 10000, SIDES)
    rows = {}
    for side in SIDES:
        models = fit_motion(grid(train, side)[0], seed)
        if side == SIDES[0]:
            frozen = models[0]
        rows[side] = measure(models, frozen, xy, colors, side, common)
    ratio = rows[192]['scores']['acceleration']['rmse']/rows[48]['scores']['acceleration']['rmse']
    return dict(rows=rows, common=int(common.sum()), ratio=ratio,
                gate=ratio <= .6 and rows[48]['delta'] < 0 < rows[192]['delta'],
                cpu=time.process_time()-start)


def run():
    torch.set_num_threads(1)
    return dict(experiment='E10e', python=platform.python_version(), torch=str(torch.__version__),
                net_parameters=114, linear_parameters=8,
                seeds={s: trial(s) for s in range(12301, 12304)})


if __name__ == '__main__':
    print(json.dumps(run(), indent=2, allow_nan=False))
