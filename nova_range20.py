"""E20e-g. Fixed-budget absolute appearance baselines and forecasts."""
import argparse
import json
import time

import numpy as np

from nova_ablation18 import resources
from nova_cross19 import decode
from nova_loss20 import CASES, evaluate
from nova_real18 import LocalTrack
from nova_texture18 import gray


class AbsoluteTrack:
    def __init__(self, frame, xy, stride):
        x, y = xy
        if not (24 <= x <= frame.shape[1]-24 and 24 <= y <= frame.shape[0]-24):
            raise ValueError('Incomplete initial patch')
        self.template = frame[y-24:y+24:4, x-24:x+24:4].astype(np.int16)
        self.xy = xy
        self.offsets = np.arange(-10, 11) * stride
        self.low = False

    def step(self, frame):
        x, y = self.xy
        xs, ys = x+self.offsets, y+self.offsets
        xs = xs[(xs >= 24) & (xs <= frame.shape[1]-24)]
        ys = ys[(ys >= 24) & (ys <= frame.shape[0]-24)]
        windows = np.lib.stride_tricks.sliding_window_view(frame, (48,48), axis=(0,1))
        samples = windows[ys[:, None]-24, xs-24, ..., ::4, ::4]
        if frame.ndim == 3:
            samples = np.moveaxis(samples, 2, -1)
        diff = np.abs(samples-self.template)
        costs = diff.reshape(len(ys), len(xs), -1).mean(axis=-1)
        cost = float(costs.min())
        distance = (ys[:, None]-y)**2 + (xs-x)**2
        i, j = np.unravel_index(np.where(costs == cost, distance, np.inf).argmin(), costs.shape)
        self.xy = int(xs[j]), int(ys[i])
        reject = self.low and cost > 25.5
        self.low = cost > 25.5
        return self.xy, cost, dict(track=False, gate=reject)


def forecast(rows, labels, initial):
    previous = current = np.asarray(initial)
    errors = []
    for t, target in sorted(labels.items()):
        errors.append([float(np.linalg.norm(p-target))
                       for p in (current, 2*current-previous)])
        previous, current = current, np.asarray(rows[t][0])
    return np.mean(errors, axis=0).tolist()


def transfer():
    from nova_track19 import CASES as tracks

    yield 'cauliflower', 'F', (65, 82, 89, 98, 5,
                               [(470,230),(365,230),(255,230),(142,230)])
    yield 'orange', 'F', (85, 100, None, 100, 5,
                          [(490,230),(377,230),(265,230),(150,230)])
    for key in ('vest', 'bag', 'car'):
        source, start, points = tracks[key]
        yield key, source, (start, start+24, None, start+24, 4, points)


def run(held_out=False):
    output, cpu = {}, {}
    cases = transfer() if held_out else ((k, k, case) for k, case in CASES.items())
    for key, source, (start, last, first, end, stride, points) in cases:
        labels = {start+i*stride: p for i, p in enumerate(points) if i}
        stream = decode(source, range(start, end+1))
        rgb = next(stream)[1]
        mono = gray(rgb)
        models = {name+str(step): AbsoluteTrack(frame, points[0], step)
                  for name, frame in [('gray', mono), ('rgb', rgb)] for step in (2,4)}
        models['adaptive'] = LocalTrack(mono, points[0], .25)
        traces = {m: {} for m in models}
        for t, rgb in stream:
            mono = gray(rgb)
            for m, model in models.items():
                tic = time.process_time()
                if m == 'adaptive':
                    row = (model.step(mono).tolist(), None, dict(track=False))
                else:
                    row = model.step(rgb if m.startswith('rgb') else mono)
                cpu[m] = cpu.get(m, 0.) + time.process_time()-tic
                traces[m][t] = row
        output[key] = {}
        for m, rows in traces.items():
            data = evaluate(rows, last, first, labels, points[0])
            del data['methods']['hold']
            if m != 'adaptive':
                template = models[m].template
                data['uniform'] = bool(np.all(template == template[0,0]))
            data['hold_velocity_px'] = forecast(rows, labels, points[0])
            data['trace'] = [[t, *p, cost] for t, (p, cost, _) in rows.items()]
            output[key][m] = data
    return output, cpu


if __name__ == '__main__':
    tic = time.process_time()
    parser = argparse.ArgumentParser()
    parser.add_argument('--transfer', action='store_true')
    cases, cpu = run(parser.parse_args().transfer)
    print(json.dumps(dict(cases=cases, step_cpu_s=cpu, resources=resources(tic)),
                     allow_nan=False))
