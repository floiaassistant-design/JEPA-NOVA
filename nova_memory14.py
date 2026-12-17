"""E14f: bounded causal reliability memory, synthetic decision diagnostic."""
import json
import platform
import resource
import time
import torch

SEEDS = (51001, 51002, 51003, 51004, 51005)
ARMS = ('cumulative', 'window', 'exponential')
REGIMES = ('stable', 'change', 'delayed')
PHASES = {'before': (24, 120), 'transition': (120, 144), 'after': (144, 240)}


def scene(seed, regime, streams=128, steps=240):
    g = torch.Generator().manual_seed(seed)
    def rand(*shape):
        return torch.rand(shape, generator=g)
    p = torch.where(rand(streams, 3) < .5, .15, .85)
    p = p[:, None, :].expand(-1, steps, -1).clone()
    if regime != 'stable':
        p[:, 120:] = 1-p[:, 120:]
    y = torch.where(rand(streams, steps) < .5, -1., 1.)
    x = y[..., None]*torch.where(rand(streams, steps, 3) < p, 1., -1.)
    x = x*(.5+rand(streams, steps, 3)) + .15*torch.randn(x.shape, generator=g)
    s = torch.where(x >= 0, 1., -1.)
    available = rand(streams, steps) >= (.25 if regime == 'delayed' else 0.)
    return s, y, available, 8 if regime == 'delayed' else 1


def predict(signs, truth, available, delay, arm):
    if delay < 1:
        raise ValueError('feedback must arrive after prediction')
    if arm not in ARMS:
        raise ValueError(arm)
    n, steps, sources = signs.shape
    c = torch.zeros(n, sources)
    total = torch.zeros(n, 1)
    if arm == 'window':
        buffer = torch.zeros(n, 12, sources, dtype=torch.bool)
        ptr = torch.zeros(n, dtype=torch.long)
    result = torch.empty(n, steps)
    for t in range(steps):
        j = t-delay
        if j >= 0:
            ix = available[:, j].nonzero().flatten()
            correct = signs[ix, j] == truth[ix, j, None]
            if arm == 'window':
                c[ix] += correct.float()-buffer[ix, ptr[ix]].float()
                buffer[ix, ptr[ix]] = correct
                ptr[ix] = (ptr[ix]+1)%12
                total[ix] = (total[ix]+1).clamp_max(12)
            else:
                decay = .85 if arm == 'exponential' else 1.
                c[ix] = decay*c[ix]+correct.float()
                total[ix] = decay*total[ix]+1
        weight = ((1+c)/(1+(total-c).clamp_min(0))).log()
        result[:, t] = (signs[:, t]*weight).sum(1)
    return result


def measure(score, y, threshold):
    correct = torch.where(score >= 0, 1., -1.) == y
    keep = score.abs() >= threshold
    n = y.numel()
    good = int(correct.sum())
    kept = int(keep.sum())
    errors = int((keep & ~correct).sum())
    return dict(n=n, correct=good, kept=kept, errors=errors,
                accuracy=good/n, coverage=kept/n, risk=errors/kept if kept else None)


def recovery(score, y):
    for t in range(120, 240, 12):
        if measure(score[:, t:t+12], y[:, t:t+12], 0.)['accuracy'] >= .80:
            return t+12-120, False
    return 120, True


def trial(seed):
    cal = scene(seed, 'stable')
    tests = {r: scene(seed+100*(i+1), r) for i, r in enumerate(REGIMES)}
    row = dict(seed=seed, arms={})
    for arm in ARMS:
        start = time.process_time()
        threshold = float(torch.quantile(predict(*cal, arm)[:, 24:].abs().flatten(), .3))
        result = dict(threshold=threshold)
        for r, data in tests.items():
            s = predict(*data, arm)
            y = data[1]
            result[r] = {k: measure(s[:, a:b], y[:, a:b], threshold)
                         for k, (a, b) in PHASES.items()}
            if r != 'stable':
                result[r]['recovery'], result[r]['censored'] = recovery(s, y)
        result['cpu'] = time.process_time()-start
        row['arms'][arm] = result
    return row


def check(row, arm):
    a = row['arms'][arm]
    c = row['arms']['cumulative']
    w = row['arms']['window']
    gain = a['change']['after']['accuracy']-c['change']['after']['accuracy']
    gap = a['change']['after']['accuracy']-w['change']['after']['accuracy']
    stable = a['stable']['before']['accuracy']-c['stable']['before']['accuracy']
    d = a['delayed']['after']
    passed = (gain >= .10 and gap >= -.02 and stable >= -.03
              and d['accuracy'] >= .75 and d['coverage'] >= .45
              and d['risk'] is not None and d['risk'] <= .15
              and a['change']['recovery'] <= 36 and not a['change']['censored'])
    return dict(gain=gain, gap=gap, stable_delta=stable, passed=bool(passed))


def run():
    torch.set_num_threads(1)
    start = time.process_time()
    rows = [trial(seed) for seed in SEEDS]
    checks = {a: [check(r, a) for r in rows] for a in ('window', 'exponential')}
    cpu = time.process_time()-start
    return dict(experiment='E14f', rows=rows, checks=checks,
                criteria={a: sum(c['passed'] for c in v) >= 4 and cpu <= 30
                          for a, v in checks.items()},
                state={'cumulative': '4 scalars', 'exponential': '4 scalars',
                       'window': '36 booleans + 4 scalars + ring pointer',
                       'feedback_queue': 'up to delay steps of 3 signs per stream; availability/outcome delivered externally'},
                cpu=cpu, peak_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
                python=platform.python_version(), torch=str(torch.__version__))


if __name__ == '__main__':
    print(json.dumps(run(), indent=2))
