"""E14e: causal historical reliability and selective binary prediction."""
import json
import platform
import resource
import time

import torch

SEEDS = (41001, 41002, 41003, 41004, 41005)
ARMS = ('majority', 'raw', 'fixed', 'learned')
REGIMES = ('standard', 'misleading', 'ambiguous')


def scene(seed, count, regime):
    g = torch.Generator().manual_seed(seed)
    def rand(*shape):
        return torch.rand(shape, generator=g)
    def sign(*shape):
        return torch.where(rand(*shape) < .5, -1., 1.)
    p = torch.where(rand(count, 3) < .5, .15, .85)
    if regime == 'misleading':
        p.fill_(.15)
        p.scatter_(1, torch.randint(3, (count, 1), generator=g), .85)
    elif regime == 'ambiguous':
        p.fill_(.5)
    elif regime != 'standard':
        raise ValueError(regime)
    history = sign(count, 12, 1)
    truth = sign(count)
    def observe(y, prob):
        shape = (*y.shape[:-1], 3)
        s = y * torch.where(rand(*shape) < prob, 1., -1.)
        return s * (.5 + rand(*shape)) + .15 * torch.randn(shape, generator=g)
    prior = observe(history, p[:, None, :])
    current = observe(truth[:, None], p)
    k = (torch.where(prior >= 0, 1., -1.) == history).sum(1)
    return current, k, truth


def features(current, k):
    s = torch.where(current >= 0, 1., -1.)
    l = ((k + 1.) / (13. - k)).log()
    return s, l


def scores(current, k, arm, weights=None):
    s, l = features(current, k)
    if arm == 'majority':
        return s.sum(1)
    if arm == 'raw':
        return current.sum(1)
    if arm == 'fixed':
        return (s*l).sum(1)
    if arm == 'learned':
        return (s*(weights[0]*l + weights[1])).sum(1)
    raise ValueError(arm)


def train(current, k, truth):
    w = torch.tensor([1., 0.], requires_grad=True)
    for _ in range(100):
        loss = torch.nn.functional.softplus(-truth*scores(current, k, 'learned', w)).mean()
        grad, = torch.autograd.grad(loss, w)
        with torch.no_grad():
            w -= .1*grad
    return w.detach()


def measure(score, truth, threshold):
    correct = torch.where(score >= 0, 1., -1.) == truth
    keep = score.abs() >= threshold
    n = int(keep.sum())
    good = int((keep & correct).sum())
    return dict(n=len(truth), correct=int(correct.sum()), kept=n, kept_correct=good,
                accuracy=float(correct.float().mean()), coverage=n/len(truth),
                risk=(n-good)/n if n else None)


def trial(seed):
    x, k, y = scene(seed, 4096, 'standard')
    w = train(x, k, y)
    cx, ck, cy = scene(seed+100, 2048, 'standard')
    test = {r: scene(seed+200+100*i, 4096, r) for i, r in enumerate(REGIMES)}
    row = dict(seed=seed, weights=w.tolist(), arms={})
    for a in ARMS:
        sc = scores(cx, ck, a, w)
        threshold = float(torch.quantile(sc.abs(), .3))
        out = dict(threshold=threshold, calibration=measure(sc, cy, threshold))
        for r, (xx, kk, yy) in test.items():
            out[r] = measure(scores(xx, kk, a, w), yy, threshold)
        row['arms'][a] = out
    return row


def check(row, arm):
    a = row['arms'][arm]
    fixed = row['arms']['fixed']
    majority = row['arms']['majority']
    m, s, q = (a[k] for k in ('misleading', 'standard', 'ambiguous'))
    gain = m['accuracy'] - majority['misleading']['accuracy']
    passed = (gain >= .15 and m['accuracy'] >= fixed['misleading']['accuracy']-.02
              and s['accuracy'] >= fixed['standard']['accuracy']-.02
              and m['coverage'] >= .5 and m['risk'] is not None and m['risk'] <= .05
              and q['coverage'] <= .3 and .45 <= q['accuracy'] <= .55)
    return dict(gain=gain, passed=bool(passed))


def run():
    torch.set_num_threads(1)
    start = time.process_time()
    rows = [trial(seed) for seed in SEEDS]
    checks = {a: [check(r, a) for r in rows] for a in ('fixed', 'learned')}
    cpu = time.process_time()-start
    return dict(experiment='E14e', rows=rows, checks=checks,
                criteria={a: sum(c['passed'] for c in v) >= 4 and cpu <= 15 for a, v in checks.items()},
                cpu=cpu, peak_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
                python=platform.python_version(), torch=str(torch.__version__))


if __name__ == '__main__':
    print(json.dumps(run(), indent=2))
