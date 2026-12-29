"""E14g: causal historical error dependence and confidence."""
import json
import platform
import resource
import time
import torch

SEEDS = (61001, 61002, 61003, 61004, 61005)
REGIMES = ('independent', 'copies', 'partial', 'new')
ARMS = ('independent', 'soft', 'threshold', 'oracle')


def scene(seed, n, regime):
    g = torch.Generator().manual_seed(seed)
    def errors(steps, mode):
        good = torch.rand(n, steps, 5, generator=g) < .75
        if mode in ('copies', 'partial'):
            shared = torch.rand(n, steps, 1, generator=g) < .75
            mask = torch.ones(n, steps, 1, dtype=torch.bool) if mode == 'copies' else torch.rand(n, steps, 1, generator=g) < .7
            good[:, :, :3] = torch.where(mask, shared, good[:, :, :3])
        return good
    hist = errors(48, 'independent' if regime == 'new' else regime)
    now = errors(1, 'copies' if regime == 'new' else regime)[:, 0]
    y = torch.where(torch.rand(n, generator=g) < .5, -1., 1.)
    signs = y[:, None]*(2*now.float()-1)
    perm = torch.rand(n, 5, generator=g).argsort(1)
    return hist.gather(2, perm[:, None, :].expand(-1, 48, -1)), signs.gather(1, perm), y, perm < 3


def dependence(hist):
    h = hist.float()
    c = h-h.mean(1, keepdim=True)
    norm = c.square().sum(1).sqrt()
    corr = c.transpose(1, 2)@c/(norm[:, :, None]*norm[:, None, :]).clamp_min(1e-8)
    corr = corr.clamp(0, 1)
    corr.diagonal(dim1=1, dim2=2).zero_()
    return corr


def scores(hist, signs, group, regime):
    c = hist.sum(1).float()
    w = ((1+c)/(49-c)).log()
    corr = dependence(hist)
    oracle = torch.where(group, 3., 1.) if regime in ('copies', 'partial') else 1.
    return dict(independent=(signs*w).sum(1),
                soft=(signs*w/(1+corr.sum(2))).sum(1),
                threshold=(signs*w/(1+(corr>=.5).sum(2))).sum(1),
                oracle=(signs*w/oracle).sum(1))


def measure(s, y, threshold):
    correct = torch.where(s>=0, 1., -1.) == y
    keep = s.abs() >= threshold
    n = len(y)
    k = int(keep.sum())
    e = int((keep & ~correct).sum())
    # Stable descending sort preserves original row order at ties.
    top = s.abs().argsort(descending=True, stable=True)[:int(.7*n)]
    top_e = int((~correct[top]).sum())
    return dict(n=n, correct=int(correct.sum()), kept=k, errors=e,
                accuracy=float(correct.float().mean()), coverage=k/n,
                risk=e/k if k else None, top_n=len(top), top_errors=top_e,
                risk70=top_e/len(top), brier=float((s.sigmoid()-(y>0).float()).square().mean()),
                logloss=float(torch.nn.functional.softplus(-y*s).mean()))


def trial(seed):
    h,s,y,g = scene(seed,2048,'independent')
    cal = scores(h,s,g,'independent')
    thresholds = {a:float(torch.quantile(v.abs(),.3)) for a,v in cal.items()}
    row = dict(seed=seed, thresholds=thresholds, arms={a:{} for a in ARMS})
    for i,r in enumerate(REGIMES):
        h,s,y,g = scene(seed+100*(i+1),4096,r)
        for a,v in scores(h,s,g,r).items():
            row['arms'][a][r] = measure(v,y,thresholds[a])
    return row


def check(row, arm):
    a,b = row['arms'][arm],row['arms']['independent']
    gain = b['copies']['brier']-a['copies']['brier']
    delta = a['copies']['accuracy']-b['copies']['accuracy']
    passed = (gain >= .005 and delta >= .02 and a['copies']['risk70'] <= b['copies']['risk70']
              and a['independent']['accuracy'] >= b['independent']['accuracy']-.015
              and a['independent']['brier'] <= b['independent']['brier']+.005
              and a['partial']['brier'] <= b['partial']['brier'])
    return dict(brier_gain=gain, accuracy_gain=delta, passed=bool(passed))


def run():
    torch.set_num_threads(1)
    start=time.process_time()
    rows=[trial(s) for s in SEEDS]
    checks={a:[check(r,a) for r in rows] for a in ('soft','threshold')}
    cpu=time.process_time()-start
    return dict(experiment='E14g', rows=rows, checks=checks,
                criteria={a:sum(c['passed'] for c in v)>=4 and cpu<=30 for a,v in checks.items()},
                cpu=cpu, peak_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
                python=platform.python_version(), torch=str(torch.__version__))


if __name__=='__main__':
    print(json.dumps(run(),indent=2))
