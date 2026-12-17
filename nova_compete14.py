"""E14d: three competing temporal windows; synthetic latent prediction."""
import json
import platform
import resource
import time
import torch
from torch import nn

N = 8
SEEDS = (31401, 31402, 31403, 31404, 31405)
ARMS = ('raw', 'indexed', 'maximum', 'median', 'sorted')
REGIMES = ('clean', 'one', 'unseen', 'two', 'independent')


def render(pos):
    d = (torch.arange(N)-pos[:, None]+N//2) % N-N//2
    return torch.exp(-d.float().square())


def scene(seed, count, regime):
    g = torch.Generator().manual_seed(seed)
    def randn(*shape):
        return torch.randn(shape, generator=g)
    def signs(*shape):
        return (2*torch.randint(0, 2, shape, generator=g)-1).float()
    pos = torch.randint(N, (count,), generator=g)
    turn = signs(count).long()
    base = randn(count, 3, 29)
    light = (base[..., :-1]+base[..., 1:])/2**.5
    lag = torch.randint(0, 4, (count, 3), generator=g)
    if regime == 'unseen':
        lag.fill_(4)
    order = torch.rand(count, 3, generator=g).argsort(1)
    bad = torch.zeros(count, 3, dtype=torch.bool)
    if regime == 'train':
        bad.scatter_(1, order[:, :1], torch.rand(count, 1, generator=g)<.5)
    elif regime in ('one', 'unseen', 'independent', 'two'):
        bad.scatter_(1, order[:, :2 if regime == 'two' else 1], True)
    elif regime != 'clean':
        raise ValueError(regime)
    s = turn[:, None].float()*torch.where(bad, -1., 1.)
    if regime == 'independent':
        s = signs(count, 3)
    gain = torch.where(bad, 1.8, .7)[..., None]
    audio_noise = torch.where(bad, .08, .55)[..., None]
    light_noise = torch.where(bad, .08, .45)[..., None]
    idx = torch.arange(4, 28)[None, None, :]-lag[..., None]
    x = light[..., 4:]+light_noise*randn(count, 3, 24)
    y = gain*s[..., None]*light.gather(2, idx)+audio_noise*randn(count, 3, 24)
    dest = (pos+turn)%N
    past = render(pos)+.08*randn(count, N), x, y
    return past, render(dest)+.08*randn(count, N), dest, turn


def correlations(past):
    _, x, y = past
    def norm(a):
        return a/a.square().sum(-1, keepdim=True).sqrt().clamp_min(1e-8)
    y = norm(y[..., 4:])
    return torch.stack([(norm(x[..., 4-k:24-k])*y).sum(-1) for k in range(5)], -1)


def signed_max(c):
    mask = c.abs()==c.abs().amax(-1, keepdim=True)
    return (c*mask).sum(-1, keepdim=True)/mask.sum(-1, keepdim=True)


def features(past, arm):
    image, x, y = past
    if arm == 'raw':
        v = torch.cat((x.flatten(1), y.flatten(1)), 1)
    else:
        c = correlations(past)
        peak = signed_max(c).squeeze(-1)
        if arm == 'indexed':
            v = c.flatten(1)
        elif arm == 'maximum':
            v = signed_max(c.flatten(1))
        elif arm == 'median':
            v = peak.median(1, keepdim=True).values
        elif arm == 'sorted':
            v = peak.sort(1).values
        else:
            raise ValueError(arm)
    return torch.cat((image, v), 1)


def fit(net, x, y, steps, seed):
    g = torch.Generator().manual_seed(seed)
    opt = torch.optim.Adam(net.parameters(), lr=.005)
    for _ in range(steps):
        i = torch.randint(len(x), (128,), generator=g)
        loss = (net(x[i])-y[i]).square().mean()
        opt.zero_grad()
        loss.backward()
        opt.step()


def stats(z):
    center = z-z.mean(0)
    eig = torch.linalg.svdvals(center).square()
    mass = eig.sum()
    p = eig/mass.clamp_min(1e-12)
    return dict(variance=float(center.square().mean()),
                rank=float((-(p*p.clamp_min(1e-12).log()).sum()).exp()) if mass>0 else 0.)


def acc(x, y):
    return float((x==y).float().mean())


@torch.no_grad()
def score(z, gallery, past, dest, turn):
    pos = past[0].argmax(1)
    dist = torch.cdist(z, gallery)
    row = torch.arange(len(pos))
    direction = torch.where(dist[row,(pos+1)%N]<=dist[row,(pos-1)%N], 1, -1)
    return dict(direction=acc(direction,turn), destination=acc(dist.argmin(1),dest), **stats(z))


@torch.no_grad()
def controls(past, dest, turn):
    result = {}
    for arm in ('maximum', 'median'):
        start = time.process_time()
        direction = torch.where(features(past, arm)[:, -1]>=0, 1, -1)
        pred = (past[0].argmax(1)+direction)%N
        result[arm] = dict(direction=acc(direction,turn), destination=acc(pred,dest), cpu=time.process_time()-start)
    return result


def trial(seed):
    past, future, _, _ = scene(seed,4096,'train')
    tests = {k: scene(seed+100*(i+1),2048,k) for i,k in enumerate(REGIMES)}
    torch.manual_seed(seed)
    enc = nn.Sequential(nn.Linear(N,16),nn.SiLU(),nn.Linear(16,6))
    auto = nn.Sequential(enc,nn.Linear(6,N))
    fit(auto,past[0],past[0],200,seed)
    enc.requires_grad_(False)
    target = enc(future)
    gallery = enc(render(torch.arange(N)))
    row = dict(seed=seed,target=stats(target), controls={k:controls(p,d,t) for k,(p,_,d,t) in tests.items()})
    for arm in ARMS:
        torch.manual_seed(seed+500)
        start = time.process_time()
        x = features(past,arm)
        net = nn.Sequential(nn.Linear(x.shape[1],48),nn.SiLU(),nn.Linear(48,32),nn.SiLU(),nn.Linear(32,6))
        fit(net,x,target,400,seed+600)
        net.requires_grad_(False)
        row[arm] = dict(params=sum(p.numel() for p in net.parameters()),fit_cpu=time.process_time()-start)
        with torch.no_grad():
            for k,(p,_,d,t) in tests.items():
                start=time.process_time()
                z=net(features(p,arm))
                row[arm][k]=score(z,gallery,p,d,t)
                row[arm][k]['cpu']=time.process_time()-start
    return row


def check(row, arm):
    a=row[arm]
    gains={k:a[k]['direction']-row['maximum'][k]['direction'] for k in ('one','unseen')}
    gaps={k:a[k]['direction']-row['controls'][k]['median']['direction'] for k in gains}
    clean=a['clean']['direction']-row['maximum']['clean']['direction']
    independent=a['independent']['direction']
    latent=row['target']['rank']>=2 and all(a[k]['rank']>=2 and a[k]['variance']>=.01*row['target']['variance'] for k in gains)
    passed=min(gains.values())>=.10 and min(gaps.values())>=-.02 and clean>=-.02 and .45<=independent<=.55 and latent
    if arm=='median':
        passed=passed and a['params']==row['maximum']['params']
    return dict(gains=gains,gaps=gaps,clean_delta=clean,independent=independent,latent_ok=latent,passed=bool(passed))


def run():
    torch.set_num_threads(1)
    start=time.process_time()
    rows=[trial(s) for s in SEEDS]
    checks={a:[check(r,a) for r in rows] for a in ('median','sorted')}
    cpu=time.process_time()-start
    return dict(experiment='E14d',rows=rows,checks=checks,
                criteria={a:sum(c['passed'] for c in cs)>=4 and cpu<=30 for a,cs in checks.items()},
                cpu=cpu,peak_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
                python=platform.python_version(),torch=str(torch.__version__))


if __name__=='__main__':
    print(json.dumps(run(),indent=2))
