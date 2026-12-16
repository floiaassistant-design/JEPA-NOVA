"""E8q: learn a 2-D motion predictor, then associate unordered detections."""
import json
import platform
import time

import torch
from torch import nn

from temporal_order import latent_stats


def scenes(n, seed, crossing):
    g = torch.Generator().manual_seed(seed)
    centers = 10*torch.rand(n, 2, 2, generator=g)-5
    if crossing:
        centers[:, 1] = centers[:, 0]
    velocity = 4*torch.rand(n, 2, 2, generator=g)-2
    times = torch.tensor([-2., -1., 1.])
    clean = centers[:, :, None] + velocity[:, :, None]*times[None, None, :, None]
    observed = clean + .03*torch.randn(clean.shape, generator=g)
    label = torch.randint(2, (n,), generator=g)
    candidates = observed[torch.arange(n)[:, None], torch.stack((label, 1-label), 1), 2]
    return dict(history=observed[:, :, :2], candidates=candidates, label=label,
                future=observed[:, :, 2], clean=clean)


class Motion(nn.Module):
    def __init__(self):
        super().__init__()
        self.encoder = nn.Sequential(nn.Linear(2, 16), nn.Tanh())
        self.head = nn.Linear(16, 2)

    def forward(self, delta):
        z = self.encoder(delta)
        return self.head(z), z


def learn(data, seed):
    torch.manual_seed(seed)
    m = Motion()
    opt = torch.optim.Adam(m.parameters(), lr=.003)
    g = torch.Generator().manual_seed(seed+50000)
    x = data["history"][:, 0]
    y = data["future"][:, 0]-x[:, 1]
    delta = x[:, 1]-x[:, 0]
    for _ in range(350):
        idx = torch.randint(len(x), (128,), generator=g)
        loss = (m(delta[idx])[0]-y[idx]).square().mean()
        opt.zero_grad()
        loss.backward()
        opt.step()
    return m.eval()


def score(pred, test):
    dist = (pred[:, :, None]-test["candidates"][:, None]).square().sum(-1)
    choice = dist.argmin(-1)
    labels = torch.stack((test["label"], 1-test["label"]), 1)
    correct = choice == labels
    prob = (-dist[:, 0]/.25).softmax(-1)
    p = prob[:, 1]
    label = labels[:, 0].float()
    paired = torch.cat((label, 1-label))
    decisions = choice[:, 0].repeat(2)
    ambiguous = dict(accuracy=(decisions == paired).float().mean().item(),
                     confidence=prob.amax(-1).mean().item(),
                     brier=(p.repeat(2)-paired).square().mean().item())
    change = pred[:, 1]-pred[:, 0]
    true_change = test["clean"][:, 1, 2]-test["clean"][:, 0, 2]
    return dict(accuracy=correct[:, 0].float().mean().item(),
                both=correct.all(1).float().mean().item(),
                rmse=(pred[:, 0]-test["future"][:, 0]).square().sum(-1).mean().sqrt().item(),
                nrmse=((change-true_change).square().sum()/true_change.square().sum()).sqrt().item(),
                ambiguous=ambiguous)


def trial(seed):
    train = scenes(4096, seed, False)
    test = scenes(1024, seed+10000, True)
    start = time.process_time()
    model = learn(train, seed)
    elapsed = time.process_time()-start
    with torch.no_grad():
        last = test["history"][:, :, 1]
        delta = last-test["history"][:, :, 0]
        displacement, z = model(delta)
        latent = latent_stats(z[:, 0])
        learned = score(last+displacement, test)
        geometry = score(last+2*delta, test)
        persistence = score(last, test)
    gate = (learned["accuracy"] >= .95 and learned["accuracy"] >= geometry["accuracy"]-.02
            and learned["both"] >= .90 and learned["nrmse"] <= .15
            and latent["effective_rank"] >= 2)
    return dict(learned=learned, geometry=geometry, persistence=persistence,
                latent=latent, train_cpu=elapsed, gate=gate)


def run():
    torch.set_num_threads(1)
    seeds = {}
    for seed in (10001, 10002, 10003):
        start = time.process_time()
        seeds[str(seed)] = trial(seed)
        seeds[str(seed)]["cpu"] = time.process_time()-start
    return dict(experiment="E8q", seeds=seeds, parameters=sum(p.numel() for p in Motion().parameters()),
                python=platform.python_version(), torch=str(torch.__version__))


if __name__ == "__main__":
    print(json.dumps(run(), indent=2, allow_nan=False))
