"""E14m: sliding, causal triplet alarms under changing innovation covariance."""
import json
import platform
import resource
import time

import numpy as np

from nova_contrast14 import AR, MODES
from nova_future14 import weights
from nova_sudden14 import LEFT, RIGHT, MEMBERS, PAIR_MAP
from nova_suffix14 import calibration

SEEDS = range(77561, 77566)
WINDOW = 12


def streams(seed, stream, n, ar, share, *, return_target=False, onset_stop=56, duration=None, overlap=None):
    rng = np.random.default_rng([seed, stream])
    normal = rng.standard_normal
    sigma = rng.uniform(.7, 1.3, (n, 1, 5, 1))
    p = weights(sigma * normal((n, 48, 5, 2)))[0]
    group = rng.integers(len(MEMBERS), size=n)
    onset = rng.integers(24, onset_stop, size=n)
    active = np.arange(96)[None, :] >= onset[:, None]
    if duration is not None:
        active &= np.arange(96)[None, :] < onset[:, None] + duration
    rho = share * (active[:, :, None] & MEMBERS[group, None, :])[..., None]
    if overlap is not None:
        if overlap not in (1, 2) or duration is not None or not return_target:
            raise ValueError("switch requires overlap 1 or 2, targets and no duration")
        counts = MEMBERS.astype(int) @ MEMBERS.T
        choices = np.where(counts == overlap)[1].reshape(len(MEMBERS), -1)
        switch = np.random.default_rng([seed, stream, 14, overlap])
        new = choices[group, switch.integers(choices.shape[1], size=n)]
        after = np.arange(96)[None, :] >= onset[:, None] + 24
        rho = np.where(after[..., None, None], share*MEMBERS[new, None, :, None], rho)
        group = (group, new)
    noise = (np.sqrt(1-rho)*normal((n, 96, 5, 2))
             + np.sqrt(rho)*normal((n, 96, 1, 2)))
    if ar:
        scale = np.sqrt(1-ar**2)
        for t in range(1, 96):
            noise[:, t] = ar*noise[:, t-1] + scale*noise[:, t]
    velocity = normal((n, 96, 1, 2))
    obs = velocity + sigma*noise
    if return_target:
        return obs, p, onset, group, velocity[:, :, 0]
    return obs, p, onset, group


def rolling(obs, p, window=WINDOW):
    """E14k increments score, via prefix sums of pair energies."""
    change = np.diff(obs, axis=1)
    delta = change[:, :, LEFT] - change[:, :, RIGHT]
    energy = np.square(delta).sum(-1)
    prefix = np.pad(energy.cumsum(1), ((0, 0), (1, 0), (0, 0)))
    span = window-1
    ratios = (prefix[:, span:] - prefix[:, :-span]) / (1/p[:, LEFT] + 1/p[:, RIGHT])[:, None]
    avg = ratios.mean(-1, keepdims=True)
    relative = np.divide(ratios, avg, out=np.ones_like(ratios), where=avg > 0)
    return relative @ PAIR_MAP


def confirm(labels, length):
    """-1 means no alarm. No carry-over across different triplets."""
    if not 1 <= length <= labels.shape[1]:
        raise ValueError("invalid run length")
    view = np.lib.stride_tricks.sliding_window_view(labels, length, axis=1)
    output = np.full_like(labels, -1)
    output[:, length-1:] = np.where((view == view[..., -1:]).all(-1), view[..., -1], -1)
    return output


def metrics(labels, onset, group, positive, window=WINDOW):
    alarm = labels >= 0
    if not positive:
        return dict(any_alert=float(alarm.any(1).mean()), rate=float(alarm.mean()))
    age = np.arange(labels.shape[1])[None, :] + window - onset[:, None]
    correct = (labels == group[:, None]) & (age > 0) & (age <= 24)
    delay = np.where(correct, age, 25).min(1)
    return dict(pre=float((alarm & (age <= 0)).any(1).mean()),
                by12=float((delay <= 12).mean()), by24=float((delay <= 24).mean()),
                median=float(np.median(delay)), p90=float(np.quantile(delay, .9, method="higher")))


def passed(rows):
    for row in rows:
        a, b = row["independent"]
        if b["any_alert"] > min(.10, a["any_alert"]):
            return False
        for mode, target in (("partial", .90), ("copies", .98)):
            a, b = row[mode]
            if b["by24"] < target or b["median"] - a["median"] > 4:
                return False
    return True


def trial(seed, n=512, cal=2048):
    cutoff = calibration(seed, cal)["long"]
    rows = []
    for i, ar in enumerate(AR):
        row = {}
        for j, mode in enumerate(MODES):
            obs, p, onset, group = streams(seed, 10+3*i+j, n, ar, (0., .7, 1.)[j])
            values = rolling(obs, p)
            labels = np.where(values.min(-1) < cutoff, values.argmin(-1), -1)
            row[mode] = [metrics(confirm(labels, k), onset, group, j > 0) for k in (1, 3)]
        rows.append(row)
    return dict(seed=seed, cutoff=cutoff, results=rows, passed=passed(rows))


def run():
    start = time.process_time()
    trials = [trial(seed) for seed in SEEDS]
    cpu = time.process_time()-start
    count = sum(t["passed"] for t in trials)
    return dict(experiment="E14m", python=platform.python_version(), numpy=np.__version__,
                cpu_seconds=cpu, peak_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
                trained_parameters=0, ar_order=AR, confirmation_order=[1, 3],
                trials=trials, count=count, passed=count >= 4 and cpu <= 30)


if __name__ == "__main__":
    print(json.dumps(run(), indent=2, allow_nan=False))
