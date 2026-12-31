"""E19e-g. Test appearance, then locate without any return annotations."""
from collections import Counter
import json
import time

import numpy as np

from nova_ablation18 import count, resources
from nova_cross19 import DIRECTIONS, EPISODES, errors, run

RUST = [(518,326),(515,302),(452,246),(435,246)]
STORE = {
    'C3': ('S', (29,35,60,66), [(494,190),(492,178),(509,201),(497,202)], RUST),
    'T3': ('S', (29,35,60,66), [(392,184),(398,183),(390,167),(375,165)], RUST)
}


def colors(frame, xy, step=1):
    offset = np.arange(-24+step//2,24,step)
    x = xy[:,0,None,None]+offset[None,None,:]
    y = xy[:,1,None,None]+offset[None,:,None]
    return np.median(frame[y,x],axis=(1,2))


def ablate(a, b):
    choices = {}
    for key, transform in [('rgb', lambda x:x),
                           ('luma', lambda x:x @ np.array([[.299],[.587],[.114]])),
                           ('ratios', lambda x:x/np.maximum(x.sum(1,keepdims=True),1))]:
        x,y = transform(a),transform(b)
        costs = [np.linalg.norm(x-v,axis=1).sum() for v in (y,y[::-1])]
        choices[key] = int(costs[1] < costs[0])
    return choices


def distinct(costs):
    """Minimum assignment for two targets, with different column indices."""
    i,j = costs.argmin(axis=1)
    if i != j:
        return [i,j]
    other = costs.copy()
    other[:,i] = np.inf
    u,v = other.argmin(axis=1)
    return [i,v] if costs[0,i]+costs[1,v] <= costs[0,u]+costs[1,j] else [u,j]


def search(first, last, init, start, ratio):
    h,w = last.shape[:2]
    grid = np.mgrid[24:w-23:8,24:h-23:8].reshape(2,-1).T
    predicted = start+(start-init)*ratio
    old, new = colors(first,start,8), colors(last,grid,8)
    rgb = np.linalg.norm(old[:,None]-new,axis=2)
    motion = np.linalg.norm(predicted[:,None]-grid,axis=2)
    out = dict(hold=start, velocity=predicted)
    for name,costs in [('rgb',rgb),('motion',motion),('sum',rgb+motion)]:
        out[name] = grid[distinct(costs)]
    return out


def extra(frames,times,truth):
    a,b,c,_ = times
    init,start,end,_ = truth
    tic = time.process_time_ns()
    found = search(frames[b],frames[c],init,start,(c-b)/(b-a))
    elapsed = time.process_time_ns()-tic
    estimates = {k:dict(xy=p.tolist(),errors=errors(p,end)) for k,p in found.items()}
    ordered = end[np.argsort(end[:,0])]
    expected = int(end[0,0]>end[1,0])
    original = ablate(colors(frames[b],start),colors(frames[c],ordered))
    rows = {}
    for seed in range(1901,1906):
        rng = np.random.default_rng(seed)
        row = {}
        for _ in range(12):
            dx,dy = DIRECTIONS[rng.integers(0,4,(2,2))]
            x,y = start+dx,end+dy
            count(row,ablate(colors(frames[b],x), colors(frames[c],y[np.argsort(y[:,0])])),expected)
        rows[seed] = row
    return dict(ablation=rows, exact=original, search=estimates, search_cpu_ns=elapsed)


if __name__ == '__main__':
    tic = time.process_time()
    episodes = run(EPISODES | STORE, extra)
    print(json.dumps(dict(episodes=episodes,resources=resources(tic)),indent=2,allow_nan=False))
