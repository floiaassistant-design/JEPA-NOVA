"""E19y-z. Compute exactly the local rows, then compare causal forecasts."""
import json
import time

import numpy as np

from nova_ablation18 import resources
from nova_cross18 import foreground
from nova_propose19 import XY, features, fit, heat, stats
from nova_track19 import CASES, follow, nearest_max, neighborhood, signal, streams


def cropped(current, past, ids):
    cells = XY[ids]//8
    # Extra cell beyond the five-cell support for finite differences.
    lo = np.maximum(0,cells.min(0)-6)
    hi = np.minimum([80,45],cells.max(0)+7)
    x,y = lo*8
    right,bottom = hi*8
    rgb = current[y:bottom,x:right]
    mask = foreground(rgb,past[y:bottom,x:right])
    rows = features(rgb,mask)
    u,v = (cells-lo).T
    return rows[v*(hi[0]-lo[0])+u]


def fast(frames, start):
    point = np.asarray(start)
    path = {0:point}
    w,b = fit([stats(signal(frames,0),heat(point[None]))],125)
    for t in sorted(k for k in frames if k>0):
        lag = max(k for k in frames if k<=t-6)
        ids = neighborhood(point)
        scores = cropped(frames[t],frames[lag],ids)@w+b
        point = nearest_max(scores,XY[ids],point)
        path[t] = point
    return path


def forecast(history):
    xy = np.asarray(history,dtype=float)
    i,j = np.triu_indices(5,1)
    velocity = np.median((xy[j]-xy[i])/(j-i)[:,None],axis=0)
    return dict(hold=xy[-1],linear=2*xy[-1]-xy[0],
                robust=np.median(xy+np.arange(8,3,-1)[:,None]*velocity,axis=0))


def evaluate(path, labels):
    out = {}
    for t in range(4,21,4):
        estimates = forecast([path[i] for i in range(t-4,t+1)])
        out[t+4] = {m:float(np.linalg.norm(p-labels[t//4+1])) for m,p in estimates.items()}
    return out


def run():
    report = {}
    order = ['local','fast','adaptive']
    for name,(src,start,labels) in CASES.items():
        report[name] = {}
        for variant,frames in streams(src,start):
            row = report[name][variant] = {}
            paths = {}
            for method in order:
                tic = time.process_time()
                paths[method] = (fast(frames,labels[0]) if method=='fast'
                                 else follow(frames,labels[0],method))
                row[method+'_cpu_s'] = time.process_time()-tic
            order.reverse()
            assert paths['fast'].keys()==paths['local'].keys()
            row['matched'] = sum(int(np.array_equal(p,paths['local'][t]))
                                 for t,p in paths['fast'].items() if t>0)
            row['steps'] = len(paths['fast'])-1
            if row['matched']!=row['steps']:
                raise ValueError('Local path changed')
            if variant=='clean':
                paths['ridge'] = follow(frames,labels[0],'ridge')
                row['forecast'] = {m:evaluate(paths[m],labels) for m in ['fast','adaptive','ridge']}
    return report


if __name__ == '__main__':
    tic = time.process_time()
    print(json.dumps(dict(cases=run(),resources=resources(tic)),indent=2,allow_nan=False))
