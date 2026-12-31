"""E19n-p. Supervised ridge baseline, excluding entire clips at evaluation."""
import json
from pathlib import Path
import time

import numpy as np

from nova_ablation18 import resources
from nova_cross18 import foreground
from nova_cross19 import decode
from nova_localize19 import measure, peaks
from nova_recall19 import grid
from nova_texture18 import gray

TEST = {
    'K8': [[106,259],[177,208],[320,208],[425,255]],
    'K24': [[106,257],[177,208],[320,209],[424,256]],
    'K38': [[106,257],[177,208],[320,209],[424,256]],
    'D8': [[161,286],[463,286]],
    'D20': [[162,286],[464,286]],
    'D32': [[162,286],[463,286]],
}
XY = np.mgrid[4:360:8,4:640:8][::-1].reshape(2,-1).T


def features(frame, mask):
    mono = gray(frame).astype(np.float32)
    dx = np.abs(np.diff(mono,axis=1,prepend=mono[:,:1]))
    dy = np.abs(np.diff(mono,axis=0,prepend=mono[:1]))
    maps = np.stack((mono,dx,dy,np.ptp(frame,axis=2),mask))
    # Pool 8x8, then pair adjacent cells symmetrically around each candidate.
    h,w = mask.shape
    cells = maps.reshape(5,h//8,8,w//8,8).mean((2,4))
    padded = np.pad(cells,((0,0),(5,5),(5,5)),mode='edge')
    # A 16-pixel box centred on a cell spans half a cell at each end.
    smooth = (padded[:,:-2]+2*padded[:,1:-1]+padded[:,2:])/4
    smooth = (smooth[:,:,:-2]+2*smooth[:,:,1:-1]+smooth[:,:,2:])/4
    blocks = np.lib.stride_tricks.sliding_window_view(smooth,(9,9),axis=(1,2))
    return blocks[:,:,:,::2,::2].transpose(1,2,0,3,4).reshape((h//8)*(w//8),125)


def heat(points):
    d2 = ((XY[:,None]-points)**2).sum(2).min(1)
    return np.exp(-d2/(2*12**2))


def choose(scores):
    available = scores.astype(float,copy=True)
    out = []
    for _ in range(8):
        point = XY[available.argmax()]
        out.append(point)
        available[((XY-point)**2).sum(1)<48**2] = -np.inf
    return np.array(out)


def stats(x, y):
    w = 1+30*y
    xt = x.T*w
    return w.sum(),xt.sum(1),xt@x,xt@y,w@y


def fit(rows, dim):
    # Sufficient statistics. Centre and scale on weighted training rows only.
    mass,s,gram,cross,total = map(sum,zip(*rows))
    mean = s[:dim]/mass
    bias = total/mass
    cov = gram[:dim,:dim]/mass-np.outer(mean,mean)
    scale = np.sqrt(np.maximum(np.diag(cov),1e-10))
    matrix = cov/np.outer(scale,scale)+.1*np.eye(dim)
    weights = np.linalg.solve(matrix,(cross[:dim]/mass-mean*bias)/scale)/scale
    return weights,bias-mean@weights


def split(keys, source):
    return [k for k in keys if k[0]!=source]


def load_views(targets):
    for source in sorted({k[0] for k in targets}):
        times = sorted(int(k[1:]) for k in targets if k[0]==source)
        frames = dict(decode(source,times+[t-6 for t in times]))
        for t in times:
            mask = foreground(frames[t],frames[t-6])
            yield source+str(t),features(frames[t],mask),peaks(mask,8)


def run():
    data = json.loads(Path('reports/e19j_local_summary.json').read_text())['views']
    training = {k:np.array(v['targets']) for k,v in data.items()}
    testing = {k:np.array(v) for k,v in TEST.items()}
    assert set(k[0] for k in training).isdisjoint(k[0] for k in testing)
    outputs = {}
    samples,shifted,priors,stored = {},{},{},{}
    for k,x,motion in load_views(training):
        y = priors[k] = heat(training[k])
        samples[k] = stats(x,y)
        shifted[k] = stats(x,heat((training[k]+[160,88])%[640,360]))
        stored[k] = x,motion
    refit = fit(samples.values(),125)
    times = {}
    for src in sorted({k[0] for k in training | testing}):
        keys = split(training,src)
        tic = time.process_time()
        models = {'full':fit([samples[k] for k in keys],125),
                  'static':fit([samples[k] for k in keys],100),
                  'shifted':fit([shifted[k] for k in keys],125)}
        times[src] = time.process_time()-tic
        prior = choose(np.mean([priors[k] for k in keys],axis=0))
        if src in ('K','D'):
            rows = load_views({k:v for k,v in testing.items() if k.startswith(src)})
        else:
            models['refit'] = refit
            rows = ((k,*v) for k,v in stored.items() if k.startswith(src))
        for k,x,motion in rows:
            pred = dict(motion=motion,grid=grid(8),prior=prior)
            for name,(w,b) in models.items():
                pred[name] = choose(x[:,:len(w)]@w+b)
            target = training[k] if k in training else testing[k]
            outputs[k] = dict(train=keys, targets=target.tolist(),
                              scores={m:measure(p,target) for m,p in pred.items()})
    return dict(views=outputs, fit_cpu_s=times)


if __name__ == '__main__':
    tic = time.process_time()
    report = run()
    print(json.dumps(dict(**report,resources=resources(tic)),indent=2,allow_nan=False))
