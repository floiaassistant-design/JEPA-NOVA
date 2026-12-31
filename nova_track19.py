"""E19u-x. Single-point initialization. All coordinates xy, times relative."""
import json
from pathlib import Path
import time

import numpy as np

from nova_ablation18 import resources
from nova_cross18 import foreground
from nova_cross19 import decode
from nova_mobile19 import TRACKS
from nova_propose19 import XY, features, fit, heat, stats
from nova_real18 import LocalTrack, unit
from nova_texture18 import gray

CASES = {k:(k,7,v) for k,v in TRACKS.items()} | {
    'vest': ('P',10,[(136,188),(135,181),(128,180),(126,179),(124,173),(122,171),(123,170)]),
    'bag': ('P',10,[(234,179),(236,176),(234,175),(238,171),(239,167),(241,164),(241,162)]),
    'car': ('V',8,[(169,242),(175,209),(177,177),(174,153),(156,127),(134,111),(104,99)])
}
METHODS = ('hold','fixed','adaptive','grid_fixed','grid_adaptive','ridge','local')


def neighborhood(center):
    return np.flatnonzero((abs(XY-center)<=20).all(axis=1))


def nearest_max(values, points, center):
    distance = ((points-center)**2).sum(1)
    return points[np.where(values==values.max(),distance,np.inf).argmin()]


def templates(mono, points):
    offsets = np.arange(-24,24,4)
    y = (points[:,1,None,None]+offsets[None,:,None]).clip(0,mono.shape[0]-1)
    x = (points[:,0,None,None]+offsets[None,None,:]).clip(0,mono.shape[1]-1)
    return unit(mono[y,x].reshape(len(points),144))


class GridTrack:
    def __init__(self, mono, start, alpha):
        self.xy = start
        self.model = templates(mono,start[None])[0]
        self.alpha = alpha

    def step(self, mono):
        points = XY[neighborhood(self.xy)]
        vectors = templates(mono,points)
        self.xy = nearest_max(vectors@self.model,points,self.xy)
        if self.alpha:
            new = templates(mono,self.xy[None])[0]
            self.model = unit((1-self.alpha)*self.model+self.alpha*new)
        return self.xy


def signal(frames, t):
    lag = max(k for k in frames if k<=t-6)
    return features(frames[t],foreground(frames[t],frames[lag]))


def follow(frames, start, method):
    """The input is the available stream and one point, never the scored labels."""
    xy = np.asarray(start)
    path = {0:xy}
    if method in ('ridge','local'):
        w,b = fit([stats(signal(frames,0),heat(xy[None]))],125)
    elif method!='hold':
        cls = GridTrack if method.startswith('grid') else LocalTrack
        tracker = cls(gray(frames[0]),xy,.25 if method.endswith('adaptive') else 0)
    for t in sorted(k for k in frames if k>0):
        if method=='ridge':
            xy = XY[np.argmax(signal(frames,t)@w+b)]
        elif method=='local':
            ids = neighborhood(xy)
            xy = nearest_max(signal(frames,t)[ids]@w+b,XY[ids],xy)
        elif method!='hold':
            xy = tracker.step(gray(frames[t]))
        path[t] = xy
    return path


def score(path, labels):
    stamps = [i for i in range(4,25,4) if i in path]
    xy = np.stack([path[i] for i in stamps])
    target = np.array([labels[i//4] for i in stamps])
    errors = np.linalg.norm(xy-target,axis=1)
    future = {}
    for t in stamps:
        if t==24 or t-4 not in path:
            continue
        truth = labels[t//4+1]
        future[t+4] = {key:float(np.linalg.norm(p-truth))
                       for key,p in [('hold',path[t]),('velocity',2*path[t]-path[t-4])]}
    return dict(times=stamps,xy=xy.tolist(),errors=errors.tolist(),
                hits={r:int((errors<=r).sum()) for r in (8,12,16,24)},future=future)


def streams(src, start):
    clean = {t-start:frame for t,frame in decode(src,range(start-6,start+25))}
    yield 'clean',clean
    yield 'gap',{t:f for t,f in clean.items() if not 9<=t<=15}
    panel = dict(clean)
    donor = 'A' if src=='V' else 'V'
    for i,frame in decode(donor,range(1,25)):
        panel[i] = clean[i].copy()
        panel[i][:,432:] = frame[:,:208]
    yield 'panel',panel


def run():
    replay = json.loads(Path('reports/e19t_local_summary.json').read_text())['views']
    cases = {}
    for key,(src,start,labels) in CASES.items():
        case = cases[key] = {}
        for variant,frames in streams(src,start):
            results = case[variant] = {}
            for method in METHODS:
                tic = time.process_time()
                path = follow(frames,labels[0],method)
                cpu = time.process_time()-tic
                row = results[method] = score(path,labels)
                row['cpu_s'] = cpu
                if variant=='panel':
                    row['changed'] = sum(a!=b for a,b in zip(row['xy'],case['clean'][method]['xy']))
            if variant=='clean' and key in TRACKS:
                assert results['ridge']['xy']==[replay[key+str(start+i)]['top']['xy'][0]
                                                for i in range(4,25,4)]
    return cases


if __name__ == '__main__':
    tic = time.process_time()
    print(json.dumps(dict(cases=run(),resources=resources(tic)),indent=2,allow_nan=False))
