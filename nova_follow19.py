"""E19h: fixed local templates, no access to the return labels during tracking."""
import json
import time

import numpy as np

from nova_ablation18 import resources
from nova_cross19 import EPISODES, decode, errors
from nova_real18 import LocalTrack
from nova_search19 import STORE
from nova_texture18 import gray


def feature(rgb, points, mode):
    offset = np.arange(-20,24,8)
    x = points[:,0,None,None]+offset[None,None,:]
    y = points[:,1,None,None]+offset[None,:,None]
    patches = rgb[y,x]
    if mode == 'median':
        return np.median(patches,axis=(1,2))
    if mode == 'grid':
        return patches.reshape(len(points),108).astype(float)
    raise ValueError(mode)


class ColorTrack:
    def __init__(self, rgb, point, mode):
        self.xy = np.array(point,dtype=int)
        self.mode = mode
        self.model = feature(rgb,self.xy[None],mode)[0]

    def step(self, rgb):
        x,y = self.xy
        h,w = rgb.shape[:2]
        xs = np.arange(max(24,x-20),min(w-24,x+20)+1,2)
        ys = np.arange(max(24,y-20),min(h-24,y+20)+1,2)
        candidates = np.stack(np.meshgrid(xs,ys),axis=-1).reshape(-1,2)
        delta = feature(rgb,candidates,self.mode)-self.model
        cost = np.mean(delta**2,axis=1)
        movement = np.sum((candidates-self.xy)**2,axis=1)
        self.xy = candidates[np.where(cost==cost.min(),movement,np.inf).argmin()]
        return self.xy


def replay(episode):
    source,(a,b,c,d),left,right = episode
    truth = np.stack([left,right],axis=1)
    saved = {}
    for t,frame in decode(source,range(a,c+1)):
        mono = gray(frame)
        if t==a:
            tracks = {key:[LocalTrack(mono,p) if key=='fixed' else ColorTrack(frame,p,key)
                           for p in truth[0]] for key in ('fixed','median','grid')}
            continue
        for key,pair in tracks.items():
            points = np.stack([track.step(mono if key=='fixed' else frame) for track in pair])
            if t in (b,c-6,c):
                saved[key,t] = points
    out = {}
    for key in tracks:
        end = saved[key,c]
        speed = (end-saved[key,c-6])/6
        out[key] = dict(start=errors(saved[key,b],truth[1]),end=errors(end,truth[2]),
                        last_xy=end.tolist(),hold=errors(end,truth[3]),
                        velocity=errors(end+(d-c)*speed,truth[3]),
                        collision=bool(np.linalg.norm(end[0]-end[1])<24))
    return out


if __name__ == '__main__':
    tic = time.process_time()
    episodes = {k:replay(v) for k,v in (EPISODES | STORE).items()}
    print(json.dumps(dict(episodes=episodes,resources=resources(tic)),indent=2,allow_nan=False))
