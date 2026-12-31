"""E19a-d. Natural changes in horizontal order. xy, zero-based frames."""
from collections import Counter
import hashlib
import json
from pathlib import Path
import subprocess
import time

import numpy as np

from nova_ablation18 import count, resources
from nova_cross18 import foreground, regions
from nova_orientation18 import d4_scores, decision
from nova_polar18 import circular_scores, polar
from nova_real18 import LocalTrack
from nova_texture18 import gray
from nova_visual import mirror_scores, motion_choice

SOURCES = {
    'M': ('head-pose-face-detection-male.gif',
          '0484de9f8f4eac5ada77313629a6cd258da4d065ade887a0633029b7ccb0ff89'),
    'U': ('people-detection.gif',
          'fa63d51a370464652cb902f73de8940292c8b4561c595b92fe252ad23be0f1d9'),
    'J': ('head-pose-face-detection-female.gif',
          '67646830ba9551b958f8a6ed4c83c32f5232e444bfba0f4c94386ee076b5d722'),
    'L': ('bolt-multi-size-detection.gif',
          'dc3e3da2afbecb50ef0e221051fb41d523fa989b9052c214df3d5c801dee2e0a'),
    'F': ('fruit-and-vegetable-detection.gif',
          'e4cd631701146c47a012edf4376a8e9911fec1978b928cc9693ec77ad9ab7a18'),
    'R': ('bottle-detection.gif',
          'd003be4816d05126098fbbb0a1c310d4e097c31de0bd09a0a03bd245ad8dab18'),
    'C': ('car-detection.gif',
          'a3e66f56569cd1ccf772e87052643c6fa034d3a039b416142fffa3c57ed65489'),
    'V': ('person-bicycle-car-detection.gif',
          'be7f06d3b268fa3d0906f52faef80d14a4788da7a6825197667f474e26caf246'),
    'A': ('worker-zone-detection.gif',
          '258a1df000dfdb488f2992ecc02ed262e7ecf03f638c3f5d1736b26718783447'),
    'B': ('one-by-one-person-detection.gif',
          '3a7e6c2a0b77c36ed3c16f16d8f1eca4c794a419348b47ee5387f2d068a59ae1'),
    'K': ('classroom.gif',
          '9efb6cab2f7392aa3bd15320313db691cfc97270a37cd2b48791f3b032b69da8'),
    'D': ('head-pose-face-detection-female-and-male.gif',
          'f51c743e43848014811ad5f3daddc417754cdeb55a16d46002e0d2ccd4541b0f'),
    'W': ('face-demographics-walking-and-pause.gif',
          '6483ce22b1228ecc48f89b591cb99c09ba24e1468bdda5fbfebaae9bcca59dc8'),
    'S': ('store-aisle-detection.gif',
          '8f29af471b7df06c4eda38b72c22a86ee4779dfeff91c750b4f8087441ddb4d3'),
    'P': ('palace.mp4', '4bbe5bf11fe8967b28a900fd2add4949aba89b62076eaa03d0c55cdf7dd41397'),
    'H': ('face-demographics-walking.gif',
          'd85689169bdf1735b75c31b5cdf985f25a3fa92a6448e25f529f655002f22b3c')
}
BROWN = [(423,195), (428,195), (431,192), (431,192)]
GREY = [(508,198), (475,198), (343,196), (315,185)]
EPISODES = {
    'C1': ('P', (234,240,264,270), BROWN, GREY),
    'C2': ('P', (282,288,312,318), [(430,193),(431,194),(438,195),(438,196)],
           [(592,244),(553,244),(302,243),(251,242)]),
    'T1': ('P', (234,240,264,270), [(79,224),(87,222),(119,204),(126,200)], GREY),
    'T2': ('H', (2,8,26,32), [(359,222),(337,227),(271,244),(249,248)],
           [(436,207),(423,209),(402,230),(394,232)])
}
DIRECTIONS = np.array([[8,0],[-8,0],[0,8],[0,-8]])


def decode(source, indices):
    name, digest = SOURCES[source]
    if hashlib.sha256(Path(name).read_bytes()).hexdigest() != digest:
        raise ValueError('Unexpected media')
    ids = sorted(set(indices))
    selection = '+'.join(rf'eq(n\,{i})' for i in ids)
    cmd = ['ffmpeg', '-v', 'error', '-threads', '1', '-i', name, '-an',
           '-vf', 'select='+selection+',scale=640:360', '-fps_mode', 'passthrough',
           '-pix_fmt', 'rgb24', '-f', 'rawvideo', '-']
    with subprocess.Popen(cmd, stdout=subprocess.PIPE) as proc:
        for i in ids:
            yield i, np.frombuffer(proc.stdout.read(640*360*3), np.uint8).reshape(360,640,3)
        if proc.wait():
            raise RuntimeError(name)


def descriptors(rgb, points):
    patches = np.stack([rgb[y-24:y+24,x-24:x+24] for x,y in points])
    if patches.shape != (2,48,48,3):
        raise ValueError('Incomplete garment patch')
    colors = np.median(patches, axis=(1,2))
    mono = gray(patches)
    grid = mono.reshape(2,6,8,6,8).mean((2,4))
    grid -= grid.mean((1,2), keepdims=True)
    grid /= np.maximum(np.linalg.norm(grid, axis=(1,2), keepdims=True), 1e-12)
    both = np.hstack(mono)
    rings = polar(both, np.ones_like(both, bool), np.array([[24,24],[72,24]]))
    return grid, rings, colors


def associate(first, last, start, end):
    """Points already in horizontal order. No reference labels."""
    a, p, c = descriptors(first, start)
    b, q, d = descriptors(last, end)
    scores = {'mirror': mirror_scores(a,b), 'd4': d4_scores(a,b),
              'polar': circular_scores(p,q)}
    costs = [float(np.linalg.norm(c-v,axis=1).sum()) for v in (d,d[::-1])]
    choices = dict(order=0, position=motion_choice(start,end), color=int(costs[1] < costs[0]))
    for key, values in scores.items():
        choices[key] = decision(values)
        choices[key+'_forced'] = int(values.argmax())
    return dict(choices=choices, scores={k:v.tolist() for k,v in scores.items()}, color_cost=costs)


def compare(rgb, times, points):
    a,b,c,_ = times
    init, start, end, _ = points
    expected = int(end[0,0] > end[1,0])
    ordered = end[np.argsort(end[:,0])]
    row = associate(rgb[b], rgb[c], start, ordered)
    row['choices']['velocity'] = motion_choice(start+(start-init)*(c-b)/(b-a), ordered)
    return dict(expected=expected, **row)


def jitter(rgb, times, truth, seed):
    rng = np.random.default_rng(seed)
    row = {}
    for _ in range(12):
        points = truth.copy()
        points[1:3] += DIRECTIONS[rng.integers(0,4,(2,2))]
        result = compare(rgb,times,points)
        count(row,result['choices'],result['expected'])
    return row


def errors(points, target):
    return np.linalg.norm(points-target,axis=1).tolist()


def automatic(rgb, times, truth):
    _, b, c, _ = times
    result = {}
    found = []
    for t, target in zip((b,c),truth[1:3]):
        xy = regions(foreground(rgb[t],rgb[t-6]))
        found.append(xy)
        distances = errors(xy,target[np.argsort(target[:,0])]) if len(xy)==2 else None
        result[t] = dict(xy=xy.tolist(), distances=distances,
                         hit=distances is not None and max(distances)<=12)
    accepted = all(v['hit'] for v in result.values())
    return dict(views=result, valid=accepted,
                association=associate(rgb[b],rgb[c],*found) if accepted else None)


def follow(mono, times, init, alpha):
    a,b,c,_ = times
    tracks = [LocalTrack(mono[a],p,alpha) for p in init]
    saved = {}
    for t in range(a+1,c+1):
        xy = np.stack([track.step(mono[t]) for track in tracks])
        if t in (b,c-6,c):
            saved[t] = xy
    return saved[b], saved[c], 2*saved[c]-saved[c-6]


def tracking(mono, times, truth):
    a,b,c,d = times
    init, start, end, future = truth
    out = {}
    for key, alpha in [('fixed',0),('adaptive',.25)]:
        before, after, pred = follow(mono,times,init,alpha)
        out[key] = dict(start=errors(before,start), end=errors(after,end),
                        hold=errors(after,future), velocity=errors(pred,future),
                        last_xy=after.tolist())
    out['manual'] = dict(hold=errors(end,future),
                         velocity=errors(end+(end-start)*(d-c)/(c-b),future))
    return out


def run(episodes=EPISODES, extra=None):
    output = {}
    for source in sorted({v[0] for v in episodes.values()}):
        selected = {k:v for k,v in episodes.items() if v[0]==source}
        indices = {t for _,(a,b,c,d),_,_ in selected.values() for t in range(a,c+1)}
        keep = {t for _,(_,b,c,_),_,_ in selected.values() for t in (b-6,b,c-6,c)}
        rgb, mono = {}, {}
        for t, frame in decode(source, indices):
            mono[t] = gray(frame)
            if t in keep:
                rgb[t] = frame
        for key, (_,times,left,right) in selected.items():
            truth = np.stack([left,right],axis=1)
            output[key] = dict(manual=compare(rgb,times,truth),
                               jitter={s:jitter(rgb,times,truth,s) for s in range(1901,1906)},
                               automatic=automatic(rgb,times,truth),
                               tracking=tracking(mono,times,truth))
            if extra is not None:
                output[key].update(extra(rgb,times,truth))
    return output


if __name__ == '__main__':
    tic = time.process_time()
    print(json.dumps(dict(episodes=run(),resources=resources(tic)),indent=2,allow_nan=False))
