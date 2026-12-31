"""E19j-m. Candidate recall on eight old and three held-out views."""
import json
from pathlib import Path
import time

import numpy as np

from nova_ablation18 import resources
from nova_cross18 import foreground, regions
from nova_cross19 import decode
from nova_recall19 import coverage, grid
from nova_texture18 import gray

NEW = {'W8': [[127,271],[300,257],[455,292]],
       'W20': [[105,271],[296,249],[488,293]],
       'W32': [[102,270],[292,250],[483,296]]}


def shift(image, dx, dy):
    """Positive dx moves the old content right, dy down."""
    h,w = image.shape[:2]
    aligned = np.zeros_like(image)
    valid = np.zeros((h,w),bool)
    ys = slice(max(dy,0),min(h,h+dy))
    xs = slice(max(dx,0),min(w,w+dx))
    aligned[ys,xs] = image[ys.start-dy:ys.stop-dy,xs.start-dx:xs.stop-dx]
    valid[ys,xs] = True
    return aligned,valid


def loss(old, new, dx, dy, offset=0):
    h,w = old.shape
    x = y = 12+offset
    a = old[y-dy:h-12-dy:8,x-dx:w-12-dx:8]
    b = new[y:h-12:8,x:w-12:8]
    return np.minimum(abs(a-b),25).mean()


def translation(old, new):
    # Signed inputs prevent uint8 wraparound.
    a,b = old.astype(np.int16),new.astype(np.int16)
    _,_,dx,dy = min((loss(a,b,i,j), i*i+j*j, i,j)
                    for i in range(-12,13) for j in range(-12,13))
    return dx,dy


def boxes(mask):
    """Inclusive bounds of E18f regions plus active pixel count."""
    cols = mask.sum(0)>=20
    limits = np.flatnonzero(np.diff(np.r_[False,cols,False]))
    rows = []
    for l,r in limits.reshape(-1,2):
        if r-l < 24:
            continue
        mass = mask[:,l:r].sum(1)
        active = np.flatnonzero(mass>=10)
        if active.size:
            y,z = active[0],active[-1]
            rows.append((l,y,r-1,z,mass[y:z+1].sum()))
    return np.array(rows,dtype=int).reshape(-1,5)


def peaks(mask, budget):
    h,w = mask.shape
    integral = np.pad(mask,((1,0),(1,0))).cumsum(0,dtype=np.int32).cumsum(1,dtype=np.int32)
    y,x = np.mgrid[24:h-23:8,24:w-23:8]
    mass = (integral[y+24,x+24]+integral[y-24,x-24]
            -integral[y-24,x+24]-integral[y+24,x-24])
    points = []
    for _ in range(budget):
        i = mass.argmax()
        if mass.flat[i] == 0:
            break
        a,b = x.flat[i],y.flat[i]
        points.append((a,b))
        mass[(x-a)**2+(y-b)**2 < 48**2] = 0
    return np.array(points,dtype=int).reshape(-1,2)


def rank(mask):
    rect = boxes(mask)
    cent = (rect[:,:2]+rect[:,2:4])//2
    np.testing.assert_array_equal(cent,regions(mask))
    return cent[np.argsort(-rect[:,4],kind='stable')]


def geometry(mask, targets):
    rect = boxes(mask)
    lo,hi = rect[:,:2],rect[:,2:4]
    inside = ((targets[:,None]>=lo)&(targets[:,None]<=hi)).all(axis=2)
    # Distance zero iff the target is inside. Each rectangle can serve once.
    edges = (~inside).T.astype(int)
    return dict(bounds=rect.tolist(), inside=int(inside.any(axis=1).sum()),
                distinct=coverage(np.zeros(len(targets))[:,None],
                                  [e[:,None] for e in edges],0),
                area=float(np.prod(hi-lo+1,axis=1).sum()/mask.size),
                active=[float(mask[y-24:y+24,x-24:x+24].mean()) for x,y in targets],
                free_y=coverage(targets[:,:1],regions(mask)[:,:1],12),
                free_x=coverage(targets[:,1:],regions(mask)[:,1:],12))


def measure(points,targets):
    return dict(xy=points.tolist(), hits={r:coverage(targets,points,r) for r in (8,12,16,24)})


def evaluate(old,new,targets):
    a,b = gray(old).astype(np.int16),gray(new).astype(np.int16)
    dx,dy = translation(a,b)
    adjusted,valid = shift(old,dx,dy)
    raw = foreground(new,old)
    aligned = foreground(new,adjusted)&valid
    check = [translation(a,shift(a,i,j)[0]) for i,j in [(5,-3),(-8,6)]]
    camera = dict(xy=[dx,dy], synthetic=check,
                  validation=[float(loss(a,b,i,j,4)) for i,j in [(0,0),(dx,dy)]],
                  activity=[float(m[valid].mean()) for m in (raw,aligned)])
    baseline,registered = rank(raw),rank(aligned)
    n = len(baseline)
    k = min(n,len(registered))
    methods = dict(raw=baseline, aligned=registered, raw_equal=baseline[:k],
                   aligned_equal=registered[:k], grid=grid(n), grid8=grid(8))
    for name,m in [('peaks',raw),('registered',aligned)]:
        points = peaks(m,max(8,n))
        methods[name] = points[:n]
        methods[name+'8'] = points[:8]
    return dict(camera=camera, geometry=geometry(raw,targets),targets=targets.tolist(),
                proposals={key:measure(p,targets) for key,p in methods.items()})


def run():
    old = json.loads(Path('reports/e19i_local_summary.json').read_text())['views']
    targets = {k:v['targets'] for k,v in old.items()} | NEW
    output = {}
    for source in sorted({s[0] for s in targets}):
        times = sorted(int(s[1:]) for s in targets if s[0]==source)
        frames = dict(decode(source,times+[t-6 for t in times]))
        for t in times:
            key = source+str(t)
            row = evaluate(frames[t-6],frames[t],np.array(targets[key]))
            if key in old:
                assert sorted(row['proposals']['raw']['xy'])==sorted(old[key]['xy'])
            output[key] = row
    return output


if __name__ == '__main__':
    tic = time.process_time()
    print(json.dumps(dict(views=run(),resources=resources(tic)),indent=2,allow_nan=False))
