"""E20x-z. Run from repository root with the documented bedroom JPEG subset."""
import hashlib
import json
from pathlib import Path
import subprocess
import time

import numpy as np

from nova_ablation18 import resources
from nova_border20 import CASES, decode, transfer, RESERVED
from nova_live20 import LiveExit, ReturnSearch
from nova_range20 import AbsoluteTrack
from nova_return20 import patch

DIGEST = '83257572000325e830f768414d9b62334777a720d711afbbb669a499a8f0095f'
ANCHOR = (63,217)
EARLY = {116:(55,200),118:(49,196),120:(39,199),122:(31,210),124:(22,236)}
LATE = {164:((21,108),(96,121)),165:((23,116),(97,131)),166:((25,129),(96,144)),
        167:((29,142),(97,158)),168:((31,154),(97,171)),169:((32,165),(97,181))}
PERIODS = dict(visible=(115,125), leaving=(126,133), gone=(134,150),
               entering=(151,163), back=(164,169))


def bedroom(root=Path('bedroom')):
    digest = hashlib.sha256()
    for i in range(114,170):
        digest.update((root/f'{i:05d}.jpg').read_bytes())
    if digest.hexdigest() != DIGEST:
        raise ValueError('Unexpected JPEG sequence')
    cmd = ['ffmpeg','-v','error','-threads','1','-start_number','114','-i',
           str(root/'%05d.jpg'),'-vf','scale=640:360','-frames:v','56',
           '-pix_fmt','rgb24','-f','rawvideo','-']
    with subprocess.Popen(cmd,stdout=subprocess.PIPE) as proc:
        for i in range(114,170):
            yield i,np.frombuffer(proc.stdout.read(640*360*3),np.uint8).reshape(360,640,3)
        if proc.wait():
            raise RuntimeError('Decode failed')


def distance(p,q):
    return float(np.linalg.norm(np.subtract(p,q)))


def location(p,t):
    if p is None:
        return None
    if t in LATE:
        return [distance(p,q) for q in LATE[t]]
    if t in EARLY:
        return [distance(p,EARLY[t])]
    return None


def hits(search):
    return {k:dict(t=t,xy=p,distances=location(p,t)) for k,(t,p) in search.hits.items()}


def appearance(template, rgb, points):
    samples = [patch(rgb,(max(24,x),y),24,4) for x,y in points]
    return dict(rgb=[float(np.abs(template-p).mean()) for p in samples],
                color=[float(np.abs(template.mean((0,1))-p.mean((0,1))).mean())
                       for p in samples])


def natural():
    stream = bedroom()
    start,initial = next(stream)
    model = LiveExit(start,initial,ANCHOR)
    forced = AbsoluteTrack(initial,ANCHOR,4)
    reference = patch(initial,ANCHOR,24,4)
    probes = {y:ReturnSearch(initial,ANCHOR,0,y) for y in (236,108)}
    trace, scores = {}, {}
    cpu = 0.
    for t,rgb in stream:
        tic = time.process_time()
        flags,xy = model.step(t,rgb)
        cpu += time.process_time()-tic
        p = forced.step(rgb)[0]
        row = dict(flags=flags, candidate=xy, forced=p)
        if t in EARLY or t in LATE:
            row.update(hold_px=location(ANCHOR,t),forced_px=location(p,t))
        if t >= 134:
            row['probes'] = {y:s.step(t,rgb) for y,s in probes.items()}
        if t in LATE:
            scores[t] = appearance(reference,rgb,LATE[t])
        trace[t] = row
    flags = {k:{name:sum(trace[t]['flags'][name] for t in range(a,b+1))
                for name in flags} for k,(a,b) in PERIODS.items()}
    return dict(event=model.forecast.event, confirmed=model.forecast.confirmed,
                alerts=flags, hits=hits(model), diagnostic={y:hits(s) for y,s in probes.items()},
                correct_candidates={y:sum(location(trace[t]['probes'][y],t)[0] <= 12
                                           for t in LATE if trace[t]['probes'][y] is not None)
                                    for y in probes},
                appearance=scores,trace=trace),cpu


def regression():
    expected = json.loads(Path('reports/e20w_local_summary.json').read_text())['cases']
    cases = [(k,k,c) for k,c in CASES.items()] + list(transfer())
    cases.extend((k,k,c) for k,c in RESERVED.items())
    out = {}
    for key,src,(start,_,first,end,_,path) in cases:
        if first is None:
            continue
        stream = decode(src,range(start,end+1))
        model = LiveExit(start,next(stream)[1],path[0])
        total = 0
        for t,rgb in stream:
            flags,_ = model.step(t,rgb)
            if t >= first:
                total += flags['verified']
        baseline = expected[key]['missing']
        if total != baseline['inward'] or ('verified' in model.hits) != baseline['triggered']:
            raise ValueError('E20w mismatch on '+key)
        out[key] = total
    return out


if __name__ == '__main__':
    tic = time.process_time()
    data,cpu = natural()
    print(json.dumps(dict(scene=data,regression=regression(),live_step_cpu_s=cpu,
                          resources=resources(tic)),allow_nan=False))
