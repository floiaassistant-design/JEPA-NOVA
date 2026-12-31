"""E20w. Test an inward jump against a stationary block."""
import json
from pathlib import Path
import time

import numpy as np

from nova_ablation18 import resources
from nova_return20 import CASES, RESERVED, count, decode, inward, patch, replay, transfer


def coordinate(point, side):
    d,t = point
    return ((d,t),(640-d,t),(t,d),(t,360-d))[side]


def costs(before, after, prev, point, side):
    old = coordinate(prev,side)
    block = patch(before,old,24,4)
    return [float(np.abs(block-patch(after,xy,24,4)).mean())
            for xy in (old,coordinate(point,side))]


def check(source, side, points, mirror=False):
    pairs = [(i,j) for i in points for j in (i+1,i-1)
             if j in points and inward(points[i],points[j])]
    if not pairs:
        return {}
    frames = {i:rgb[:,::-1] if mirror else rgb
              for i,rgb in decode(source,{t for pair in pairs for t in pair})}
    return {(i,j):costs(frames[i],frames[j],points[i],points[j],side) for i,j in pairs}


def run():
    def read(letter):
        return json.loads(Path(f'reports/e20{letter}_local_summary.json').read_text())['cases']

    border,motion,returns,entries = map(read,'pnsv')
    cases = [(k,k,c) for k,c in CASES.items()] + list(transfer())
    cases.extend((k,k,c) for k,c in RESERVED.items())
    output = {}
    for key,src,(start,last,first,end,_,_) in cases:
        if first is None:
            continue
        event = motion[key]['real']
        side,due = event['side'],event['due']
        data = returns[key]
        points = {int(i):p for i,p in data['matches'].items()}
        trace = {t:(joint,points.get(t)) for t,a,b,joint in border[key]['trace']}
        errors = check(src,side,points)
        valid = {pair:b<a for pair,(a,b) in errors.items()}

        def play(ids):
            return replay(ids,start,due,trace,valid)

        ids = list(range(start,end+1))
        back = play(ids+list(range(end-1,start-1,-1)))
        out = dict(missing=count(play(ids)[first-start:]),
                   back_visible=count(back[-(last-start+1):]),
                   errors=[[i,j,*v] for (i,j),v in errors.items()])
        cut = event['trigger']+1
        if cut < first:
            for mode in ('freeze','reverse'):
                tail = [cut if mode=='freeze' else max(start,cut-j) for j in range(1,13)]
                out[mode] = count(play(list(range(start,cut+1))+tail)[-12:])
        if key=='F':
            out['extension'] = count(play(list(range(start,81)))[end-start+1:])
        for label,clip in entries.get(key,{}).items():
            matches = {int(t):p for t,p in clip['trace'].items()}
            tests = [[i,j,*v] for (i,j),v in check(src,side,matches,True).items() if j>i]
            out[label] = dict(tests=tests,trigger=next((j for i,j,a,b in tests if b<a),None))
        output[key] = out
    return output


if __name__ == '__main__':
    tic = time.process_time()
    print(json.dumps(dict(cases=run(),resources=resources(tic)),allow_nan=False))
