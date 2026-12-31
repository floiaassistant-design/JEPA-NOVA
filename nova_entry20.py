"""E20v. Offline normal-time entry snippets with different source frames."""
import json
from pathlib import Path
import time

from nova_ablation18 import resources
from nova_return20 import CASES, decode, inward, match, patch, transfer


def events(trace):
    first = directed = previous = None
    for t,point in trace.items():
        if first is None and point is not None:
            first = t
        if directed is None and inward(previous,point):
            directed = t
        previous = point
    return dict(first=first, inward=directed, trace=trace)


def run():
    base = json.loads(Path('reports/e20i_local_summary.json').read_text())['cases']
    exits = json.loads(Path('reports/e20n_local_summary.json').read_text())['cases']
    cases = {k:(k,CASES[k]) for k in ('L','F')}
    cases.update({k:(src,c) for k,src,c in transfer() if k=='cauliflower'})
    output = {}
    for key,(src,case) in cases.items():
        start,anchor = case[0],case[-1][0]
        motion = exits[key]['real']
        side = motion['side']
        if side not in (0,1):
            raise ValueError('Horizontal entrance required')
        tangent = base[key]['trace'][motion['trigger']-start-1][2]
        initial, = decode(src,[start])
        template = patch(initial[1],anchor,24,4)
        clips = {'target':range(55 if key=='cauliflower' else 1,start)}
        if src == 'F':
            clips.update(broccoli=range(15,25),orange=range(78,88))
        output[key] = {}
        for label,ids in clips.items():
            if start in ids:
                raise ValueError('Overlapping anchor')
            trace = {t:match(rgb[:,::-1],template,side,tangent) for t,rgb in decode(src,ids)}
            output[key][label] = events(trace)
    return output


if __name__ == '__main__':
    tic = time.process_time()
    print(json.dumps(dict(cases=run(),resources=resources(tic)),allow_nan=False))
