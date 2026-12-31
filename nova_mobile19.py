"""E19t. Evaluate a single-view initialization on other moving subjects."""
import json
import time

import numpy as np

from nova_ablation18 import resources
from nova_propose19 import choose, fit, heat, load_views, measure, stats
from nova_recall19 import grid
from nova_union19 import complete

TRACKS = {
    'A': [(310,280),(281,256),(261,234),(246,214),(225,200),(205,187),(196,179)],
    'B': [(354,178),(370,137),(382,118),(389,118),(387,118),(383,118),(382,118)]
}


def run():
    output = {}
    for src, track in TRACKS.items():
        labels = {src+str(t):np.array([p]) for t,p in zip(range(7,32,4),track)}
        views = load_views(labels)
        key,x,_ = next(views)
        assert key==src+'7'
        anchor = labels[key]
        w,b = fit([stats(x,heat(anchor))],125)
        for k,frame,motion in views:
            local = choose(frame@w+b)
            pools = dict(hold=anchor,top=local[:1],local=local,union=complete(anchor,local),
                         grid=complete(anchor,grid(8)),motion=complete(anchor,motion))
            output[k] = {m:measure(p,labels[k]) for m,p in pools.items()}
    return output


if __name__ == '__main__':
    tic = time.process_time()
    print(json.dumps(dict(views=run(),resources=resources(tic)),indent=2,allow_nan=False))
