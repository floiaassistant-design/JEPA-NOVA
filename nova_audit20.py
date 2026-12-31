"""E20o. Timing and post-confirmation holds for the six E20n exits."""
import json
from pathlib import Path
import time

from nova_ablation18 import resources
from nova_context20 import RESERVED
from nova_range20 import CASES, transfer


def audit(real, last, first, visible):
    if real['moves'][0] <= 0:
        raise ValueError('This audit requires a confirmed forecast')
    due = real['due']
    cut = real['trigger'] + 1
    return dict(confirmation=cut, due=due, absent_from=first, offset=due-first,
                transition_frames=first-last-1, transition_alerts=max(0, first-max(last+1,due)),
                late_stop_alerts=max(0, cut+13-max(cut+1,due)) if visible else None)


def run():
    data = json.loads(Path('reports/e20n_local_summary.json').read_text())['cases']
    cases = {**CASES, **RESERVED, **{k:c for k,_,c in transfer()}}
    # Manual visibility at confirmation, including partial objects. Bottle gone at 35.
    visible = dict(L=True, F=True, R=False, C=True, cauliflower=True, U=True)
    return {k: audit(c['real'], *cases[k][1:3], visible[k]) for k,c in data.items()}


if __name__ == '__main__':
    tic = time.process_time()
    print(json.dumps(dict(cases=run(), resources=resources(tic)), indent=2))
