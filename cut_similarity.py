"""E1v-j. Diagnostic on previously examined clips, no fitted parameters."""
import argparse
import json
from pathlib import Path
import time

import torch
from torch.nn import functional as F

from cut_history import LABELS, NEW, START, decode, detectors


def similarity(frames, mask, radius):
    if not mask.any():
        return mask.clone()
    x, y = frames[:-1][mask], frames[1:][mask]
    h, w = x.shape[-2:]

    def centered(t):
        v = t.flatten(1)
        return F.normalize(v-v.mean(1, keepdim=True), dim=1)

    r = radius
    template = centered(y[..., r:h-r, r:w-r])
    best = template.new_full((len(template),), -1.)
    for i in range(2*r+1):
        for j in range(2*r+1):
            patch = centered(x[..., i:i+h-2*r, j:j+w-2*r])
            best = torch.maximum(best, (patch*template).sum(1))
    out = mask.clone()
    out[mask] = best < .5
    return out


def measure(frames):
    begin = time.process_time()
    candidates = detectors(frames, spatial=True)["hybrid"]
    out = dict(cpu=time.process_time()-begin, transitions=len(candidates))
    for name, radius in (("centered", 0), ("shifted", 2)):
        begin = time.process_time()
        flags = similarity(frames, candidates, radius)
        out[name] = dict(cpu=time.process_time()-begin, indices=(flags.nonzero().flatten()+1).tolist())
    return out


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("directory", type=Path)
    args = parser.parse_args()
    torch.set_num_threads(1)
    results, sources = {}, {}
    for key in (*LABELS, "testvideo.mp4", *NEW):
        frames, sources[key] = decode(args.directory / key)
        frames = F.interpolate(frames, (24, 32), mode="bilinear", align_corners=False)
        if key == "goldeneye.mp4":
            results["second"] = measure(frames[850:START])
            frames = frames[START:1680]
        results[key] = measure(frames)
        if key in NEW:
            results[key+"@4"] = measure(frames[::4])
    print(json.dumps(dict(torch=str(torch.__version__), sources=sources, results=results), indent=2))
