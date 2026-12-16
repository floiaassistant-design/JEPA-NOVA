"""E8b: gain-invariant audio changes and causal visual motion summaries."""
import argparse
import json
from pathlib import Path
import platform
import statistics
import time

import torch
from torch.nn import functional as F

from crossmodal_forecast import HORIZONS, examples, fit, predict, metrics
from filmed import decode
from sound_motion import audio_history


def relative_audio(a):
    now, past, older = a.split(5, dim=1)
    return torch.cat((now-past, past-older), 1)


def audio_extra(a):
    d = relative_audio(a).abs()
    return torch.cat((d, d[:, :5].mean(1, keepdim=True),
                      d[:, 5:].mean(1, keepdim=True)), 1)


def motion_code(frames):
    """Four spatial statistics for each of the past three frame intervals."""
    v = F.avg_pool2d((frames[1:]-frames[:-1]).abs(), 4, stride=4).flatten(1)
    stats = torch.stack((v.mean(1), v.amax(1), v.std(1, unbiased=False),
                         v.amax(1)/v.sum(1).clamp_min(1e-8)), 1)
    # Index i denotes current frame i+1. Pad only at the start.
    padded = torch.cat((stats[:1].expand(2,-1),stats),0)
    return torch.cat((padded[2:],padded[1:-1],padded[:-2]),1)[:-1]


def add_motion(record, frames, ends, rate):
    v = motion_code(frames)
    times = (record["times"]*rate).round().long()
    idx = torch.searchsorted(ends,times,right=True)-1
    old = torch.searchsorted(ends,times-rate,right=True)-1
    if old.min()<2 or not torch.equal(ends[idx],times):
        raise ValueError("insufficient visual history")
    return dict(record,motion=v[idx],motion_delayed=v[old])


def extract(path, info):
    frames, meta = decode(path)
    info.update(meta)
    frames = F.interpolate(frames[:1200],(24,32),mode="bilinear",align_corners=False)
    samples, ends, rate, _ = audio_history(path,frames,info)
    return {h:add_motion(examples(samples,frames,ends,rate,h),frames,ends,rate)
            for h in HORIZONS}


def features(r,mode):
    a=relative_audio(r["audio"])
    if mode=="relative_audio":
        return a
    if mode=="audio_matched":
        return torch.cat((a,audio_extra(r["audio"])),1)
    if mode=="motion":
        return r["motion"]
    if mode=="fusion":
        return torch.cat((a,r["motion"]),1)
    if mode=="fusion_delayed":
        return torch.cat((a,r["motion_delayed"]),1)
    raise ValueError(mode)


def affine_equivalence(x, y, test):
    """Unregularized affine fit: y-current and y are equivalent if
    current is included in x; use float64 and a common target scale."""
    x,y,test=x.double(),y.double(),test.double()
    design=torch.cat((x,torch.ones_like(x[:,:1])),1)
    probe=torch.cat((test,torch.ones_like(test[:,:1])),1)
    inverse=torch.linalg.pinv(design)
    direct=probe@(inverse@y)
    relative=probe@(inverse@(y-x[:,:5]))+test[:,:5]
    return (direct-relative).abs().max().item()


def run(data):
    result={}
    modes=("relative_audio","audio_matched","motion","fusion","fusion_delayed")
    for h in HORIZONS:
        train=[v[h] for v in data["train"].values()]
        x=torch.cat([v["audio"] for v in train])
        y=torch.cat([v["target"] for v in train])
        delta=y-x[:,:5]
        center=delta.mean(0)
        scale=delta.std(0,unbiased=False).clamp_min(1e-6)
        target=(delta-center)/scale
        models={k:fit(torch.cat([features(v,k) for v in train]),target) for k in modes}
        # Absolute E8a audio reference, evaluated in the SAME delta metric.
        absolute=fit(x,y)
        rows={}
        for name,clip in data["test"].items():
            r=clip[h]
            current=r["audio"][:,:5]
            truth=(r["target"]-current-center)/scale
            predictions={"zero":(-center/scale).expand_as(truth),
                         "mean_delta":torch.zeros_like(truth),
                         "absolute_audio":(predict(absolute,r["audio"])-current-center)/scale}
            predictions.update({k:predict(m,features(r,k)) for k,m in models.items()})
            predictions["fusion_shift_control"]=predict(models["fusion"],
                                                        features(r,"fusion_delayed"))
            rows[name]=dict(count=len(truth),
                            target_dispersion=truth.var(0,unbiased=False).mean().item(),
                            affine_equivalence_max=affine_equivalence(x,y,r["audio"]),
                            methods={k:metrics(p,truth) for k,p in predictions.items()})
        summary={}
        for k in next(iter(rows.values()))["methods"]:
            values=[v["methods"][k]["mse"] for v in rows.values()]
            summary[k]=dict(mse=statistics.mean(values),sd=statistics.stdev(values),
                            dispersion=statistics.mean(v["methods"][k]["dispersion"]
                                                       for v in rows.values()))
        gains={}
        for k in ("zero","mean_delta","absolute_audio","relative_audio","audio_matched",
                  "fusion_delayed","fusion_shift_control"):
            values=[1-v["methods"]["fusion"]["mse"]/max(v["methods"][k]["mse"],1e-12)
                    for v in rows.values()]
            gains[k]=dict(mean=statistics.mean(values),wins=sum(v>0 for v in values))
        result[str(100*h)]=dict(test=rows,summary=summary,gain=gains,
            target_dispersion=statistics.mean(v["target_dispersion"] for v in rows.values()),
            train_rows=len(y),train_delta_sd=scale.tolist(),
            parameters=dict(absolute_audio=absolute[2].numel()+absolute[3].numel(),
                            **{k:m[2].numel()+m[3].numel() for k,m in models.items()}))
    return result


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("directory",type=Path)
    p.add_argument("manifest",type=Path)
    args=p.parse_args()
    torch.set_num_threads(1)
    manifest=json.loads(args.manifest.read_text())
    train_days={k[:10] for k in manifest["train"]}
    test_days={k[:10] for k in manifest["test"]}
    if train_days & test_days or len(test_days)<3 or len(test_days)!=len(manifest["test"]):
        raise ValueError("invalid test date split")
    data,sources,seen={}, {},set()
    for group in ("train","test"):
        data[group]={}
        for k in manifest[group]:
            start=time.process_time()
            sources[k]={}
            data[group][k]=extract(args.directory/k,sources[k])
            h=sources[k]["sha256"]
            if h in seen or (group=="train" and h!=manifest["train"][k]):
                raise ValueError("duplicate or changed media")
            if group=="test" and h in manifest["historical_hashes"]:
                raise ValueError("previously seen test media")
            seen.add(h)
            sources[k]["cpu"]=time.process_time()-start
    start=time.process_time()
    results=run(data)
    print(json.dumps(dict(python=platform.python_version(),torch=str(torch.__version__),
                          manifest=manifest,sources=sources,results=results,
                          cpu=time.process_time()-start),indent=2,allow_nan=False))


if __name__=="__main__":
    main()
