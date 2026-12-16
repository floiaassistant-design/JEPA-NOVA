"""E7a. Causal conditioning of latent motion by the recorded soundtrack."""
from fractions import Fraction
import hashlib
import json
import subprocess
import time

import torch

from continual import features, run, stream
from transfer_memory import SOUND


def amplitude(samples, ends, rate):
    """Use only the half-open interval [end - 200 ms, end)."""
    short, total = rate//25, rate//5
    if ends.min() < total or ends.max() > len(samples):
        raise ValueError("incomplete audio history")
    energy = torch.cat((torch.zeros(1, dtype=torch.float64), samples.double().square().cumsum(0)))

    def rms(i, j):
        return ((energy[j]-energy[i])/(j-i)).clamp_min(0).sqrt()

    recent = rms(ends-short, ends)
    prior = rms(ends-total, ends-short)
    return ((recent-prior)/(recent+prior+1e-8)).float()


def audio_history(path, frames, info):
    def timestamps(track):
        result = json.loads(subprocess.check_output([
            "ffprobe", "-v", "error", "-select_streams", track, "-show_entries",
            "stream=time_base,sample_rate:frame=pts,nb_samples", "-of", "json", str(path)]))
        meta = result["streams"][0]
        base = Fraction(meta["time_base"])
        return meta, [(r["pts"]*base, r.get("nb_samples", 0)) for r in result["frames"]]

    _, video = timestamps("v:0")
    meta, audio = timestamps("a:0")
    rate = int(meta["sample_rate"])
    count = 0
    for stamp, length in audio:
        if stamp*rate != count:
            raise ValueError("non-contiguous audio timestamps")
        count += length
    raw = subprocess.check_output(["ffmpeg", "-v", "error", "-i", str(path), "-map",
                                   "0:a:0", "-ac", "1", "-f", "f32le", "-"])
    samples = torch.frombuffer(bytearray(raw), dtype=torch.float32)
    if len(samples) != count or len(video) != info["shape"][0]:
        raise ValueError("probe/decode mismatch")
    ends = torch.tensor([int(t*rate) for t, _ in video[1:len(frames)-1]])
    keep = ends >= rate + rate//5
    info.update(rate=rate, audio_sha256=hashlib.sha256(raw).hexdigest(),
                first_current=int(keep.nonzero()[0].item())+1)
    return samples, ends, rate, keep


def prepare(path, frames, info):
    samples, ends, rate, keep = audio_history(path, frames, info)
    return (frames, keep, amplitude(samples, ends[keep], rate),
            amplitude(samples, ends[keep]-rate, rate))


def augment(x, signal):
    return torch.cat((x, x[:, :, [4, 9]] * signal[:, None, None]), dim=2)


@torch.no_grad()
def evaluate(model, videos, seed, lag):
    out = {}
    for key, (frames, keep, aligned, delayed) in videos.items():
        x, y, dispersion = features(model, frames)
        x, y = x[keep], y[keep]
        row = dict(count=len(y)-16, dispersion=dispersion, rms_change_std=aligned.std().item(),
                   copy=y[16:].square().mean().item())
        for name, cue in (("vision", None), ("aligned", aligned), ("delayed", delayed)):
            start = time.process_time()
            losses, _ = stream(x if cue is None else augment(x, cue), y)
            row[name] = losses[0].item()
            row[name+"_cpu"] = time.process_time()-start
        out[key] = row
    return out


if __name__ == "__main__":
    run(evaluate, range(530, 535), SOUND, prepare)
