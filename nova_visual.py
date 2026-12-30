"""Phase 1: bounded, two-object grayscale tracker. Coordinates are (y, x)."""
import argparse
import json

import numpy as np


def locate(frame):
    """Two separated bright 12x12 objects on a dark field, ordered by column."""
    if frame.ndim != 2 or frame.dtype != np.uint8:
        raise ValueError("Expected a grayscale uint8 frame")
    bright = frame > 40
    columns = bright.sum(0) >= 5
    edges = np.flatnonzero(np.diff(np.r_[False, columns, False]))
    points = []
    for left, right in edges.reshape(-1, 2):
        if not 8 <= right-left <= 14:
            continue
        rows = np.flatnonzero(bright[:, left:right].sum(1) >= 4)
        if len(rows) < 8 or rows[-1]-rows[0] >= 14:
            continue
        y, x = (rows[0]+rows[-1]+1)//2, (left+right)//2
        if 6 <= y <= frame.shape[0]-6 and 6 <= x <= frame.shape[1]-6:
            points.append((y, x))
    return np.asarray(points, dtype=int).reshape(-1, 2)


def describe(frame, points):
    patches = np.stack([frame[y-6:y+6, x-6:x+6] for y, x in points])
    cells = patches.reshape(2, 6, 2, 6, 2).mean((2, 4))
    cells -= cells.mean((1, 2), keepdims=True)
    return cells/np.maximum(np.linalg.norm(cells, axis=(1, 2), keepdims=True), 1e-12)


def mirror_scores(old, new):
    x, y = old.reshape(2, 36), new.reshape(2, 36)
    corr = np.maximum(x @ y.T, x @ new[:, :, ::-1].reshape(2, 36).T)
    return np.array([corr.trace(), corr[:, ::-1].trace()])*.5


def motion_choice(expected, points):
    return int(np.sum((expected-points[::-1])**2) < np.sum((expected-points)**2))


class Tracker:
    """Track one disappearance. Start with two separated frames, reset after a decision."""
    def __init__(self, mode="appearance", max_gap=16):
        if mode not in ("position", "motion", "appearance", "combined"):
            raise ValueError(mode)
        self.mode = mode
        self.max_gap = max_gap
        self.reset()

    def reset(self):
        self.last = self.previous = self.signature = None
        self.gap = 0

    def step(self, frame):
        points = locate(frame)
        result = dict(state="observing", points=points.tolist())
        if len(points) != 2:
            result["state"] = "missing"
            if self.last is not None:
                self.gap += 1
                if self.gap > self.max_gap:
                    self.reset()
                    result["state"] = "expired"
            return result
        visual = self.mode in ("appearance", "combined")
        signature = describe(frame, points) if visual else None
        if not self.gap:
            self.previous, self.last = self.last, points
            self.signature = signature
            return result
        dt = self.gap+1
        velocity = self.last-self.previous if self.previous is not None else np.zeros_like(points)
        motion = motion_choice(self.last+dt*velocity, points) if self.mode in ("motion", "combined") else 0
        if visual:
            scores = mirror_scores(self.signature, signature)
            best = float(scores.max())
            if self.mode == "combined":
                scores[motion] += .15
            swap = int(scores.argmax())
            margin = float(abs(scores[0]-scores[1]))
            accepted = best >= .6 and margin >= .15
            result.update(similarity=best, margin=margin)
        else:
            swap, accepted = motion, True
        ordered = points[::-1] if swap else points
        future = ordered+(ordered-self.last)/dt
        # Always expose the forced hypothesis for evaluation, even on abstention.
        result.update(state="matched" if accepted else "abstain", gap=self.gap,
                      forced_swap=swap, forced_positions=ordered.tolist(),
                      forced_next=future.tolist())
        self.reset()
        return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("frames", help="uint8 .npy, time x height x width")
    parser.add_argument("--mode", default="appearance")
    args = parser.parse_args()
    tracker = Tracker(args.mode)
    for index, image in enumerate(np.load(args.frames, mmap_mode="r", allow_pickle=False)):
        print(json.dumps(dict(frame=index, **tracker.step(image)), allow_nan=False))
