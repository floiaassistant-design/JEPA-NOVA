"""E1i: paired motion and stillness without candidate images at inference."""
import json
import platform

import torch

from scenes import data, predict, scenes, shift, Smooth, trial


def detect(first, middle):
    d = middle - first
    horizontal = d[..., 1:] * d[..., :-1]
    vertical = d[..., 1:, :] * d[..., :-1, :]
    products = torch.cat((horizontal.flatten(1), vertical.flatten(1)), 1)
    variance = (d.abs().flatten(1).median(1).values / 0.67449).square()
    return products.sum(1) > 5 * variance * products.size(1)**0.5


@torch.no_grad()
def evaluate(model, groups, seed, noise, detector=detect):
    first, mid, _, _, _, clean, target = scenes(groups, seed, 0., 0.6)
    rng = torch.Generator().manual_seed(seed + 53000)
    eps = noise * torch.randn(first.shape, generator=rng)
    y = mid + noise * torch.randn(mid.shape, generator=rng)
    out = dict(noise=noise)
    for name, start, future in (("still", mid, clean), ("moving", first, target)):
        x = start + eps
        move = detector(x, y)
        row = dict(rate=move.float().mean().item())
        for key, encoder, advance in (("spatial", model, model.advance),
                                      ("smooth", Smooth(0.15), shift)):
            z = encoder.encode(y)
            local = predict(advance, encoder.encode(x), z)["local"]
            gated = torch.where(move[:, None, None, None], local, z)
            goal = encoder.encode(future)
            row[key] = {k: (v - goal).square().mean().item()
                        for k, v in dict(copy=z, local=local, gated=gated).items()}
            row[key]["dispersion"] = z.flatten(1).var(0, unbiased=False).sum().item()
        out[name] = row
    return out


if __name__ == "__main__":
    torch.set_num_threads(1)
    train, groups, version = data()
    runs = [trial(train, groups, s, "spatial", evaluator=evaluate, noises=(0.2, 0.35))
            for s in range(430, 435)]
    print(json.dumps(dict(python=platform.python_version(), torch=str(torch.__version__),
                          sklearn=version, runs=runs), indent=2, allow_nan=False))
