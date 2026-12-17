"""E12c: one CPU feasibility probe on the first training clip only."""
import hashlib
import json
import platform
import resource
import statistics
import sys
import tempfile
import time
import urllib.request
import zipfile
from pathlib import Path

import torch
from torch.nn import functional as F

from video_preflight import URL, clip, fetch_media

REV = '204698b45b3712590f06245fbfba32d3be539812'
SOURCES = {
    "app/vjepa_2_1/models/vision_transformer.py": "d2932eabeba684d8f558302a13cfd4be70a0170ee5112f5a794652d0a29089b9",
    "src/masks/utils.py": "833f111a0fa5ffdbd3a6412e2dace2517c3c178f49c14f8bb631d9f6a070dfd0",
    "src/utils/tensors.py": "782b58bd2af456e184750e5318ab773105108383f61b280fe4c7a90f46add2c8",
    "app/vjepa_2_1/models/utils/modules.py": "64be6a87bd9f18d385f4e44186db3347d1665e18a1f0511d51d3b305531562e2",
    "app/vjepa_2_1/models/utils/patch_embed.py": "29e11ab97ab3ccdef107d6a7d0d7b374b58e712076cc3561f07b7e603c9b5165"
}
SIZE = 1664223428
EXPECTED = '848a77c33cc9e6649ed2119c9bea1e2c569bcdab9539ff3e7c02ccc2959ddf4d'


def source(root):
    for name, expected in SOURCES.items():
        url = f'https://raw.githubusercontent.com/facebookresearch/vjepa2/{REV}/{name}'
        with urllib.request.urlopen(url, timeout=20) as r:
            raw = r.read(100000).rstrip()+b'\n'
        if hashlib.sha256(raw).hexdigest() != expected:
            raise ValueError(f'changed source: {name}')
        # Both imports are unreachable in this zero-drop-path, video-only run.
        data = raw.replace(b'from timm.models.layers import drop_path', b'drop_path = None')
        data = data.replace(b'from einops import rearrange', b'rearrange = None')
        path = root/name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(data)
    sys.path.insert(0, str(root))
    try:
        from app.vjepa_2_1.models.vision_transformer import vit_base
        return vit_base(img_size=(384, 384), num_frames=64, tubelet_size=2,
                        img_temporal_dim_size=1, use_sdpa=True, use_rope=True,
                        interpolate_rope=True, n_output_distillation=1).eval()
    finally:
        sys.path.pop(0)


def weights(path):
    digest = hashlib.sha256()
    with urllib.request.urlopen(URL, timeout=60) as r, path.open('xb') as f:
        if r.geturl() != URL or int(r.headers['Content-Length']) != SIZE:
            raise ValueError('unexpected weight source or size')
        while block := r.read(4 << 20):
            if f.tell()+len(block) > SIZE:
                raise ValueError('oversized download')
            digest.update(block)
            f.write(block)
    sha = digest.hexdigest()
    print('Checkpoint SHA256', sha, file=sys.stderr, flush=True)
    if path.stat().st_size != SIZE or sha != EXPECTED:
        raise ValueError('checkpoint integrity')
    with zipfile.ZipFile(path) as archive:
        if sum(z.file_size for z in archive.infolist()) > SIZE or archive.testzip():
            raise ValueError('archive integrity')
    state = torch.load(path, weights_only=True, map_location='cpu', mmap=True)
    encoder = {k.replace('module.', '').replace('backbone.', ''): v
               for k, v in state['ema_encoder'].items()}
    return sha, encoder


def prepare(rgb):
    if rgb.ndim != 4 or rgb.shape[0] != 8 or rgb.shape[-1] != 3:
        raise ValueError('expected eight RGB images')
    x = rgb.float().permute(0, 3, 1, 2)/255
    h, w = x.shape[-2:]
    size = [round(384*d/min(h, w)) for d in (h, w)]
    x = F.interpolate(x, size, mode='bilinear', align_corners=False, antialias=True)
    i, j = [(d-384)//2 for d in size]
    x = x[:, :, i:i+384, j:j+384]
    mean = x.new_tensor([.485, .456, .406])[None, :, None, None]
    std = x.new_tensor([.229, .224, .225])[None, :, None, None]
    return ((x-mean)/std).transpose(0, 1).unsqueeze(0).contiguous()


@torch.inference_mode()
def run():
    torch.set_num_threads(1)
    torch.manual_seed(12003)
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        manifest = json.loads(Path('reports/e12a.json').read_text())['sources']
        name = min(manifest)
        fetch_media(root, [name])
        if hashlib.sha256((root/name).read_bytes()).hexdigest() != manifest[name]['sha256']:
            raise ValueError('media changed')
        rgb, stamps = clip(root/name)
        x = prepare(rgb)
        model = source(root)
        # Check the architecture before requesting the full checkpoint.
        if tuple(model(x).shape) != (1, 2304, 768):
            raise ValueError('unexpected architecture output')
        sha, state = weights(root/'model.pt')
        model.load_state_dict(state, strict=True)
        del state
        timings = []
        for _ in range(4):
            start = time.process_time()
            y = model(x)
            timings.append(time.process_time()-start)
        reverse = model(x.flip(2))
        spread = y.std(1).mean().item()
        if not (torch.isfinite(y).all() and torch.isfinite(reverse).all() and spread > 0):
            raise ValueError('invalid embeddings')
        return dict(experiment='E12c', name=name, stamps=stamps, revision=REV,
                    sha256=sha, parameters=sum(p.numel() for p in model.parameters()),
                    shape=list(y.shape), output_bytes=y.numel()*y.element_size(),
                    spread=spread, reverse_rms=(y-reverse).square().mean().sqrt().item(),
                    cpu=timings, median_cpu=statistics.median(timings[1:]),
                    peak_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
                    cpu_model=next((v.split(':')[-1].strip() for v in
                                    Path('/proc/cpuinfo').read_text().splitlines()
                                    if v.startswith('model name')), 'unknown'),
                    torch=str(torch.__version__), python=platform.python_version())


if __name__ == '__main__':
    print(json.dumps(run(), indent=2))
