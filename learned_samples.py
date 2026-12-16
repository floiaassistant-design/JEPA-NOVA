"""E8c: reserve previously unseen files, preferably unseen capture dates."""
import argparse
import hashlib
import json
from pathlib import Path

from forecast_samples import choose
from transfer_samples import PAGE, LIMIT, download


def fetch_media(root, names):
    """Keep the original aggregate budget; permit uneven file sizes."""
    remaining = LIMIT * len(names)
    for k in names:
        print("download", k, flush=True)
        if remaining <= 0:
            raise ValueError("media budget exhausted")
        data = download(
            "https://andrewowens.com/vis/vis-data/"+Path(k).stem+"_denoised_thumb.mp4",
            limit=min(3 * LIMIT, remaining))
        (root/k).write_bytes(data)
        remaining -= len(data)


def main():
    p=argparse.ArgumentParser()
    p.add_argument("directory",type=Path)
    args=p.parse_args()
    root=args.directory
    historical={}
    for n in ("e7h","e7i","e7k","e7m","e8a","e8b"):
        historical.update(json.loads(Path("reports",n+".json").read_text())["sources"])
    train=json.loads(Path("e8a_manifest.json").read_text())["train"]
    html=download(PAGE,1_000_000)
    selected=choose(html.decode(),historical,train)
    manifest=dict(train=train,test=selected,page=PAGE,
                  page_sha256=hashlib.sha256(html).hexdigest(),
                  historical_hashes=sorted({v["sha256"] for v in historical.values()}),
                  previously_seen_days=sorted({k[:10] for k in historical}),
                  test_days=sorted({k[:10] for k in selected}))
    (root/"manifest.json").write_text(json.dumps(manifest,indent=2))
    fetch_media(root, list(train)+selected)


if __name__=="__main__":
    main()
