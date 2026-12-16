"""E8c: reserve previously unseen files, preferably unseen capture dates."""
import argparse
import hashlib
import json
from pathlib import Path

from forecast_samples import choose
from transfer_samples import PAGE, download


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
    for k in list(train)+selected:
        print("download",k,flush=True)
        (root/k).write_bytes(download(
            "https://andrewowens.com/vis/vis-data/"+Path(k).stem+"_denoised_thumb.mp4"))


if __name__=="__main__":
    main()
