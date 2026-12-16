"""E8a: public media selection, no event annotations."""
import argparse
import hashlib
import json
from pathlib import Path
import re

from transfer_samples import PAGE, download


def choose(page, known, train, count=6):
    ids = set(re.findall(r"([0-9]{4}(?:-[0-9]{2}){5}(?:-[0-9]+)?)_denoised_thumb\.mp4",page))
    known = {Path(k).stem for k in known}
    train_days = {k[:10] for k in train}
    historical_days = {k[:10] for k in known}
    options = sorted(ids-known,key=lambda k:hashlib.sha256(
        ("JEPA-NOVA-E8a:"+k).encode()).hexdigest())
    # Prefer previously unexamined capture days; at most one film per day.
    selected, days = [], set()
    for strict in (True,False):
        for k in options:
            day = k[:10]
            if day in train_days or day in days or (strict and day in historical_days):
                continue
            selected.append(k+".mp4")
            days.add(day)
            if len(selected)==count:
                return selected
    if len(selected)<3:
        raise ValueError("fewer than three distinct test capture days")
    return selected


def main():
    p = argparse.ArgumentParser()
    p.add_argument("directory",type=Path)
    args = p.parse_args()
    root = args.directory
    historical = {}
    for n in ("e7h","e7i","e7k","e7m"):
        historical.update(json.loads(Path("reports",n+".json").read_text())["sources"])
    train = {k:historical[k]["sha256"] for k in json.loads(Path("hit_times.json").read_text())}
    html = download(PAGE,1_000_000)
    selected = choose(html.decode(),historical,train)
    manifest = dict(train=train,test=selected,
                    page=PAGE,page_sha256=hashlib.sha256(html).hexdigest(),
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
