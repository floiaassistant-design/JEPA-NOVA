"""Select public Greatest Hits samples without using performance or labels.
Read annotation archive without extracting paths to the filesystem.
"""
import argparse
import hashlib
import json
from pathlib import Path
import re
import tarfile
import urllib.request

PAGE = "https://andrewowens.com/vis/hits.html"
ARCHIVE = ("https://huggingface.co/datasets/junhob/v2a-onset-audit/resolve/"
           "c4b4208/assets/greatest_hits_annotations.tar")
LIMIT = 20_000_000


def download(url, limit=LIMIT):
    with urllib.request.urlopen(url, timeout=20) as response:
        data = response.read(limit + 1)
    if len(data) > limit:
        raise ValueError("download exceeds budget")
    return data


def select_ids(page, available, known, count=6):
    ids = set(re.findall(r"([0-9]{4}(?:-[0-9]{2}){5}(?:-[0-9]+)?)_denoised_thumb\.mp4", page))
    candidates = (ids & set(available)) - set(known)
    return sorted(candidates, key=lambda k: hashlib.sha256(
        ("JEPA-NOVA-E7k:" + k).encode()).hexdigest())[:count]


def parse_annotations(raw):
    result = {k: [] for k in ("hit", "scratch", "None")}
    for line in raw.splitlines():
        if not line.strip():
            continue
        fields = line.split()
        timestamp = float(fields[0])
        kinds = set(fields[1:]) & {"hit", "scratch"}
        if len(kinds) > 1:
            raise ValueError("ambiguous action label")
        if not kinds and "None" not in fields[1:]:
            raise ValueError("missing action labels")
        kind = next(iter(kinds)) if kinds else "None"
        if 1.85 <= timestamp < 39.95:
            result[kind].append(timestamp)
    if not any(t >= 2.0 and t < 39.8 for t in result["hit"]):
        raise ValueError("no evaluable annotated hits")
    return result


def main():
    from contacts import splits
    p = argparse.ArgumentParser()
    p.add_argument("directory", type=Path)
    args = p.parse_args()
    root = args.directory
    groups = splits()
    previous = json.loads(Path("confirmation_times.json").read_text())
    known = {Path(k).stem for g in groups.values() for k in g} | {Path(k).stem for k in previous}
    html = download(PAGE, 1_000_000).decode()
    archive = download(ARCHIVE, 2_000_000)
    import io
    with tarfile.open(fileobj=io.BytesIO(archive), mode="r:*") as tar:
        members = {Path(m.name).name.removesuffix("_times.txt"): m for m in tar.getmembers()
                   if m.isfile() and m.name.endswith("_times.txt")}
        selected = select_ids(html, members, known)
        print("selected", selected, flush=True)
        if len(selected) < 3:
            raise ValueError("not enough public samples with released annotations")
        labels = {k + ".mp4": parse_annotations(tar.extractfile(members[k]).read().decode())
                  for k in selected}
    (root / "annotations.json").write_text(json.dumps(labels, indent=2))
    (root / "provenance.json").write_text(json.dumps({
        "page": PAGE, "page_sha256": hashlib.sha256(html.encode()).hexdigest(),
        "archive": ARCHIVE, "archive_sha256": hashlib.sha256(archive).hexdigest(),
        "selected": selected}, indent=2))
    for name in list(groups["train"]) + list(labels):
        print("download", name, flush=True)
        (root / name).write_bytes(download(
            "https://andrewowens.com/vis/vis-data/" + Path(name).stem + "_denoised_thumb.mp4"))


if __name__ == "__main__":
    main()
