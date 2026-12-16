"""Select E7m media without using scores; same source as E7k."""
import argparse
import hashlib
import io
import json
from pathlib import Path
import tarfile

from contacts import splits
from transfer_samples import PAGE, ARCHIVE, download, select_ids, parse_annotations


def main():
    p = argparse.ArgumentParser()
    p.add_argument("directory", type=Path)
    args = p.parse_args()
    root = args.directory
    old = set()
    for name in ("e7h", "e7i", "e7k"):
        old.update(json.loads(Path("reports", name+".json").read_text())["sources"])
    groups = splits()
    html = download(PAGE, 1_000_000)
    archive = download(ARCHIVE, 2_000_000)
    with tarfile.open(fileobj=io.BytesIO(archive), mode="r:*") as tar:
        members = {Path(m.name).name.removesuffix("_times.txt"): m for m in tar.getmembers()
                   if m.isfile() and m.name.endswith("_times.txt")}
        selected = select_ids(html.decode(), members, {Path(k).stem for k in old})
        if len(selected) < 3:
            raise ValueError("not enough new examples")
        labels = {k+".mp4": parse_annotations(tar.extractfile(members[k]).read().decode())
                  for k in selected}
    (root/"annotations.json").write_text(json.dumps(labels, indent=2))
    (root/"provenance.json").write_text(json.dumps(dict(
        page=PAGE, page_sha256=hashlib.sha256(html).hexdigest(),
        archive=ARCHIVE, archive_sha256=hashlib.sha256(archive).hexdigest(),
        selected=selected, excluded=sorted(old)), indent=2))
    for name in list(groups["train"])+list(groups["validation"])+list(labels):
        print("download", name, flush=True)
        (root/name).write_bytes(download(
            "https://andrewowens.com/vis/vis-data/"+Path(name).stem+"_denoised_thumb.mp4"))


if __name__ == "__main__":
    main()
