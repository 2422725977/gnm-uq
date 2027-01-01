# /// script
# requires-python = ">=3.12"
# dependencies = ["pillow"]
# ///
"""Fetch 50 identities x 4 photos = 200 real portraits from marcelohaps/lfw on HF.

For local academic multi-photo consistency (E2 / ICC) diagnostics only.
Do not commit or redistribute LFW images.
"""
from __future__ import annotations

import argparse
import collections
from concurrent.futures import ThreadPoolExecutor, as_completed
import csv
import io
import json
from pathlib import Path
import urllib.request

from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
REPO = "marcelohaps/lfw"
META_URL = f"https://huggingface.co/datasets/{REPO}/resolve/main/train/metadata.csv"
IMG_BASE = f"https://huggingface.co/datasets/{REPO}/resolve/main/train/"


def download_one(item: dict, out_dir: Path) -> dict | None:
    dest = out_dir / item["local_name"]
    if dest.exists():
        return item
    url = IMG_BASE + item["file_name"]
    try:
        req = urllib.request.Request(url, headers={"User-Agent": "gnm-uq-probe/0.1"})
        with urllib.request.urlopen(req, timeout=30) as r:
            raw = r.read()
        im = Image.open(io.BytesIO(raw)).convert("RGB")
        im.save(dest, quality=92)
        return item
    except Exception as e:
        print(f"WARN {item['file_name']}: {e}")
        return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-identities", type=int, default=50)
    ap.add_argument("--per-identity", type=int, default=4)
    args = ap.parse_args()

    req = urllib.request.Request(META_URL, headers={"User-Agent": "gnm-uq-probe/0.1"})
    with urllib.request.urlopen(req, timeout=30) as r:
        text = r.read().decode("utf-8")
    by_person = collections.defaultdict(list)
    for row in csv.DictReader(io.StringIO(text)):
        by_person[row["identity"]].append(row["file_name"])

    eligible = sorted([p for p, fs in by_person.items() if len(fs) >= args.per_identity])
    step = max(1, len(eligible) // args.n_identities)
    picked = eligible[::step][:args.n_identities]

    out_dir = ROOT / "data" / "lfw_multi"
    out_dir.mkdir(parents=True, exist_ok=True)
    items = []
    for pid, person in enumerate(picked):
        files = sorted(by_person[person])[:args.per_identity]
        for k, fn in enumerate(files):
            items.append(dict(
                person_id=pid,
                identity=person,
                photo_idx=k,
                file_name=fn,
                local_name=f"{pid:03d}_{k}_{Path(fn).name}",
            ))

    saved = []
    with ThreadPoolExecutor(max_workers=12) as ex:
        futs = [ex.submit(download_one, it, out_dir) for it in items]
        for f in as_completed(futs):
            rec = f.result()
            if rec is not None:
                saved.append(rec)
    saved.sort(key=lambda x: (x["person_id"], x["photo_idx"]))
    (out_dir / "manifest.json").write_text(
        json.dumps({"dataset": REPO, "n_identities": len(picked),
                    "per_identity": args.per_identity, "items": saved}, indent=1)
    )
    print(f"saved {len(saved)}/{len(items)} images across {len(picked)} identities -> {out_dir}")


if __name__ == "__main__":
    main()
