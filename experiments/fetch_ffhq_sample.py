# /// script
# requires-python = ">=3.12"
# dependencies = ["pillow"]
# ///
"""Fetch a small reproducible sample of FFHQ portraits via the HF Dataset Viewer API.

For local research diagnostics only (FFHQ: CC BY-NC-SA 4.0, do not commit/redistribute).
"""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import io
import json
from pathlib import Path
import urllib.request

from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
DATASET = "gaunernst/ffhq-1024-wds"


def fetch_page(offset: int, length: int) -> list[dict]:
    url = (
        f"https://datasets-server.huggingface.co/rows?"
        f"dataset={DATASET}&config=default&split=train&offset={offset}&length={length}"
    )
    req = urllib.request.Request(url, headers={"User-Agent": "gnm-uq-probe/0.1"})
    with urllib.request.urlopen(req, timeout=30) as r:
        data = json.loads(r.read().decode())
    return data["rows"]


def download_one(item: dict, out_dir: Path, size: int) -> dict | None:
    row_idx = item["row_idx"]
    row = item["row"]
    key = row["__key__"]
    src = row["webp"]["src"]
    dest = out_dir / f"{key}.jpg"
    if dest.exists():
        return {"row_idx": row_idx, "key": key, "file": dest.name, "url_src": row["__url__"]}
    try:
        req = urllib.request.Request(src, headers={"User-Agent": "gnm-uq-probe/0.1"})
        with urllib.request.urlopen(req, timeout=30) as r:
            raw = r.read()
        im = Image.open(io.BytesIO(raw)).convert("RGB")
        if im.width > size or im.height > size:
            im = im.resize((size, size), Image.Resampling.LANCZOS)
        im.save(dest, quality=92)
        return {"row_idx": row_idx, "key": key, "file": dest.name, "url_src": row["__url__"]}
    except Exception as e:
        print(f"WARN row {row_idx} ({key}): {e}")
        return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--count", type=int, default=200)
    ap.add_argument("--size", type=int, default=512)
    args = ap.parse_args()

    out_dir = ROOT / "data" / "ffhq_sample"
    out_dir.mkdir(parents=True, exist_ok=True)
    rows = []
    for off in range(0, args.count, 100):
        rows.extend(fetch_page(off, min(100, args.count - off)))
    print(f"fetched {len(rows)} row descriptors")

    manifest = []
    with ThreadPoolExecutor(max_workers=8) as ex:
        futs = [ex.submit(download_one, r, out_dir, args.size) for r in rows]
        for f in as_completed(futs):
            rec = f.result()
            if rec is not None:
                manifest.append(rec)
    manifest.sort(key=lambda x: x["row_idx"])
    (out_dir / "manifest.json").write_text(
        json.dumps({"dataset": DATASET, "size": args.size, "items": manifest}, indent=1)
    )
    print(f"saved {len(manifest)} images -> {out_dir}")


if __name__ == "__main__":
    main()
