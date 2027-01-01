"""Self-contained NoW Validation 3D Ground-Truth Audit for Google Colab (GPU/CPU).

Directly resolves reviewer blocker R2-M2 (shared prior-shrinkage bias & absolute 3D
coverage) plus CLUE-style per-vertex 3D uncertainty calibration using the 4 official
NoW files in Google Drive:
  - NoWDataset.zip (or 10 split parts, 5.24 GB)
  - imagepathsvalidation.txt (352 validation images)
  - scans.zip (20 ground-truth neutral .obj 3D head scans)
  - scanslmksonlypp.zip / scans_lmks_onlypp.zip (20 .pp 7-landmark XML files)

Pipeline stages (every stage atomically checkpointed to --ckpt-dir):
  Stage 0: Stream-merge split zip, extract ONLY 352 val jpgs + 352 bboxes + 20 scans/pp,
           cache compact tar to Drive (~150-250 MB) for ~3s reload on reconnect.
  Stage 1: GLR vit_large 2-pass inference (LiteRT GPU -> CPU fallback) seeded by NoW
           detected_face boxes, incremental checkpoints every 50 imgs + 4 QC overlays.
  Stage 2: Load zero-label FFHQ EB from --ffhq-eb-json (if present) AND fit unlabeled
           in-domain NoW EB (35 images, zero 3D labels touched).
  Stage 3: Batched GPU float64 warm-start + GLS / Diagonal / Sandwich fits on 713
           non-eyeball landmarks, predicting 6 NoW 7-lm distances & hockey_mask 3D SDs.
  Stage 4: Track A (6-dist 3D anthropometry, R2-M2 bias-variance decomposition, 20-fold
           LOSO split conformal), Track B (official metrical s=1 & non-metrical
           Scan-to-Mesh on skin_exterior via exact Ericson point-to-triangle on GPU),
           Track C (per-vertex 3D Spearman, AUSE, and 90% surface coverage).

Usage in Colab:
  !pip install -q "ai-edge-litert>=2.5.0" numpy scipy pillow matplotlib
  !python -u colab_now_3d_audit.py \
      --raw-dir /content/drive/MyDrive/gnm-uq/raw_now \
      --cache-dir /content/drive/MyDrive/gnm-uq/cache \
      --ckpt-dir /content/drive/MyDrive/gnm-uq/checkpoints/now_3d_audit \
      --ffhq-eb-json /content/drive/MyDrive/gnm-uq/checkpoints/vit_large_audit/ffhq_eb_stage.json \
      --workdir /content/work_now
"""
from __future__ import annotations

import argparse
import collections
from concurrent.futures import ThreadPoolExecutor
import gc
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import tarfile
import threading
import time
import urllib.request
import xml.etree.ElementTree as ET
import zipfile

os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image, ImageDraw, ImageOps
from scipy import optimize, stats
from scipy.linalg import lapack
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation

try:
    import torch
except ImportError:
    torch = None

# ----------------------------------------------------------------------------- constants
GNM_COMMIT = "69a73d4"
URLS = {
    "gnm_head": "https://huggingface.co/google/gnm-v4/resolve/main/v4_0/gnm_head.npz",
    "sparse_68": f"https://raw.githubusercontent.com/google/GNM/{GNM_COMMIT}/gnm/shape/data/landmarks/head_sparse_68.txt",
    "glr_large_meta": "https://huggingface.co/google/glr-v4/resolve/main/v4_0/tflite/glr_head_large/metadata.json",
    "glr_large_model": "https://huggingface.co/google/glr-v4/resolve/main/v4_0/tflite/glr_head_large/model.tflite",
}

PX_CX, PX_CY = 224.0, 224.0
Z90 = 1.6448536269514722
Z90_JOINT6 = float(stats.norm.ppf(1.0 - (1.0 - 0.90 ** (1.0 / 6.0)) / 2.0))
CHI2_3_90_SQRT = float(np.sqrt(stats.chi2.ppf(0.90, df=3)))
REGION_NAMES = ("upper_lip", "lower_lip", "teeth", "tongue",
                "ears", "hockey_mask", "outer_skin")
CHALLENGE_ORDER = ("multiview_neutral", "multiview_expressions",
                   "multiview_occlusions", "selfie")
# Verified against now_evaluation/landmarks_7_annotated.png:
# 0:R-outer-eye(36), 1:R-inner-eye(39), 2:L-inner-eye(42), 3:L-outer-eye(45),
# 4:nose-bottom(33), 5:R-mouth(48), 6:L-mouth(54)
NOW_LM7_SPARSE_IDX = (36, 39, 42, 45, 33, 48, 54)
NOW_MEAS_NAMES = (
    "outer_eye_dist", "inner_eye_dist", "mouth_width",
    "nose_height", "eye_mouth_L", "eye_mouth_R",
)
ID_SD, EX_SD, LOGF_MEAN = 1.0, 1.0, float(np.log(1300.0))


# ----------------------------------------------------------------------------- atomic I/O helpers
def atomic_savez(path: Path, **arrays) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp.npz")
    np.savez_compressed(tmp, **arrays)
    os.replace(tmp, path)


def atomic_write_json(path: Path, obj) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp.json")
    tmp.write_text(json.dumps(obj, indent=1), encoding="utf-8")
    os.replace(tmp, path)


def load_json_if_exists(path: Path, default):
    path = Path(path)
    if path.exists() and path.stat().st_size > 0:
        return json.loads(path.read_text(encoding="utf-8"))
    return default


def select_torch_device(device_arg: str = "auto"):
    if device_arg == "cpu" or torch is None:
        return None
    if not torch.cuda.is_available():
        if device_arg == "cuda":
            raise RuntimeError("CUDA requested (--device cuda) but torch.cuda.is_available() is False")
        return None
    dev = torch.device("cuda")
    try:
        a = torch.eye(64, dtype=torch.float64, device=dev).unsqueeze(0).repeat(2, 1, 1).contiguous()
        torch.linalg.solve_ex(a, a)
        torch.linalg.cholesky_ex(a)
        torch.cuda.synchronize()
        return dev
    except Exception as e:
        if device_arg == "cuda":
            raise
        print(f"[Compute] PyTorch CUDA float64 linalg unsupported on this GPU/build ({e}); "
              "falling back to NumPy/LAPACK CPU", flush=True)
        return None


def download_file(url: str, dest: Path, label: str = "") -> Path:
    dest = Path(dest)
    name = label or dest.name
    if dest.exists() and dest.stat().st_size > 0:
        print(f"[cache] {name} ({dest.stat().st_size / 1e6:.1f} MB)", flush=True)
        return dest
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(dest.suffix + ".part")
    print(f"[download] {name} <- {url}", flush=True)
    t0 = time.perf_counter()
    if shutil.which("curl"):
        stop_ev = threading.Event()

        def _poll():
            while not stop_ev.wait(5.0):
                if tmp.exists():
                    mb = tmp.stat().st_size / 1e6
                    el = max(time.perf_counter() - t0, 1e-3)
                    print(f"  [download] {name}: {mb:.1f} MB ({mb / el:.1f} MB/s)", flush=True)
                else:
                    print(f"  [download] {name}: connecting...", flush=True)

        poller = threading.Thread(target=_poll, daemon=True)
        poller.start()
        try:
            cmd = [
                "curl", "-fL", "-sS",
                "--retry", "3", "--retry-delay", "2",
                "--connect-timeout", "20", "--max-time", "600",
                "-C", "-", "-o", str(tmp), url,
            ]
            res = subprocess.run(cmd, capture_output=True, text=True)
            if res.returncode != 0:
                if tmp.exists():
                    tmp.unlink()
                raise RuntimeError(f"curl failed ({res.returncode}) for {name}: {res.stderr.strip()}")
        finally:
            stop_ev.set()
            poller.join(timeout=2.0)
    else:
        req = urllib.request.Request(url, headers={"User-Agent": "gnm-uq-now/0.2"})
        next_log = 100.0
        with urllib.request.urlopen(req, timeout=30) as r, open(tmp, "wb") as f:
            total = 0
            while True:
                chunk = r.read(1 << 20)
                if not chunk:
                    break
                f.write(chunk)
                total += len(chunk)
                mb = total / 1e6
                if mb >= next_log:
                    el = max(time.perf_counter() - t0, 1e-3)
                    print(f"  [download] {name}: {mb:.1f} MB ({mb / el:.1f} MB/s)", flush=True)
                    next_log += 100.0
    os.replace(tmp, dest)
    el = max(time.perf_counter() - t0, 1e-3)
    mb = dest.stat().st_size / 1e6
    print(f"  saved {mb:.1f} MB in {el:.1f}s ({mb / el:.1f} MB/s)", flush=True)
    return dest


# ----------------------------------------------------------------------------- Stage 0: NoW split-zip merge & extraction
def _natural_part_key(p: Path):
    nums = re.findall(r"\d+", p.name)
    return tuple(int(x) for x in nums) if nums else (0,)


def _find_case_insensitive(root: Path, candidates: tuple[str, ...]) -> Path | None:
    cand_low = {c.lower() for c in candidates}
    for p in root.rglob("*"):
        if p.is_file() and p.name.lower() in cand_low:
            return p
    return None


def _locate_now_dataset_archive(raw_dir: Path) -> tuple[str, list[Path]]:
    """Returns ('single', [zip]) or ('split', [part1, part2, ...]) for NoWDataset.zip."""
    files = sorted([p for p in raw_dir.rglob("*") if p.is_file()], key=lambda p: p.name.lower())
    # Look for exact/near single zip first (excluding scans zips)
    for p in files:
        nl = p.name.lower()
        if "scan" in nl:
            continue
        if nl in ("nowdataset.zip", "now_dataset.zip"):
            if p.stat().st_size > 100_000:
                return "single", [p]

    # Look for split parts: .zip.001..010, .zip.part01, .z01..z09 + .zip, etc.
    part_pat = re.compile(r"(now.*dataset.*\.zip\.(?:part)?\d+)$", re.IGNORECASE)
    parts = [p for p in files if part_pat.search(p.name)]
    if len(parts) >= 2:
        parts.sort(key=_natural_part_key)
        return "split", parts

    # Generic fallback: any .zip.001 style parts not mentioning scan
    gen_pat = re.compile(r"\.zip\.(?:part)?(\d+)$", re.IGNORECASE)
    parts = [p for p in files if gen_pat.search(p.name) and "scan" not in p.name.lower()]
    if len(parts) >= 2:
        parts.sort(key=_natural_part_key)
        return "split", parts

    # Split-zip style: .z01, .z02, ... + .zip
    z_pat = re.compile(r"\.z(\d+)$", re.IGNORECASE)
    zparts = [p for p in files if z_pat.search(p.name) and "scan" not in p.name.lower()]
    if zparts:
        zparts.sort(key=_natural_part_key)
        tail = [p for p in files if p.suffix.lower() == ".zip" and "scan" not in p.name.lower()]
        if tail:
            return "split", zparts + [tail[0]]

    # Last fallback: single large .zip > 1 GB
    big = [p for p in files if p.suffix.lower() == ".zip" and "scan" not in p.name.lower() and p.stat().st_size > 1e9]
    if big:
        return "single", [big[0]]

    listing = "\n  ".join(f"{p.relative_to(raw_dir)} ({p.stat().st_size / 1e6:.1f} MB)" for p in files)
    raise FileNotFoundError(
        f"Could not find NoWDataset.zip or split parts in {raw_dir}.\nFiles found:\n  {listing or '(empty)'}"
    )


def _extract_archive_with_fallback(zip_path: Path, out_dir: Path) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    try:
        with zipfile.ZipFile(zip_path, "r") as zf:
            zf.extractall(out_dir)
    except zipfile.BadZipFile:
        if shutil.which("7z"):
            subprocess.check_call(["7z", "x", "-y", f"-o{out_dir}", str(zip_path)])
        else:
            raise


def _parse_val_list(val_txt: Path) -> list[str]:
    rels = []
    for raw in val_txt.read_text(encoding="utf-8", errors="ignore").splitlines():
        s = raw.strip().replace("\\", "/")
        if not s:
            continue
        if s.startswith("./"):
            s = s[2:]
        rels.append(s.lstrip("/"))
    return rels


def _verify_now_val_dir(val_dir: Path, rels: list[str]) -> dict:
    img_root = val_dir / "iphone_pictures"
    bbx_root = val_dir / "detected_face"
    scan_root = val_dir / "scans"
    lmk_root = val_dir / "scans_lmks_onlypp"

    missing_imgs = [r for r in rels if not (img_root / r).exists()]
    missing_bbx = [r for r in rels if not (bbx_root / Path(r).with_suffix(".npy")).exists()]
    scans = {}
    for p in scan_root.rglob("*.obj"):
        subj = p.parent.name if p.parent != scan_root else p.stem
        scans[subj] = p
    lmks = {}
    for p in lmk_root.rglob("*.pp"):
        subj = p.parent.name if p.parent != lmk_root else p.stem
        lmks[subj] = p
    subjects = sorted({r.split("/")[0] for r in rels})
    # Also support flat scan naming if subject folder not nested
    scan_by_subj = {}
    lmk_by_subj = {}
    for s in subjects:
        cand_s = [p for p in scan_root.rglob("*.obj") if s in p.parts or s in p.stem]
        cand_l = [p for p in lmk_root.rglob("*.pp") if s in p.parts or s in p.stem]
        if cand_s:
            scan_by_subj[s] = sorted(cand_s)[0]
        if cand_l:
            lmk_by_subj[s] = sorted(cand_l)[0]
    return dict(
        n_expected=len(rels),
        n_missing_imgs=len(missing_imgs),
        n_missing_bbx=len(missing_bbx),
        n_subjects=len(subjects),
        n_scans_matched=len(scan_by_subj),
        n_lmks_matched=len(lmk_by_subj),
        subjects=subjects,
        scan_by_subj={k: str(v) for k, v in scan_by_subj.items()},
        lmk_by_subj={k: str(v) for k, v in lmk_by_subj.items()},
        missing_imgs_sample=missing_imgs[:5],
        missing_bbx_sample=missing_bbx[:5],
    )


def prepare_now_val_data(raw_dir: Path, cache_dir: Path, workdir: Path) -> tuple[Path, list[str], dict]:
    """Merges split NoWDataset.zip if needed, extracts ONLY validation assets, caches compact tar."""
    raw_dir, cache_dir, workdir = Path(raw_dir), Path(cache_dir), Path(workdir)
    val_dir = workdir / "now_val"
    tar_path = cache_dir / "now_val_352.tar"
    ready_flag = cache_dir / "now_val_352.tar.ready"

    # Fast reload from compact Drive tar cache
    if tar_path.exists() and ready_flag.exists():
        if not (val_dir / "imagepathsvalidation.txt").exists():
            t0 = time.perf_counter()
            val_dir.mkdir(parents=True, exist_ok=True)
            with tarfile.open(tar_path, "r") as tf:
                tf.extractall(val_dir)
            print(f"[cache] untarred {tar_path.name} ({tar_path.stat().st_size / 1e6:.1f} MB) in {time.perf_counter() - t0:.1f}s",
                  flush=True)
        rels = _parse_val_list(val_dir / "imagepathsvalidation.txt")
        info = _verify_now_val_dir(val_dir, rels)
        if info["n_missing_imgs"] == 0 and info["n_missing_bbx"] == 0 and info["n_scans_matched"] == info["n_subjects"]:
            print(f"[cache] NoW val ready: {len(rels)} imgs, {info['n_subjects']} subjects, "
                  f"{info['n_scans_matched']} scans, {info['n_lmks_matched']} pp", flush=True)
            return val_dir, rels, info
        print(f"[warn] cached tar incomplete ({info}); rebuilding from raw_dir", flush=True)

    # Otherwise build from raw_dir
    if not raw_dir.exists():
        raise FileNotFoundError(f"raw_dir does not exist: {raw_dir}")
    val_txt = _find_case_insensitive(raw_dir, ("imagepathsvalidation.txt",))
    scans_zip = _find_case_insensitive(raw_dir, ("scans.zip",))
    lmks_zip = _find_case_insensitive(raw_dir, ("scanslmksonlypp.zip", "scans_lmks_onlypp.zip"))
    if val_txt is None or scans_zip is None or lmks_zip is None:
        found = [str(p.relative_to(raw_dir)) for p in raw_dir.rglob("*") if p.is_file()]
        raise FileNotFoundError(
            f"Missing required files in {raw_dir} "
            f"(val_txt={val_txt}, scans_zip={scans_zip}, lmks_zip={lmks_zip}). Found: {found}"
        )

    rels = _parse_val_list(val_txt)
    print(f"[Stage 0] parsed {len(rels)} validation entries from {val_txt.name}", flush=True)
    if val_dir.exists():
        shutil.rmtree(val_dir)
    val_dir.mkdir(parents=True, exist_ok=True)
    shutil.copy2(val_txt, val_dir / "imagepathsvalidation.txt")

    kind, parts = _locate_now_dataset_archive(raw_dir)
    tmp_zip = None
    if kind == "single":
        archive_path = parts[0]
        print(f"[Stage 0] using single archive {archive_path.name} ({archive_path.stat().st_size / 1e9:.2f} GB)", flush=True)
    else:
        tmp_zip = workdir / "tmp_NoWDataset.zip"
        t0 = time.perf_counter()
        total_b = sum(p.stat().st_size for p in parts)
        print(f"[Stage 0] stream-merging {len(parts)} split parts ({total_b / 1e9:.2f} GB) -> {tmp_zip.name}", flush=True)
        with open(tmp_zip, "wb") as out:
            for pi, part in enumerate(parts, 1):
                with open(part, "rb") as src:
                    while True:
                        buf = src.read(16 << 20)
                        if not buf:
                            break
                        out.write(buf)
                print(f"  merged part {pi}/{len(parts)}: {part.name}", flush=True)
        print(f"  merge finished in {time.perf_counter() - t0:.1f}s", flush=True)
        archive_path = tmp_zip

    # Build lookup sets by normalized lowercase suffix
    want_img = {f"iphone_pictures/{r}".lower(): r for r in rels}
    want_bbx = {f"detected_face/{str(Path(r).with_suffix('.npy')).replace(os.sep, '/')}".lower(): str(Path(r).with_suffix(".npy")).replace(os.sep, "/") for r in rels}
    # Also allow matching by bare 3-segment relative path inside archive
    want_img_bare = {r.lower(): r for r in rels}
    want_bbx_bare = {str(Path(r).with_suffix(".npy")).replace(os.sep, "/").lower(): str(Path(r).with_suffix(".npy")).replace(os.sep, "/") for r in rels}

    t0 = time.perf_counter()
    ext_img = ext_bbx = 0
    try:
        try:
            zf = zipfile.ZipFile(archive_path, "r")
        except zipfile.BadZipFile:
            print("[Stage 0] BadZipFile; attempting fallback extraction via 7z/zip -FF", flush=True)
            if shutil.which("zip") and tmp_zip is not None:
                fixed = workdir / "tmp_NoWDataset_fixed.zip"
                subprocess.check_call(["zip", "-FF", str(archive_path), "--out", str(fixed)], input=b"y\n")
                zf = zipfile.ZipFile(fixed, "r")
                archive_path = fixed
            elif shutil.which("7z"):
                raw_ext = workdir / "tmp_now_7z"
                raw_ext.mkdir(parents=True, exist_ok=True)
                subprocess.check_call(["7z", "x", "-y", f"-o{raw_ext}", str(archive_path)])
                zf = None
                for p in raw_ext.rglob("*"):
                    if not p.is_file():
                        continue
                    pl = str(p.relative_to(raw_ext)).replace("\\", "/").lower()
                    for key, rel in want_img.items():
                        if pl.endswith(key):
                            dst = val_dir / "iphone_pictures" / rel
                            dst.parent.mkdir(parents=True, exist_ok=True)
                            shutil.move(str(p), str(dst)); ext_img += 1; break
                    else:
                        for key, rel in want_bbx.items():
                            if pl.endswith(key):
                                dst = val_dir / "detected_face" / rel
                                dst.parent.mkdir(parents=True, exist_ok=True)
                                shutil.move(str(p), str(dst)); ext_bbx += 1; break
                shutil.rmtree(raw_ext, ignore_errors=True)
            else:
                raise
        if zf is not None:
            with zf:
                for info in zf.infolist():
                    if info.is_dir():
                        continue
                    nm = info.filename.replace("\\", "/")
                    nml = nm.lower()
                    matched_dst = None
                    if "iphone_pictures/" in nml:
                        suf = nml.split("iphone_pictures/", 1)[1]
                        if suf in want_img_bare:
                            matched_dst = val_dir / "iphone_pictures" / want_img_bare[suf]
                            ext_img += 1
                    elif "detected_face/" in nml:
                        suf = nml.split("detected_face/", 1)[1]
                        if suf in want_bbx_bare:
                            matched_dst = val_dir / "detected_face" / want_bbx_bare[suf]
                            ext_bbx += 1
                    elif nml in want_img_bare:
                        matched_dst = val_dir / "iphone_pictures" / want_img_bare[nml]
                        ext_img += 1
                    elif nml in want_bbx_bare:
                        matched_dst = val_dir / "detected_face" / want_bbx_bare[nml]
                        ext_bbx += 1
                    if matched_dst is not None:
                        matched_dst.parent.mkdir(parents=True, exist_ok=True)
                        with zf.open(info, "r") as src, open(matched_dst, "wb") as out:
                            shutil.copyfileobj(src, out, length=1 << 20)
    finally:
        # Immediately reclaim 5.24 GB local disk
        if tmp_zip is not None and tmp_zip.exists():
            tmp_zip.unlink()
            print("[Stage 0] deleted temporary merged zip to reclaim disk", flush=True)
        fixed_p = workdir / "tmp_NoWDataset_fixed.zip"
        if fixed_p.exists():
            fixed_p.unlink()

    print(f"[Stage 0] extracted {ext_img} val images & {ext_bbx} bboxes in {time.perf_counter() - t0:.1f}s", flush=True)

    _extract_archive_with_fallback(scans_zip, val_dir / "scans")
    _extract_archive_with_fallback(lmks_zip, val_dir / "scans_lmks_onlypp")

    ver = _verify_now_val_dir(val_dir, rels)
    print(f"[Stage 0] verify: imgs={ver['n_expected'] - ver['n_missing_imgs']}/{ver['n_expected']} "
          f"bbx={ver['n_expected'] - ver['n_missing_bbx']}/{ver['n_expected']} "
          f"subjects={ver['n_subjects']} scans={ver['n_scans_matched']} pp={ver['n_lmks_matched']}", flush=True)
    if ver["n_missing_imgs"] > 0 or ver["n_missing_bbx"] > 0 or ver["n_scans_matched"] == 0 or ver["n_lmks_matched"] == 0:
        raise RuntimeError(f"NoW extraction incomplete: {ver}")

    # Atomic compact tar cache on Drive
    cache_dir.mkdir(parents=True, exist_ok=True)
    tmp_tar = tar_path.with_suffix(".tmp.tar")
    t0 = time.perf_counter()
    with tarfile.open(tmp_tar, "w") as tf:
        for item in sorted(val_dir.iterdir()):
            tf.add(item, arcname=item.name)
    os.replace(tmp_tar, tar_path)
    ready_flag.write_text(json.dumps(ver, indent=1), encoding="utf-8")
    print(f"[Stage 0] cached {tar_path} ({tar_path.stat().st_size / 1e6:.1f} MB) in {time.perf_counter() - t0:.1f}s",
          flush=True)
    return val_dir, rels, ver


# ----------------------------------------------------------------------------- GLR LiteRT GPU/CPU Runner
def crop_square_roi(img: np.ndarray, box_xyxy, out_size: int = 448, expansion: float = 0.2):
    x0, y0, x1, y1 = box_xyxy
    cx, cy = 0.5 * (x0 + x1), 0.5 * (y0 + y1)
    side = max(x1 - x0, y1 - y0, 1.0) * (1.0 + expansion)
    sx0, sy0, sx1, sy1 = cx - 0.5 * side, cy - 0.5 * side, cx + 0.5 * side, cy + 0.5 * side
    scale = out_size / side
    H, W = img.shape[:2]
    src_x0, src_y0 = int(np.floor(sx0)), int(np.floor(sy0))
    src_x1, src_y1 = int(np.ceil(sx1)), int(np.ceil(sy1))
    canvas = np.zeros((src_y1 - src_y0, src_x1 - src_x0, 3), dtype=np.uint8)
    ix0, iy0 = max(src_x0, 0), max(src_y0, 0)
    ix1, iy1 = min(src_x1, W), min(src_y1, H)
    if ix1 > ix0 and iy1 > iy0:
        canvas[iy0 - src_y0:iy1 - src_y0, ix0 - src_x0:ix1 - src_x0] = img[iy0:iy1, ix0:ix1]
    crop = Image.fromarray(canvas).resize(
        (out_size, out_size), Image.Resampling.BILINEAR,
        box=(sx0 - src_x0, sy0 - src_y0, sx1 - src_x0, sy1 - src_y0),
    )
    return np.ascontiguousarray(np.asarray(crop, dtype=np.uint8)), (sx0, sy0, scale)


def load_now_bbox(npy_path: Path, W: int, H: int) -> tuple[float, float, float, float]:
    raw = np.load(npy_path, allow_pickle=True, encoding="latin1")
    if raw.ndim == 0 and isinstance(raw.item(), dict):
        d = raw.item()
        box = (float(d["left"]), float(d["top"]), float(d["right"]), float(d["bottom"]))
    else:
        arr = np.asarray(raw, dtype=np.float64).reshape(-1)
        if arr.size >= 4:
            box = (float(arr[0]), float(arr[1]), float(arr[2]), float(arr[3]))
        else:
            box = (0.0, 0.0, float(W), float(H))
    return box


class SlowCpuAbortError(RuntimeError):
    """Raised when a GPU runtime silently falls back to slow CPU inference."""


_TFL_GELU_REGISTERED = False


def _convert_tflite_to_onnx(model_path: Path) -> Path:
    """Losslessly converts a TFLite ViT model (incl. TFL_GELU) to ONNX + external data.

    Skips tf2onnx's high-memory deepcopy optimizer to stay safely inside 12 GB Colab RAM.
    """
    global _TFL_GELU_REGISTERED
    model_path = Path(model_path)
    onnx_path = model_path.with_suffix(".onnx")
    data_path = onnx_path.with_name(onnx_path.name + ".data")
    if (onnx_path.exists() and data_path.exists()
            and onnx_path.stat().st_size > 0 and data_path.stat().st_size > 0):
        print(f"[ONNX] using cached {onnx_path.name} ({data_path.stat().st_size / 1e6:.1f} MB data)", flush=True)
        return onnx_path

    os.environ["TF2ONNX_CATCH_ERRORS"] = "FALSE"
    import onnx
    import tensorflow as tf
    from tf2onnx import tfonnx, utils
    from tf2onnx.handler import tf_op

    if not _TFL_GELU_REGISTERED:
        @tf_op("TFL_GELU")
        class TflGelu:  # pylint: disable=unused-variable
            @classmethod
            def version_9(cls, ctx, node, **kwargs):
                approx = bool(node.get_attr_value("approximate", False))
                x = node.input[0]
                out = node.output[0]
                out_shape = ctx.get_shape(out)
                out_dtype = ctx.get_dtype(out)
                np_dt = np.float16 if ctx.get_dtype(x) == 10 else np.float32
                half = ctx.make_const(utils.make_name("gelu_half"), np.array(0.5, dtype=np_dt)).output[0]
                one = ctx.make_const(utils.make_name("gelu_one"), np.array(1.0, dtype=np_dt)).output[0]
                ctx.remove_node(node.name)
                if approx:
                    c0 = ctx.make_const(utils.make_name("gelu_c0"), np.array(0.044715, dtype=np_dt)).output[0]
                    c1 = ctx.make_const(utils.make_name("gelu_c1"), np.array(np.sqrt(2.0 / np.pi), dtype=np_dt)).output[0]
                    x2 = ctx.make_node("Mul", [x, x]).output[0]
                    x3 = ctx.make_node("Mul", [x2, x]).output[0]
                    t1 = ctx.make_node("Mul", [c0, x3]).output[0]
                    t2 = ctx.make_node("Add", [x, t1]).output[0]
                    t3 = ctx.make_node("Mul", [c1, t2]).output[0]
                    p1 = ctx.make_node("Add", [one, ctx.make_node("Tanh", [t3]).output[0]]).output[0]
                else:
                    is2 = ctx.make_const(utils.make_name("gelu_is2"), np.array(1.0 / np.sqrt(2.0), dtype=np_dt)).output[0]
                    er = ctx.make_node("Erf", [ctx.make_node("Mul", [x, is2]).output[0]]).output[0]
                    p1 = ctx.make_node("Add", [one, er]).output[0]
                hx = ctx.make_node("Mul", [half, x]).output[0]
                ctx.make_node("Mul", [hx, p1], outputs=[out], shapes=[out_shape], dtypes=[out_dtype])

        _TFL_GELU_REGISTERED = True

    t0 = time.perf_counter()
    tmp_onnx = onnx_path.with_suffix(".tmp.onnx")
    if data_path.exists():
        data_path.unlink()
    if tmp_onnx.exists():
        tmp_onnx.unlink()
    print(f"[ONNX] converting {model_path.name} -> {onnx_path.name} (+ {data_path.name}) ...", flush=True)
    try:
        with tf.Graph().as_default() as tf_g:
            g = tfonnx.process_tf_graph(tf_g, tflite_path=str(model_path), opset=17)
            proto = g.make_model(model_path.stem)
        onnx.save_model(
            proto, str(tmp_onnx),
            save_as_external_data=True,
            all_tensors_to_one_file=True,
            location=data_path.name,
        )
        del proto, g
        gc.collect()
        os.replace(tmp_onnx, onnx_path)
    except Exception:
        for p_clean in (tmp_onnx, data_path):
            if p_clean.exists():
                p_clean.unlink()
        raise
    print(f"[ONNX] converted in {time.perf_counter() - t0:.1f}s "
          f"(onnx={onnx_path.stat().st_size / 1e6:.2f} MB, data={data_path.stat().st_size / 1e6:.1f} MB)",
          flush=True)
    return onnx_path


class GLRRunner:
    """GLR runner: ONNXRuntime(CUDA) -> LiteRT GPU -> GPU|CPU -> CPU -> Interpreter fallback."""

    def __init__(self, model_path: Path, meta_path: Path,
                 accelerator: str = "auto", num_threads: int | None = None,
                 allow_slow_cpu: bool = False):
        meta = json.loads(Path(meta_path).read_text(encoding="utf-8"))
        lm_meta = meta["signatures"][0]["tasks"][0]["landmarks"]
        self.landmark_indices = np.array(lm_meta["landmark_indices"], dtype=np.int32)
        self.exp_factor = float(meta["roi_info"]["expansion_factor"])
        self.roi_size = int(meta["roi_info"]["roi_size"]["width"])
        self._out_xy_key = lm_meta["coordinates_key"]
        self._out_var_key = lm_meta["variances_key"]
        self._threads = int(num_threads or min(os.cpu_count() or 4, 16))
        self._mode = None
        self._model = None
        self._ort_sess = None
        self._ort_in_name = None
        self._ort_out_xy = None
        self._ort_out_var = None
        self._interp = None
        self._in_buf = None
        self._out_bufs = None
        self.backend_label = "uninitialized"
        self.ms_per_pass = float("nan")
        self._allow_slow_cpu = bool(allow_slow_cpu)
        gpu_errors = []

        dummy = np.zeros((1, self.roi_size, self.roi_size, 3), dtype=np.uint8)
        n_lm = len(self.landmark_indices)

        # Tier 0: Native CUDA via ONNXRuntime-GPU (verified <0.001 px parity vs LiteRT CPU on Colab T4)
        if accelerator in ("auto", "gpu"):
            try:
                import onnxruntime as ort
                avail = ort.get_available_providers()
                if "CUDAExecutionProvider" not in avail:
                    raise RuntimeError(f"CUDAExecutionProvider unavailable (available={avail})")
                t0 = time.perf_counter()
                onnx_path = _convert_tflite_to_onnx(Path(model_path))
                sess = ort.InferenceSession(
                    str(onnx_path),
                    providers=["CUDAExecutionProvider", "CPUExecutionProvider"],
                )
                active = sess.get_providers()
                if "CUDAExecutionProvider" not in active:
                    raise RuntimeError(f"CUDAExecutionProvider did not activate (active={active})")
                in_name = sess.get_inputs()[0].name
                outs_meta = sess.get_outputs()
                out_names = [o.name for o in outs_meta]
                xy_name = self._out_xy_key if self._out_xy_key in out_names else None
                var_name = self._out_var_key if self._out_var_key in out_names else None
                warm = sess.run(out_names, {in_name: dummy})
                if not all(np.isfinite(w).all() for w in warm):
                    raise RuntimeError("ONNX warmup returned non-finite values")
                wmap = dict(zip(out_names, warm))
                if xy_name is None:
                    xy_name = next(k for k, v in wmap.items() if v.size == n_lm * 2)
                if var_name is None:
                    var_name = next(k for k, v in wmap.items() if v.size == n_lm)
                self._mode = "onnx"
                self._ort_sess = sess
                self._ort_in_name = in_name
                self._ort_out_xy = xy_name
                self._ort_out_var = var_name
                self.backend_label = "ONNXRuntime(CUDA)"
                print(f"[GLRRunner] ready: {self.backend_label} (init+warmup {time.perf_counter() - t0:.1f}s) "
                      f"active={active}", flush=True)
                self._benchmark_and_guard(dummy[0], gpu_errors)
                return
            except SlowCpuAbortError:
                raise
            except Exception as e:
                print(f"[GLRRunner] ONNXRuntime(CUDA) failed: {e}", flush=True)
                gpu_errors.append(f"ONNXRuntime(CUDA): {e}")
                self._ort_sess = None
        attempts = []
        try:
            from ai_edge_litert import compiled_model as cm
            if accelerator in ("auto", "gpu"):
                attempts.append((
                    "CompiledModel(GPU)",
                    lambda: cm.Options(
                        hardware_accelerators=cm.HardwareAccelerator.GPU,
                        gpu_options=cm.GpuOptions(enforce_f32=True),
                    ),
                    True,
                ))
                attempts.append((
                    "CompiledModel(GPU|CPU)",
                    lambda: cm.Options(
                        hardware_accelerators=cm.HardwareAccelerator.GPU | cm.HardwareAccelerator.CPU,
                        gpu_options=cm.GpuOptions(enforce_f32=True),
                        cpu_options=cm.CpuOptions(num_threads=self._threads),
                    ),
                    True,
                ))
            attempts.append((
                f"CompiledModel(CPU,{self._threads}t)",
                lambda: cm.Options(
                    hardware_accelerators=cm.HardwareAccelerator.CPU,
                    cpu_options=cm.CpuOptions(num_threads=self._threads),
                ),
                False,
            ))
        except Exception as e:
            print(f"[GLRRunner] CompiledModel unavailable ({e}); falling back to Interpreter", flush=True)

        for label, opts_fn, check_gpu in attempts:
            m = None
            try:
                t0 = time.perf_counter()
                m = cm.CompiledModel.from_file(str(model_path), options=opts_fn())
                sigs = m.get_signature_list()
                sig = "serving_default" if "serving_default" in sigs else next(iter(sigs.keys()))
                in_name = sigs[sig]["inputs"][0]
                out_det = m.get_output_tensor_details(sig)
                in_buf = {in_name: m.create_input_buffer_by_name(sig, in_name)}
                out_bufs = {k: m.create_output_buffer_by_name(sig, k)
                            for k in (self._out_xy_key, self._out_var_key)}
                out_layouts = {
                    k: (tuple(int(x) for x in out_det[k]["shape"]), np.dtype(out_det[k]["dtype"]))
                    for k in (self._out_xy_key, self._out_var_key)
                }
                in_buf[in_name].write(dummy)
                m.run_by_name(sig, in_buf, out_bufs)
                xy_sh, xy_dt = out_layouts[self._out_xy_key]
                vr_sh, vr_dt = out_layouts[self._out_var_key]
                xy0 = out_bufs[self._out_xy_key].read(int(np.prod(xy_sh)), xy_dt).reshape(xy_sh)
                vr0 = out_bufs[self._out_var_key].read(int(np.prod(vr_sh)), vr_dt).reshape(vr_sh)
                if not (np.isfinite(xy0).all() and np.isfinite(vr0).all()):
                    raise RuntimeError("warmup returned non-finite values")
                extra = ""
                if check_gpu:
                    full_fn = getattr(m, "is_non_cpu_fully_accelerated", None)
                    met_fn = getattr(m, "get_delegation_metrics", None)
                    if full_fn is not None:
                        extra += f" fully_non_cpu={full_fn()}"
                    if met_fn is not None:
                        extra += f" metrics={met_fn()}"
                self._mode = "compiled"
                self._model = m
                self._sig = sig
                self._in_name = in_name
                self._in_buf = in_buf
                self._out_bufs = out_bufs
                self._out_layouts = out_layouts
                self.backend_label = label
                print(f"[GLRRunner] ready: {label} (compile+warmup {time.perf_counter() - t0:.1f}s){extra}",
                      flush=True)
                self._benchmark_and_guard(dummy[0], gpu_errors)
                return
            except SlowCpuAbortError:
                raise
            except Exception as e:
                print(f"[GLRRunner] {label} failed: {e}", flush=True)
                gpu_errors.append(f"{label}: {e}")
                if m is not None:
                    try:
                        m.close()
                    except Exception:
                        pass

        from ai_edge_litert.interpreter import Interpreter
        t0 = time.perf_counter()
        interp = Interpreter(model_path=str(model_path), num_threads=self._threads)
        interp.allocate_tensors()
        self._in_idx = interp.get_input_details()[0]["index"]
        outs = {o["name"]: o["index"] for o in interp.get_output_details()}
        self._out_xy_idx = outs[self._out_xy_key]
        self._out_var_idx = outs[self._out_var_key]
        self._interp = interp
        self._mode = "interpreter"
        self.backend_label = f"Interpreter(CPU,{self._threads}t)"
        self.infer(dummy[0])
        print(f"[GLRRunner] ready: {self.backend_label} (init+warmup {time.perf_counter() - t0:.1f}s)", flush=True)
        self._benchmark_and_guard(dummy[0], gpu_errors)

    def _benchmark_and_guard(self, sample_img: np.ndarray, gpu_errors: list[str]) -> None:
        t0 = time.perf_counter()
        self.infer(sample_img)
        self.infer(sample_img)
        self.ms_per_pass = (time.perf_counter() - t0) * 500.0
        print(f"[GLRRunner] benchmark: {self.ms_per_pass:.1f} ms/pass "
              f"(~{2.0 * self.ms_per_pass:.1f} ms/img 2-pass) on {self.backend_label}", flush=True)
        if (torch is not None and torch.cuda.is_available()
                and "GPU" not in self.backend_label
                and "CUDA" not in self.backend_label
                and self.ms_per_pass > 3000.0
                and not self._allow_slow_cpu):
            self.close()
            raise SlowCpuAbortError(
                f"GPU runtime detected, but GLR fell back to slow {self.backend_label} "
                f"({self.ms_per_pass:.0f} ms/pass). Aborting to avoid wasting compute units! "
                f"GPU errors: {gpu_errors}. Pass --allow-slow-cpu to override."
            )

    def infer(self, roi_img: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        x = np.ascontiguousarray(roi_img[None], dtype=np.uint8)
        if self._mode == "onnx":
            xy_raw, vr_raw = self._ort_sess.run(
                [self._ort_out_xy, self._ort_out_var],
                {self._ort_in_name: x},
            )
            xy = xy_raw.reshape(-1, 2).astype(np.float32)
            vr = vr_raw.reshape(-1).astype(np.float32)
        elif self._mode == "compiled":
            self._in_buf[self._in_name].write(x)
            self._model.run_by_name(self._sig, self._in_buf, self._out_bufs)
            xy_sh, xy_dt = self._out_layouts[self._out_xy_key]
            vr_sh, vr_dt = self._out_layouts[self._out_var_key]
            xy = self._out_bufs[self._out_xy_key].read(int(np.prod(xy_sh)), xy_dt).reshape(xy_sh)[0].astype(np.float32)
            vr = self._out_bufs[self._out_var_key].read(int(np.prod(vr_sh)), vr_dt).reshape(vr_sh)[0].reshape(-1).astype(np.float32)
        else:
            self._interp.set_tensor(self._in_idx, x)
            self._interp.invoke()
            xy = self._interp.get_tensor(self._out_xy_idx)[0].astype(np.float32)
            vr = self._interp.get_tensor(self._out_var_idx)[0].reshape(-1).astype(np.float32)
        return xy, np.sqrt(np.maximum(vr, 0.0))

    def close(self) -> None:
        if self._ort_sess is not None:
            self._ort_sess = None
        if self._model is not None:
            try:
                self._model.close()
            except Exception:
                pass
            self._model = None
        self._in_buf = None
        self._out_bufs = None
        self._interp = None
        gc.collect()
        if torch is not None and torch.cuda.is_available():
            torch.cuda.empty_cache()


def run_now_glr(val_dir: Path, rels: list[str], model_path: Path, meta_path: Path,
                ckpt_dir: Path, accelerator: str = "auto", num_threads: int | None = None,
                save_every: int = 10, allow_slow_cpu: bool = False) -> dict:
    ckpt_path = ckpt_dir / "now_glr_vit_large.npz"
    n = len(rels)
    subjects = [r.split("/")[0] for r in rels]
    challenges = [r.split("/")[1] for r in rels]
    subj_uniq = sorted(set(subjects))
    subj_map = {s: i for i, s in enumerate(subj_uniq)}
    subject_ids = np.array([subj_map[s] for s in subjects], dtype=np.int32)
    chal_arr = np.array(challenges)

    if ckpt_path.exists():
        cached = dict(np.load(ckpt_path, allow_pickle=False))
        if cached["coords_roi"].shape[0] == n and ("done_mask" not in cached or bool(cached["done_mask"].all())):
            print(f"[cache] {ckpt_path.name} ({n}/{n} complete)", flush=True)
            return cached
        if cached["coords_roi"].shape[0] == n:
            coords_roi = cached["coords_roi"].copy()
            sigmas_roi = cached["sigmas_roi"].copy()
            done_mask = cached["done_mask"].astype(bool).copy()
            lm_idx = cached["landmark_indices"]
            print(f"[resume] {ckpt_path.name}: {int(done_mask.sum())}/{n} done", flush=True)
        else:
            coords_roi = sigmas_roi = done_mask = lm_idx = None
    else:
        coords_roi = sigmas_roi = done_mask = lm_idx = None

    runner = GLRRunner(model_path, meta_path, accelerator=accelerator,
                       num_threads=num_threads, allow_slow_cpu=allow_slow_cpu)
    try:
        if lm_idx is None:
            lm_idx = runner.landmark_indices
            coords_roi = np.zeros((n, len(lm_idx), 2), dtype=np.float32)
            sigmas_roi = np.zeros((n, len(lm_idx)), dtype=np.float32)
            done_mask = np.zeros(n, dtype=bool)

        img_root = val_dir / "iphone_pictures"
        bbx_root = val_dir / "detected_face"
        exif_fixed = 0
        qc_saved = set()

        def _save():
            atomic_savez(
                ckpt_path,
                coords_roi=coords_roi, sigmas_roi=sigmas_roi,
                landmark_indices=lm_idx, done_mask=done_mask,
                subject_ids=subject_ids, subjects=np.array(subj_uniq),
                challenges=chal_arr, rels=np.array(rels),
            )

        def _load_one(i):
            img_p = img_root / rels[i]
            bbx_p = bbx_root / Path(rels[i]).with_suffix(".npy")
            with Image.open(img_p) as im_raw:
                im = im_raw.convert("RGB")
                W, H = im.size
                box = load_now_bbox(bbx_p, W, H)
                oob = (box[2] > W * 1.05) or (box[3] > H * 1.05) or (box[0] < -W * 0.25) or (box[1] < -H * 0.25)
                fixed = False
                if oob:
                    im_t = ImageOps.exif_transpose(im_raw).convert("RGB")
                    Wt, Ht = im_t.size
                    if (box[2] <= Wt * 1.05) and (box[3] <= Ht * 1.05):
                        im = im_t
                        fixed = True
                arr = np.asarray(im, dtype=np.uint8)
            return i, arr, box, fixed

        todo = np.where(~done_mask)[0].tolist()
        t0 = time.perf_counter()
        newly = 0
        with ThreadPoolExecutor(max_workers=4) as ex:
            for start in range(0, len(todo), 16):
                batch_ids = todo[start:start + 16]
                loaded = {idx: (arr, box, fx) for idx, arr, box, fx in ex.map(_load_one, batch_ids)}
                for pos, i in enumerate(batch_ids):
                    img, box, fx = loaded[i]
                    if fx:
                        exif_fixed += 1
                    roi1, (sx1, sy1, sc1) = crop_square_roi(img, box, runner.roi_size, expansion=0.25)
                    xy1, sig1 = runner.infer(roi1)
                    xy1_img = xy1 / sc1 + np.array([sx1, sy1], dtype=np.float32)
                    ok = np.all(np.isfinite(xy1_img), axis=-1)
                    if ok.sum() >= 10:
                        pts = xy1_img[ok]
                        box2 = (float(pts[:, 0].min()), float(pts[:, 1].min()),
                                float(pts[:, 0].max()), float(pts[:, 1].max()))
                        roi2, (sx2, sy2, sc2) = crop_square_roi(img, box2, runner.roi_size, expansion=runner.exp_factor)
                        xy2, sig2 = runner.infer(roi2)
                        coords_roi[i], sigmas_roi[i] = xy2, sig2
                        qc_img, qc_xy = roi2, xy2
                    else:
                        coords_roi[i], sigmas_roi[i] = xy1, sig1
                        qc_img, qc_xy = roi1, xy1
                    done_mask[i] = True
                    newly += 1
                    ch = challenges[i]
                    if ch not in qc_saved:
                        qc_saved.add(ch)
                        ov = Image.fromarray(qc_img.copy())
                        dr = ImageDraw.Draw(ov)
                        for x_p, y_p in qc_xy[::2]:
                            if np.isfinite(x_p) and np.isfinite(y_p):
                                dr.ellipse((x_p - 1.5, y_p - 1.5, x_p + 1.5, y_p + 1.5), fill=(0, 255, 120))
                        ov.save(ckpt_dir / f"now_glr_overlay_{ch}.png")
                    if newly % 10 == 0 or start + pos + 1 == len(todo):
                        el = time.perf_counter() - t0
                        ms_img = el / newly * 1e3
                        rem = len(todo) - newly
                        eta_m = (rem * ms_img / 1e3) / 60.0
                        print(f"  GLR NoW: {int(done_mask.sum())}/{n} "
                              f"({el:.1f}s, {ms_img:.1f} ms/img, ETA {eta_m:.1f} min, {runner.backend_label})",
                              flush=True)
                    if newly % save_every == 0:
                        _save()
        _save()
        if exif_fixed:
            print(f"[GLR NoW] exif-transposed {exif_fixed} images to match detected_face boxes", flush=True)
    finally:
        runner.close()
        gc.collect()
        print("[GLRRunner] closed cleanly before PyTorch CUDA stages", flush=True)

    return dict(np.load(ckpt_path, allow_pickle=False))


# ----------------------------------------------------------------------------- GNM model & vectorized/CUDA fitting
def load_problem_no_eye(gnm_path: Path, sp_path: Path, lm_full: np.ndarray) -> dict:
    d = np.load(gnm_path)
    sp = np.loadtxt(sp_path)
    names = [str(n) for n in d["vertex_group_names"]]
    G_all = d["vertex_groups"]
    sw_full = d["skinning_weights"][:, lm_full]
    act = sw_full[2:, :].max(axis=0) <= 0.01  # 713 non-eyeball landmarks
    lm_idx = lm_full[act]

    T_all = d["template_vertex_positions"].astype(np.float64)
    B_id_all = d["vertex_identity_basis"].astype(np.float64)
    B_ex_all = d["expression_basis"].astype(np.float64)
    tris_all = d["triangles"].astype(np.int64)

    T = T_all[lm_idx]
    B_id, B_ex = B_id_all[:, lm_idx, :], B_ex_all[:, lm_idx, :]
    B_full = np.concatenate([B_id, B_ex], axis=0)
    G_lm = G_all[:, lm_idx]
    gmasks = {n: G_lm[names.index(n)] > 0.5
              for n in ("skin", "hockey_mask", "upper_lip", "lower_lip",
                        "eyes", "teeth", "tongue", "ears", "nose_region")}

    reg_of7 = np.full(len(lm_idx), len(REGION_NAMES) - 1, dtype=np.int32)
    assigned = np.zeros(len(lm_idx), dtype=bool)
    for r, nm in enumerate(REGION_NAMES[:-1]):
        m = (G_lm[names.index(nm)] > 0.5) & (~assigned)
        reg_of7[m] = r
        assigned |= m

    def sparse_lin(i):
        r = sp[i]
        idx, w = r[0::2].astype(int), r[1::2]
        return (w[:, None] * T_all[idx]).sum(0), np.einsum("j,kjd->dk", w, B_id_all[:, idx])

    lm7_T, lm7_G = [], []
    for si in NOW_LM7_SPARSE_IDX:
        pt, gp = sparse_lin(si)
        lm7_T.append(pt); lm7_G.append(gp)
    lm7_T = np.array(lm7_T)  # (7, 3) meters
    lm7_G = np.array(lm7_G)  # (7, 3, K_id)

    pairs = [(0, 3), (1, 2), (5, 6), ("mid_eye", 4), (0, 5), (3, 6)]
    mc, mG = [], []
    for a, b in pairs:
        if a == "mid_eye":
            pa, ga = 0.5 * (lm7_T[1] + lm7_T[2]), 0.5 * (lm7_G[1] + lm7_G[2])
        else:
            pa, ga = lm7_T[a], lm7_G[a]
        mc.append(pa - lm7_T[b])
        mG.append(ga - lm7_G[b])

    # Outer skin mesh (skin_exterior: 11460 verts, 22636 tris, 0 mouth_sock overlap)
    se_mask = G_all[names.index("skin_exterior")] > 0.5
    se_tri_mask = se_mask[tris_all].all(axis=1)
    se_old_v = np.where(se_mask)[0]
    remap = np.full(len(T_all), -1, dtype=np.int64)
    remap[se_old_v] = np.arange(len(se_old_v), dtype=np.int64)
    se_tris = remap[tris_all[se_tri_mask]]
    hm_full_mask = G_all[names.index("hockey_mask")] > 0.5
    hm_in_se = np.where(hm_full_mask[se_old_v])[0]

    # Precompute incident triangles lookup for exact point-to-triangle distance
    inc_lists = [[] for _ in range(len(se_old_v))]
    for ti, tri in enumerate(se_tris):
        for vi in tri:
            inc_lists[int(vi)].append(ti)
    max_inc = max(len(x) for x in inc_lists)
    se_inc_tris = np.full((len(se_old_v), max_inc), -1, dtype=np.int64)
    for vi, lst in enumerate(inc_lists):
        if lst:
            se_inc_tris[vi, :len(lst)] = lst

    K_id, K_ex = B_id.shape[0], B_ex.shape[0]
    K = K_id + K_ex
    prior_map = np.empty(7 + K, dtype=np.float64)
    prior_map[:6] = 1e-4
    prior_map[6] = 4.0
    prior_map[7:7 + K_id] = 1.0 / (ID_SD ** 2)
    prior_map[7 + K_id:] = 1.0 / (EX_SD ** 2)
    prior_ml = prior_map.copy()
    prior_ml[:3] = 4.0
    prior_ml[3:6] = 25.0

    return dict(
        T=T, Tc=T - T.mean(0), B_id=B_id, B_full=B_full,
        B_flat=np.ascontiguousarray(B_full.reshape(K, -1).T),
        B_x=np.ascontiguousarray(B_full[:, :, 0].T),
        B_y=np.ascontiguousarray(B_full[:, :, 1].T),
        B_z=np.ascontiguousarray(B_full[:, :, 2].T),
        K_id=K_id, K_ex=K_ex, K=K, L=len(lm_idx),
        reg_of7=reg_of7, active_mask=act, n_excluded_eye=int((~act).sum()),
        gmasks=gmasks, Dist=np.linalg.norm(T[:, None] - T[None], axis=-1),
        lm7_T=lm7_T, lm7_G=lm7_G, mc=np.array(mc), mG=np.array(mG),
        prior_map=prior_map, prior_ml=prior_ml, inv_prior_ml=1.0 / prior_ml,
        # Surface mesh data (meters)
        se_T=T_all[se_old_v],
        se_B_id=np.transpose(B_id_all[:, se_old_v, :], (1, 2, 0)).copy(),  # (V_se, 3, K_id)
        se_tris=se_tris, se_inc_tris=se_inc_tris, hm_in_se=hm_in_se,
    )


def compute_lm_weights(y, sig, mode, obs_mask=None):
    sig_safe = np.maximum(sig, 0.25)
    if mode == "bayes":
        w_lm = 1.0 / (sig_safe ** 2)
    elif mode == "gnm":
        raw = 1.0 / (sig_safe ** 2)
        D2 = max(float(np.sum(np.ptp(y, axis=0) ** 2)), 1.0)
        w_lm = (25000.0 / D2) * (raw / np.median(raw)) ** 0.25
    else:
        raise ValueError(mode)
    if obs_mask is not None:
        w_lm = w_lm * obs_mask.astype(np.float64)
    return w_lm, sig_safe


def project_pts(X, R, t, f):
    Xc = X @ R.T + t
    z = np.clip(Xc[:, 2], 0.05, None)
    return np.stack([f * Xc[:, 0] / z + PX_CX, f * Xc[:, 1] / z + PX_CY], axis=-1), Xc, z


def fwd_and_jac(P, R, t, lf, c):
    L, K = P["L"], P["K"]
    f = float(np.exp(lf))
    X = P["Tc"] + (P["B_flat"] @ c).reshape(L, 3)
    pred, Xc, z = project_pts(X, R, t, f)
    invz = 1.0 / z; invz2 = invz * invz
    du_dx, du_dz = f * invz, -f * Xc[:, 0] * invz2
    dv_dy, dv_dz = f * invz, -f * Xc[:, 1] * invz2
    XR = X @ R.T
    J = np.zeros((2 * L, 7 + K))
    J[0::2, 0] = du_dz * XR[:, 1]
    J[1::2, 0] = -dv_dy * XR[:, 2] + dv_dz * XR[:, 1]
    J[0::2, 1] = du_dx * XR[:, 2] - du_dz * XR[:, 0]
    J[1::2, 1] = -dv_dz * XR[:, 0]
    J[0::2, 2] = -du_dx * XR[:, 1]
    J[1::2, 2] = dv_dy * XR[:, 0]
    J[0::2, 3] = du_dx; J[0::2, 5] = du_dz
    J[1::2, 4] = dv_dy; J[1::2, 5] = dv_dz
    J[0::2, 6] = f * Xc[:, 0] * invz
    J[1::2, 6] = f * Xc[:, 1] * invz
    pu0 = du_dx * R[0, 0] + du_dz * R[2, 0]
    pu1 = du_dx * R[0, 1] + du_dz * R[2, 1]
    pu2 = du_dx * R[0, 2] + du_dz * R[2, 2]
    pv0 = dv_dy * R[1, 0] + dv_dz * R[2, 0]
    pv1 = dv_dy * R[1, 1] + dv_dz * R[2, 1]
    pv2 = dv_dy * R[1, 2] + dv_dz * R[2, 2]
    J[0::2, 7:] = pu0[:, None] * P["B_x"] + pu1[:, None] * P["B_y"] + pu2[:, None] * P["B_z"]
    J[1::2, 7:] = pv0[:, None] * P["B_x"] + pv1[:, None] * P["B_y"] + pv2[:, None] * P["B_z"]
    return pred, J


_R_BASE = np.diag([1.0, -1.0, -1.0])
_EULER_GRID = np.stack([
    Rotation.from_euler("ZYX", [roll, yaw, pitch], degrees=True).as_matrix() @ _R_BASE
    for yaw in (-60, -30, 0, 30, 60) for pitch in (-25, 0, 25) for roll in (-25, 0, 25)
], axis=0)


def multi_start_rigid(Tc, y, w_lm, hm, f=1300.0):
    keep = hm & (w_lm > 0)
    if keep.sum() < 6:
        keep = w_lm > 0
    wk = w_lm[keep] / max(float(w_lm[keep].sum()), 1e-12)
    mu_y = (wk[:, None] * y[keep]).sum(0)
    sy = max(float(np.sqrt((wk * ((y[keep] - mu_y) ** 2).sum(1)).sum())), 1.0)
    X0_all = np.einsum("gij,lj->gli", _EULER_GRID, Tc[keep])
    mu_x = (wk[None, :, None] * X0_all[:, :, :2]).sum(1)
    sx = np.sqrt((wk[None, :] * ((X0_all[:, :, :2] - mu_x[:, None, :]) ** 2).sum(2)).sum(1))
    z0 = f * sx / sy
    t0_all = np.stack([
        (mu_y[0] - PX_CX) * z0 / f - mu_x[:, 0],
        (mu_y[1] - PX_CY) * z0 / f - mu_x[:, 1],
        z0 - X0_all[:, :, 2].mean(1),
    ], axis=-1)
    Xc = X0_all + t0_all[:, None, :]
    z = np.clip(Xc[:, :, 2], 0.05, None)
    pu = f * Xc[:, :, 0] / z + PX_CX
    pv = f * Xc[:, :, 1] / z + PX_CY
    errs = np.sum(w_lm[None, keep] * ((y[None, keep, 0] - pu) ** 2 + (y[None, keep, 1] - pv) ** 2), axis=1)
    top3 = np.argsort(errs)[:3]
    w_vec = np.repeat(w_lm * hm.astype(np.float64), 2)
    best = None
    for gi in top3:
        R, t, damp = _EULER_GRID[gi].copy(), t0_all[gi].copy(), 1e-3
        for _ in range(15):
            pred, Xc, z = project_pts(Tc, R, t, f)
            r = (y - pred).reshape(-1)
            invz = 1.0 / z; invz2 = invz * invz
            du_dx, du_dz = f * invz, -f * Xc[:, 0] * invz2
            dv_dy, dv_dz = f * invz, -f * Xc[:, 1] * invz2
            XR = Tc @ R.T
            J = np.zeros((2 * len(Tc), 6))
            J[0::2, 0] = du_dz * XR[:, 1]; J[1::2, 0] = -dv_dy * XR[:, 2] + dv_dz * XR[:, 1]
            J[0::2, 1] = du_dx * XR[:, 2] - du_dz * XR[:, 0]; J[1::2, 1] = -dv_dz * XR[:, 0]
            J[0::2, 2] = -du_dx * XR[:, 1]; J[1::2, 2] = dv_dy * XR[:, 0]
            J[0::2, 3] = du_dx; J[0::2, 5] = du_dz
            J[1::2, 4] = dv_dy; J[1::2, 5] = dv_dz
            Jw = J * w_vec[:, None]
            H = J.T @ Jw; dH = np.maximum(np.diag(H), 1e-6); rhs = Jw.T @ r
            cur = float(np.sum(w_vec * r * r))
            ok = False
            for _ in range(8):
                try:
                    step = np.linalg.solve(H + damp * np.diag(dH), rhs)
                except np.linalg.LinAlgError:
                    damp *= 10.0; continue
                Rn = Rotation.from_rotvec(step[:3]).as_matrix() @ R; tn = t + step[3:6]
                pn, Xcn, _ = project_pts(Tc, Rn, tn, f)
                if np.any(Xcn[:, 2] < 0.05):
                    damp *= 10.0; continue
                rn = (y - pn).reshape(-1)
                if float(np.sum(w_vec * rn * rn)) <= cur:
                    R, t = Rn, tn; damp = max(damp * 0.3, 1e-6); ok = True; break
                damp *= 5.0
            if not ok or np.linalg.norm(step) < 1e-4:
                break
        pred, _, _ = project_pts(Tc, R, t, f)
        err = float(np.sum(w_vec * (y - pred).reshape(-1) ** 2))
        if best is None or err < best[0]:
            best = (err, R, t)
    return best[1], best[2]


def fit_image(P, y, sig, *, mode="bayes", f_init=1300.0, n_iters=25):
    w_lm, sig_safe = compute_lm_weights(y, sig, mode)
    w_vec = np.repeat(w_lm, 2)
    prior = P["prior_map"]
    lf0 = float(np.log(f_init))
    R, t = multi_start_rigid(P["Tc"], y, w_lm, P["gmasks"]["hockey_mask"], f=f_init)
    lf, c, damp = lf0, np.zeros(P["K"], dtype=np.float64), 1e-2
    for _ in range(n_iters):
        pred, J = fwd_and_jac(P, R, t, lf, c)
        r = (y - pred).reshape(-1)
        Jw = J * w_vec[:, None]
        H = J.T @ Jw + np.diag(prior)
        dH = np.maximum(np.diag(H), 1e-6)
        gp = prior * np.concatenate([np.zeros(6), [lf - lf0], c])
        rhs = Jw.T @ r - gp
        cur = 0.5 * float(np.sum(w_vec * r * r) + prior[6] * (lf - lf0) ** 2 + np.sum(prior[7:] * c * c))
        ok, rel = False, 0.0
        for _ in range(10):
            try:
                step = np.linalg.solve(H + damp * np.diag(dH), rhs)
            except np.linalg.LinAlgError:
                damp *= 10.0; continue
            Rn = Rotation.from_rotvec(step[:3]).as_matrix() @ R
            tn = t + step[3:6]
            lfn = float(np.clip(lf + step[6], np.log(250.0), np.log(3500.0)))
            cn = c + step[7:]
            pn, Xcn, _ = project_pts(P["Tc"] + (P["B_flat"] @ cn).reshape(P["L"], 3), Rn, tn, np.exp(lfn))
            if np.any(Xcn[:, 2] < 0.05):
                damp *= 10.0; continue
            rn = (y - pn).reshape(-1)
            val = 0.5 * float(np.sum(w_vec * rn * rn) + prior[6] * (lfn - lf0) ** 2 + np.sum(prior[7:] * cn * cn))
            if val <= cur:
                rel = (cur - val) / max(cur, 1.0)
                R, t, lf, c = Rn, tn, lfn, cn
                damp = max(damp * 0.3, 1e-6); ok = True; break
            damp *= 5.0
        if not ok or np.linalg.norm(step) < 1e-3 or rel < 1e-5:
            break
    pred, J = fwd_and_jac(P, R, t, lf, c)
    resid = y - pred
    dth = np.concatenate([np.zeros(6), [lf - lf0], c])
    return dict(R=R, t=t, lf=lf, c=c, pred=pred, resid=resid, sig=sig_safe, y=y,
                r_lin=resid.reshape(-1) + J @ dth,
                APAt=(J * P["inv_prior_ml"][None, :]) @ J.T,
                hm_rmse=float(np.sqrt(np.mean(resid[P["gmasks"]["hockey_mask"]] ** 2))))


def _stage_problem_torch(P, device):
    dt = torch.float64
    return dict(
        Tc=torch.as_tensor(P["Tc"], dtype=dt, device=device),
        B_flat=torch.as_tensor(P["B_flat"], dtype=dt, device=device),
        B_x=torch.as_tensor(P["B_x"], dtype=dt, device=device),
        B_y=torch.as_tensor(P["B_y"], dtype=dt, device=device),
        B_z=torch.as_tensor(P["B_z"], dtype=dt, device=device),
        Dist=torch.as_tensor(P["Dist"], dtype=dt, device=device),
        reg_of7=torch.as_tensor(P["reg_of7"], dtype=torch.long, device=device),
        prior_map=torch.as_tensor(P["prior_map"], dtype=dt, device=device),
        inv_prior_ml=torch.as_tensor(P["inv_prior_ml"], dtype=dt, device=device),
        L=P["L"], K=P["K"], K_id=P["K_id"],
    )


def _rotvec_to_mat_torch(v):
    B = v.shape[0]
    t2 = (v * v).sum(dim=-1, keepdim=True)
    th = torch.sqrt(torch.clamp(t2, min=1e-24))
    small = t2 < 1e-12
    A = torch.where(small, 1.0 - t2 / 6.0, torch.sin(th) / th).unsqueeze(-1)
    Bm = torch.where(small, 0.5 - t2 / 24.0, (1.0 - torch.cos(th)) / torch.clamp(t2, min=1e-24)).unsqueeze(-1)
    z = torch.zeros(B, dtype=v.dtype, device=v.device)
    vx, vy, vz = v[:, 0], v[:, 1], v[:, 2]
    K = torch.stack([torch.stack([z, -vz, vy], -1), torch.stack([vz, z, -vx], -1), torch.stack([-vy, vx, z], -1)], -2)
    eye = torch.eye(3, dtype=v.dtype, device=v.device).unsqueeze(0).expand(B, 3, 3)
    return eye + A * K + Bm * torch.bmm(K, K)


def _fwd_and_jac_batch_torch(Pt, R, t, lf, c):
    B, L, K = R.shape[0], Pt["L"], Pt["K"]
    f = torch.exp(lf)
    X = Pt["Tc"].unsqueeze(0) + torch.matmul(c, Pt["B_flat"].T).view(B, L, 3)
    XR = torch.bmm(X, R.transpose(1, 2))
    Xc = XR + t.unsqueeze(1)
    z = torch.clamp(Xc[:, :, 2], min=0.05)
    invz = 1.0 / z; invz2 = invz * invz
    fi = f.unsqueeze(1) * invz; fi2 = f.unsqueeze(1) * invz2
    pred = torch.stack([fi * Xc[:, :, 0] + PX_CX, fi * Xc[:, :, 1] + PX_CY], -1)
    du_dx, du_dz = fi, -fi2 * Xc[:, :, 0]
    dv_dy, dv_dz = fi, -fi2 * Xc[:, :, 1]
    J = torch.zeros((B, 2 * L, 7 + K), dtype=R.dtype, device=R.device)
    J[:, 0::2, 0] = du_dz * XR[:, :, 1]; J[:, 1::2, 0] = -dv_dy * XR[:, :, 2] + dv_dz * XR[:, :, 1]
    J[:, 0::2, 1] = du_dx * XR[:, :, 2] - du_dz * XR[:, :, 0]; J[:, 1::2, 1] = -dv_dz * XR[:, :, 0]
    J[:, 0::2, 2] = -du_dx * XR[:, :, 1]; J[:, 1::2, 2] = dv_dy * XR[:, :, 0]
    J[:, 0::2, 3] = du_dx; J[:, 0::2, 5] = du_dz
    J[:, 1::2, 4] = dv_dy; J[:, 1::2, 5] = dv_dz
    J[:, 0::2, 6] = fi * Xc[:, :, 0]; J[:, 1::2, 6] = fi * Xc[:, :, 1]
    pu0 = du_dx * R[:, 0:1, 0] + du_dz * R[:, 2:3, 0]
    pu1 = du_dx * R[:, 0:1, 1] + du_dz * R[:, 2:3, 1]
    pu2 = du_dx * R[:, 0:1, 2] + du_dz * R[:, 2:3, 2]
    pv0 = dv_dy * R[:, 1:2, 0] + dv_dz * R[:, 2:3, 0]
    pv1 = dv_dy * R[:, 1:2, 1] + dv_dz * R[:, 2:3, 1]
    pv2 = dv_dy * R[:, 1:2, 2] + dv_dz * R[:, 2:3, 2]
    J[:, 0::2, 7:] = pu0.unsqueeze(-1) * Pt["B_x"].unsqueeze(0) + pu1.unsqueeze(-1) * Pt["B_y"].unsqueeze(0) + pu2.unsqueeze(-1) * Pt["B_z"].unsqueeze(0)
    J[:, 1::2, 7:] = pv0.unsqueeze(-1) * Pt["B_x"].unsqueeze(0) + pv1.unsqueeze(-1) * Pt["B_y"].unsqueeze(0) + pv2.unsqueeze(-1) * Pt["B_z"].unsqueeze(0)
    return pred, J


def fit_batch_torch(P, coords, sigs, *, mode="bayes", f_init=1300.0, n_iters=25,
                    batch_size=24, device=None, return_lin_mats=False):
    n, L = coords.shape[0], P["L"]
    if device is None:
        t0 = time.perf_counter()
        out_cpu = []
        for i in range(n):
            out_cpu.append(fit_image(P, coords[i].astype(np.float64), sigs[i].astype(np.float64),
                                     mode=mode, f_init=f_init, n_iters=n_iters))
            if n >= 50 and ((i + 1) % 50 == 0 or i + 1 == n):
                print(f"  [fit CPU] {i + 1}/{n} ({time.perf_counter() - t0:.1f}s)", flush=True)
        return out_cpu
    Pt = _stage_problem_torch(P, device)
    hm = P["gmasks"]["hockey_mask"]
    lf0 = float(np.log(f_init))
    lf_min, lf_max = float(np.log(250.0)), float(np.log(3500.0))
    prior = Pt["prior_map"]
    diag_prior = torch.diag(prior).unsqueeze(0)
    d_idx = torch.arange(7 + P["K"], device=device)
    out = []
    for s in range(0, n, batch_size):
        e = min(s + batch_size, n); B = e - s
        y_np = coords[s:e].astype(np.float64); sig_np = sigs[s:e].astype(np.float64)
        R0_l, t0_l, w_l, ss_l = [], [], [], []
        for k in range(B):
            wl, ss = compute_lm_weights(y_np[k], sig_np[k], mode)
            R0, t0 = multi_start_rigid(P["Tc"], y_np[k], wl, hm, f=f_init)
            R0_l.append(R0); t0_l.append(t0); w_l.append(wl); ss_l.append(ss)
        y_t = torch.as_tensor(y_np, dtype=torch.float64, device=device)
        yv = y_t.reshape(B, 2 * L)
        w_vec = torch.as_tensor(np.stack(w_l), dtype=torch.float64, device=device).repeat_interleave(2, dim=1)
        R = torch.as_tensor(np.stack(R0_l), dtype=torch.float64, device=device)
        t = torch.as_tensor(np.stack(t0_l), dtype=torch.float64, device=device)
        lf = torch.full((B,), lf0, dtype=torch.float64, device=device)
        c = torch.zeros((B, P["K"]), dtype=torch.float64, device=device)
        damp = torch.full((B,), 1e-2, dtype=torch.float64, device=device)
        active = torch.ones(B, dtype=torch.bool, device=device)
        for _ in range(n_iters):
            if not active.any():
                break
            ai = torch.where(active)[0]; Ba = int(ai.numel())
            pred, J = _fwd_and_jac_batch_torch(Pt, R[ai], t[ai], lf[ai], c[ai])
            r = yv[ai] - pred.reshape(Ba, 2 * L); wa = w_vec[ai]
            Jw = J * wa.unsqueeze(-1)
            H = torch.bmm(J.transpose(1, 2), Jw) + diag_prior
            dH = torch.clamp(torch.diagonal(H, dim1=-2, dim2=-1), min=1e-6)
            dlf = lf[ai] - lf0
            gp = torch.cat([torch.zeros((Ba, 6), dtype=torch.float64, device=device), dlf.unsqueeze(-1), c[ai]], -1) * prior.unsqueeze(0)
            rhs = torch.bmm(Jw.transpose(1, 2), r.unsqueeze(-1)).squeeze(-1) - gp
            cur = 0.5 * ((wa * r * r).sum(-1) + prior[6] * dlf * dlf + (prior[7:].unsqueeze(0) * c[ai] * c[ai]).sum(-1))
            acc = torch.zeros(Ba, dtype=torch.bool, device=device)
            rel_a = torch.zeros(Ba, dtype=torch.float64, device=device)
            snorm = torch.zeros(Ba, dtype=torch.float64, device=device)
            da = damp[ai]
            for _ in range(10):
                pend = torch.where(~acc)[0]
                if pend.numel() == 0:
                    break
                Hp = H[pend].clone(); Hp[:, d_idx, d_idx] += da[pend].unsqueeze(-1) * dH[pend]
                step, info = torch.linalg.solve_ex(Hp, rhs[pend].unsqueeze(-1))
                step = step.squeeze(-1)
                good_s = (info == 0) & torch.isfinite(step).all(-1)
                ss = torch.where(good_s.unsqueeze(-1), step, torch.zeros_like(step))
                gi = ai[pend]
                Rn = torch.bmm(_rotvec_to_mat_torch(ss[:, :3]), R[gi]); tn = t[gi] + ss[:, 3:6]
                lfn = torch.clamp(lf[gi] + ss[:, 6], lf_min, lf_max); cn = c[gi] + ss[:, 7:]
                Xn = Pt["Tc"].unsqueeze(0) + torch.matmul(cn, Pt["B_flat"].T).view(len(pend), L, 3)
                Xcn = torch.bmm(Xn, Rn.transpose(1, 2)) + tn.unsqueeze(1)
                zn = torch.clamp(Xcn[:, :, 2], min=0.05); fin = torch.exp(lfn).unsqueeze(1) / zn
                pn = torch.stack([fin * Xcn[:, :, 0] + PX_CX, fin * Xcn[:, :, 1] + PX_CY], -1)
                rn = yv[gi] - pn.reshape(len(pend), 2 * L); dlfn = lfn - lf0
                val = 0.5 * ((wa[pend] * rn * rn).sum(-1) + prior[6] * dlfn * dlfn + (prior[7:].unsqueeze(0) * cn * cn).sum(-1))
                ok = good_s & (Xcn[:, :, 2].min(1).values >= 0.05) & (val <= cur[pend])
                if ok.any():
                    ol = torch.where(ok)[0]; op = pend[ol]; og = ai[op]
                    R[og], t[og], lf[og], c[og] = Rn[ol], tn[ol], lfn[ol], cn[ol]
                    rel_a[op] = (cur[op] - val[ol]) / torch.clamp(cur[op], min=1.0)
                    snorm[op] = torch.linalg.norm(ss[ol], dim=-1)
                    da[op] = torch.clamp(da[op] * 0.3, min=1e-6); acc[op] = True
                if (~ok).any():
                    da[pend[torch.where(~ok)[0]]] *= 5.0
            damp[ai] = da; active[ai] = acc & (snorm >= 1e-3) & (rel_a >= 1e-5)
        pred, J = _fwd_and_jac_batch_torch(Pt, R, t, lf, c)
        resid = y_t - pred
        r_np, res_np = pred.cpu().numpy(), resid.cpu().numpy()
        R_np, t_np, lf_np, c_np = R.cpu().numpy(), t.cpu().numpy(), lf.cpu().numpy(), c.cpu().numpy()
        rl_np = ap_np = None
        if return_lin_mats:
            dth = torch.cat([torch.zeros((B, 6), dtype=torch.float64, device=device), (lf - lf0).unsqueeze(-1), c], -1)
            rl_np = (resid.reshape(B, 2 * L) + torch.bmm(J, dth.unsqueeze(-1)).squeeze(-1)).cpu().numpy()
            ap_np = torch.bmm(J * Pt["inv_prior_ml"].view(1, 1, -1), J.transpose(1, 2)).cpu().numpy()
        for k in range(B):
            item = dict(R=R_np[k], t=t_np[k], lf=float(lf_np[k]), c=c_np[k], pred=r_np[k], resid=res_np[k],
                        sig=ss_l[k], y=y_np[k], hm_rmse=float(np.sqrt(np.mean(res_np[k, hm] ** 2))))
            if return_lin_mats:
                item["r_lin"] = rl_np[k]; item["APAt"] = ap_np[k]
            out.append(item)
        if device.type == "cuda":
            torch.cuda.empty_cache()
    return out


def se_kernel(D, ell):
    return np.exp(-0.5 * (D / ell) ** 2)


def fit_eb(P, lins, *, per_region, with_corr, init_s=None, init_corr=None, maxiter=50,
           device=None, chunk_size=12):
    n_s = len(REGION_NAMES) if per_region else 1
    D, m = P["Dist"], P["L"]
    reg_of = P["reg_of7"] if per_region else np.zeros(m, dtype=np.int32)
    x0 = np.zeros(n_s + (2 if with_corr else 0))
    if init_s is not None:
        x0[:n_s] = np.log(np.clip(np.asarray(init_s)[:n_s] if per_region else np.array([init_s[0]]), 0.12, 9.0))
    bounds = [(np.log(0.1), np.log(10.0))] * n_s
    if with_corr:
        r0, e0 = init_corr if init_corr is not None else (0.45, 0.009)
        r0 = float(np.clip(r0, 0.02, 0.98))
        x0[n_s] = np.log(r0 / (1.0 - r0)); x0[n_s + 1] = np.log(np.clip(e0, 0.0025, 0.07))
        bounds += [(-6.0, 6.0), (np.log(0.002), np.log(0.08))]

    if device is not None:
        N_eb = len(lins)
        D2_t = torch.as_tensor(D * D, dtype=torch.float64, device=device)
        eye_m = torch.eye(m, dtype=torch.float64, device=device)
        reg_t = torch.as_tensor(reg_of, dtype=torch.long, device=device)
        APAt_all = torch.as_tensor(np.stack([x["APAt"] for x in lins]), dtype=torch.float64, device=device)
        rlin_all = torch.as_tensor(np.stack([x["r_lin"] for x in lins]), dtype=torch.float64, device=device)
        sig_all = torch.as_tensor(np.stack([x["sig"] for x in lins]), dtype=torch.float64, device=device)
        d_idx = torch.arange(2 * m, device=device)
        idx_m = torch.arange(m, device=device)

        def pack_t(th):
            log_s = th[:n_s]
            s_t = torch.as_tensor(np.exp(log_s), dtype=torch.float64, device=device)
            if with_corr:
                rho = float(1.0 / (1.0 + np.exp(-np.clip(th[n_s], -12.0, 12.0))))
                ell = float(np.exp(th[n_s + 1]))
                Kmat = torch.exp(-0.5 * D2_t / (ell * ell))
                Cmat = (1.0 - rho) * eye_m + rho * Kmat
                KmI = Kmat - eye_m; dK_dl = Kmat * (D2_t / (ell * ell))
            else:
                rho, ell = 0.0, 0.01
            total = 0.0; gs_acc = torch.zeros(n_s, dtype=torch.float64, device=device); g_rho = 0.0; g_ell = 0.0
            for a in range(0, N_eb, chunk_size):
                b = min(a + chunk_size, N_eb)
                sv = sig_all[a:b] * s_t[reg_t].unsqueeze(0)
                M = APAt_all[a:b].clone()
                if with_corr:
                    Sp = sv.unsqueeze(2) * Cmat.unsqueeze(0) * sv.unsqueeze(1)
                    M[:, 0::2, 0::2] += Sp; M[:, 1::2, 1::2] += Sp
                else:
                    sv2 = sv * sv
                    M[:, 2 * idx_m, 2 * idx_m] += sv2; M[:, 2 * idx_m + 1, 2 * idx_m + 1] += sv2
                M[:, d_idx, d_idx] += 1e-6
                Lc, info = torch.linalg.cholesky_ex(M)
                if bool((info != 0).any()):
                    return 1e18, np.zeros_like(th)
                rv = rlin_all[a:b]
                alpha = torch.cholesky_solve(rv.unsqueeze(-1), Lc).squeeze(-1)
                ld = 2.0 * torch.log(torch.diagonal(Lc, dim1=-2, dim2=-1)).sum(-1)
                total += 0.5 * float((ld + (rv * alpha).sum(-1)).sum().item())
                Minv = torch.cholesky_inverse(Lc)
                G = 0.5 * (Minv - alpha.unsqueeze(-1) * alpha.unsqueeze(-2))
                Gp = G[:, 0::2, 0::2] + G[:, 1::2, 1::2]
                if with_corr:
                    gs = 2.0 * (Gp * Sp).sum(-1)
                    Gp_sv = Gp * (sv.unsqueeze(2) * sv.unsqueeze(1))
                    g_rho += float((Gp_sv * KmI.unsqueeze(0)).sum().item()) * rho * (1.0 - rho)
                    g_ell += float((Gp_sv * (rho * dK_dl).unsqueeze(0)).sum().item())
                else:
                    gs = 2.0 * torch.diagonal(Gp, dim1=-2, dim2=-1) * (sv * sv)
                if per_region:
                    gs_acc.index_add_(0, reg_t, gs.sum(0))
                else:
                    gs_acc[0] += gs.sum()
            grad = np.zeros_like(th)
            grad[:n_s] = gs_acc.cpu().numpy() + 2e-2 * log_s
            if with_corr:
                grad[n_s] = g_rho; grad[n_s + 1] = g_ell
            return total + 1e-2 * float(np.sum(log_s ** 2)), grad

        res = optimize.minimize(pack_t, x0, method="L-BFGS-B", jac=True, bounds=bounds,
                                options=dict(maxiter=maxiter, ftol=1e-5))
        del APAt_all, rlin_all, sig_all, D2_t, eye_m, reg_t
        if device.type == "cuda":
            torch.cuda.empty_cache()
    else:
        def pack_c(th):
            log_s = th[:n_s]; s_reg = np.exp(log_s)
            if with_corr:
                rho = float(1.0 / (1.0 + np.exp(-np.clip(th[n_s], -12, 12))))
                ell = float(np.exp(th[n_s + 1]))
                Kmat = se_kernel(D, ell)
                Cmat = (1.0 - rho) * np.eye(m) + rho * Kmat
                dK_dl = Kmat * (D / ell) ** 2
            else:
                rho, ell = 0.0, 0.01
            total, grad = 0.0, np.zeros_like(th)
            for lin in lins:
                sv = lin["sig"] * s_reg[reg_of]
                Sp = (sv[:, None] * Cmat * sv[None, :]) if with_corr else np.diag(sv ** 2)
                M = lin["APAt"].copy()
                M[0::2, 0::2] += Sp; M[1::2, 1::2] += Sp; M[np.diag_indices_from(M)] += 1e-6
                cf, info = lapack.dpotrf(M, lower=1, overwrite_a=0)
                if info != 0:
                    return 1e18, np.zeros_like(th)
                rv = lin["r_lin"]
                alpha, info = lapack.dpotrs(cf, rv, lower=1)
                if info != 0:
                    return 1e18, np.zeros_like(th)
                total += 0.5 * (2.0 * float(np.log(np.diag(cf)).sum()) + float(rv @ alpha))
                inv_l, info = lapack.dpotri(cf, lower=1, overwrite_c=1)
                if info != 0:
                    return 1e18, np.zeros_like(th)
                Minv = np.tril(inv_l) + np.tril(inv_l, -1).T
                G = 0.5 * (Minv - np.outer(alpha, alpha))
                Gp = G[0::2, 0::2] + G[1::2, 1::2]
                if with_corr:
                    gs = 2.0 * (Gp * Sp).sum(axis=1)
                    if per_region:
                        np.add.at(grad[:n_s], reg_of, gs)
                    else:
                        grad[0] += float(gs.sum())
                    osv = sv[:, None] * sv[None, :]
                    grad[n_s] += float(np.sum(Gp * osv * (Kmat - np.eye(m)))) * rho * (1 - rho)
                    grad[n_s + 1] += float(np.sum(Gp * osv * (rho * dK_dl)))
                else:
                    gs = 2.0 * np.diag(Gp) * (sv ** 2)
                    if per_region:
                        np.add.at(grad[:n_s], reg_of, gs)
                    else:
                        grad[0] += float(gs.sum())
            grad[:n_s] += 2e-2 * log_s
            return total + 1e-2 * float(np.sum(log_s ** 2)), grad

        res = optimize.minimize(pack_c, x0, method="L-BFGS-B", jac=True, bounds=bounds,
                                options=dict(maxiter=maxiter, ftol=1e-5))

    th = res.x
    s_reg = np.exp(th[:n_s]) if per_region else np.repeat(np.exp(th[0]), len(REGION_NAMES))
    rho = float(1.0 / (1.0 + np.exp(-th[n_s]))) if with_corr else 0.0
    ell = float(np.exp(th[n_s + 1])) if with_corr else 0.0
    return dict(s_reg=[float(x) for x in s_reg], rho=rho, ell=ell, ell_cm=ell * 100.0,
                nfev=int(res.nfev), success=bool(res.success))


def run_eb_suite(P, glr, pick_indices: list[int], out_json: Path, device=None, batch_size=24) -> dict:
    saved = load_json_if_exists(out_json, {})
    needed = {"eb_temp", "eb_reg_diag", "eb_global", "eb_reg"}
    if needed.issubset(saved.keys()):
        print(f"[cache] {out_json.name} complete", flush=True)
        return saved
    act = P["active_mask"]
    coords_eb = glr["coords_roi"][pick_indices][:, act]
    sigmas_eb = glr["sigmas_roi"][pick_indices][:, act]
    lins = fit_batch_torch(P, coords_eb, sigmas_eb, mode="bayes",
                           batch_size=batch_size, device=device, return_lin_mats=True)
    conv = [x for x in lins if x["hm_rmse"] < 2.5]
    if len(conv) < 8:
        conv = sorted(lins, key=lambda x: x["hm_rmse"])[:min(len(lins), 20)]
    saved.update(n_eb=len(lins), n_converged=len(conv), region_names=list(REGION_NAMES))
    if "eb_temp" not in saved:
        r = fit_eb(P, conv, per_region=False, with_corr=False, maxiter=30, device=device)
        saved["eb_temp"] = dict(tau_ml=r["s_reg"][0], **r); atomic_write_json(out_json, saved)
        print(f"  [NoW EB temp] tau={r['s_reg'][0]:.3f} ok={r['success']}", flush=True)
    if "eb_reg_diag" not in saved:
        r = fit_eb(P, conv, per_region=True, with_corr=False, init_s=saved["eb_temp"]["s_reg"], maxiter=40, device=device)
        saved["eb_reg_diag"] = r; atomic_write_json(out_json, saved)
        print(f"  [NoW EB reg_diag] ok={r['success']} s_r={[round(x, 2) for x in r['s_reg']]}", flush=True)
    if "eb_global" not in saved:
        r = fit_eb(P, conv, per_region=False, with_corr=True, init_s=saved["eb_temp"]["s_reg"], maxiter=50, device=device)
        saved["eb_global"] = dict(s=r["s_reg"][0], **r); atomic_write_json(out_json, saved)
        print(f"  [NoW EB global] s={r['s_reg'][0]:.3f} rho={r['rho']:.3f} ell={r['ell_cm']:.2f}cm ok={r['success']}", flush=True)
    if "eb_reg" not in saved:
        r = fit_eb(P, conv, per_region=True, with_corr=True, init_s=saved["eb_reg_diag"]["s_reg"],
                   init_corr=(saved["eb_global"]["rho"], saved["eb_global"]["ell"]), maxiter=100, device=device)
        saved["eb_reg"] = r; atomic_write_json(out_json, saved)
        print(f"  [NoW EB reg] rho={r['rho']:.3f} ell={r['ell_cm']:.2f}cm ok={r['success']} "
              f"s_r={[round(x, 2) for x in r['s_reg']]}", flush=True)
    return saved


def solve_batch_torch(P, warm_lins: list[dict], spec: dict, *, batch_size: int = 16, device=None):
    N, L, K_id = len(warm_lins), P["L"], P["K_id"]
    n_gn = int(spec["n_gn"])
    alpha_out = np.zeros((N, K_id), dtype=np.float64)
    cov_out = np.zeros((N, K_id, K_id), dtype=np.float64)

    def _cov_sp_np(sig, par):
        s = sig * np.asarray(par["s_reg"])[P["reg_of7"]]
        if par["rho"] <= 1e-8:
            return np.diag(s ** 2)
        return s[:, None] * ((1.0 - par["rho"]) * np.eye(L) + par["rho"] * se_kernel(P["Dist"], par["ell"])) * s[None, :]

    if device is None:
        prior = P["prior_map"]
        kind = spec["kind"]
        for ii, lin in enumerate(warm_lins):
            sig = lin["sig"]
            w_d = Sinv = sand = None
            if kind == "diag_naive":
                w_d = 1.0 / np.maximum(sig, 0.15) ** 2
            elif kind == "diag_gnm":
                raw = 1.0 / np.maximum(sig, 0.25) ** 2; med = np.median(raw)
                rel = (raw / med) ** 0.25; w_d = rel * (med / np.median(rel))
            elif kind == "diag_scaled":
                sc = np.maximum(np.asarray(spec["s_reg"])[P["reg_of7"]] * sig, 0.1); w_d = 1.0 / (sc * sc)
            elif kind == "gls":
                Sp = _cov_sp_np(sig, spec["par"])
                cf, _ = lapack.dpotrf(Sp + 1e-8 * np.eye(L), lower=1, overwrite_a=0)
                il, _ = lapack.dpotri(cf, lower=1, overwrite_c=1)
                Sinv = np.tril(il) + np.tril(il, -1).T
            elif kind == "sandwich":
                w_d = 1.0 / np.maximum(sig, 0.15) ** 2
                sand = _cov_sp_np(sig, spec["par"])
            R, t, lf, c = lin["R"].copy(), lin["t"].copy(), float(lin["lf"]), lin["c"].copy()
            yv = lin["y"].reshape(-1)
            for _ in range(n_gn):
                pred, J = fwd_and_jac(P, R, t, lf, c); rv = yv - pred.reshape(-1)
                if w_d is not None:
                    wv = np.repeat(w_d, 2); JW = J * wv[:, None]; cur_d = float(np.sum(wv * rv * rv))
                else:
                    JW = np.empty_like(J); JW[0::2] = Sinv @ J[0::2]; JW[1::2] = Sinv @ J[1::2]
                    cur_d = float(rv[0::2] @ (Sinv @ rv[0::2]) + rv[1::2] @ (Sinv @ rv[1::2]))
                H = J.T @ JW + np.diag(prior)
                gp = prior * np.concatenate([np.zeros(6), [lf - LOGF_MEAN], c])
                step = np.linalg.solve(H + 1e-6 * np.diag(np.maximum(np.diag(H), 1.0)), JW.T @ rv - gp)
                cur = 0.5 * (cur_d + float(prior[6] * (lf - LOGF_MEAN) ** 2 + np.sum(prior[7:] * c * c)))
                acc = False
                for a_s in (1.0, 0.5, 0.25):
                    st = a_s * step
                    Rn = Rotation.from_rotvec(st[:3]).as_matrix() @ R; tn = t + st[3:6]
                    lfn = float(np.clip(lf + st[6], np.log(250.0), np.log(3500.0))); cn = c + st[7:]
                    pn, Xcn, _ = project_pts(P["Tc"] + (P["B_flat"] @ cn).reshape(L, 3), Rn, tn, np.exp(lfn))
                    if np.any(Xcn[:, 2] < 0.05):
                        continue
                    rnv = yv - pn.reshape(-1)
                    vd = float(np.sum(wv * rnv * rnv)) if w_d is not None else float(rnv[0::2] @ (Sinv @ rnv[0::2]) + rnv[1::2] @ (Sinv @ rnv[1::2]))
                    if 0.5 * (vd + float(prior[6] * (lfn - LOGF_MEAN) ** 2 + np.sum(prior[7:] * cn * cn))) <= cur + 1e-6:
                        R, t, lf, c = Rn, tn, lfn, cn; acc = True; break
                if not acc or np.linalg.norm(step) < 1e-3:
                    break
            _, J = fwd_and_jac(P, R, t, lf, c)
            if w_d is not None:
                JW = J * np.repeat(w_d, 2)[:, None]
            else:
                JW = np.empty_like(J); JW[0::2] = Sinv @ J[0::2]; JW[1::2] = Sinv @ J[1::2]
            H_inv = np.linalg.inv(J.T @ JW + np.diag(prior))
            if sand is not None:
                Je = J[0::2].T * w_d[None, :]; Jo = J[1::2].T * w_d[None, :]
                Cov = H_inv @ (Je @ (sand @ Je.T) + Jo @ (sand @ Jo.T) + np.diag(prior)) @ H_inv
            else:
                Cov = H_inv
            alpha_out[ii] = c[:K_id]; cov_out[ii] = Cov[7:7 + K_id, 7:7 + K_id]
        return alpha_out, cov_out

    Pt = _stage_problem_torch(P, device)
    prior = Pt["prior_map"]; diag_prior = torch.diag(prior).unsqueeze(0)
    d_idx = torch.arange(7 + P["K"], device=device)
    eye_m = torch.eye(L, dtype=torch.float64, device=device)
    lf_min, lf_max = float(np.log(250.0)), float(np.log(3500.0))
    kind = spec["kind"]
    Kmat_t = None
    if kind in ("gls", "sandwich"):
        par = spec["par"]; rho = float(par["rho"])
        sr_t = torch.as_tensor(np.asarray(par["s_reg"]), dtype=torch.float64, device=device)
        Cmat_t = ((1.0 - rho) * eye_m + rho * torch.exp(-0.5 * (Pt["Dist"] / float(par["ell"])) ** 2)) if rho > 1e-8 else eye_m
        Kmat_t = (sr_t, Cmat_t)

    for s in range(0, N, batch_size):
        e = min(s + batch_size, N); B = e - s
        R = torch.as_tensor(np.stack([warm_lins[i]["R"] for i in range(s, e)]), dtype=torch.float64, device=device)
        t = torch.as_tensor(np.stack([warm_lins[i]["t"] for i in range(s, e)]), dtype=torch.float64, device=device)
        lf = torch.as_tensor([float(warm_lins[i]["lf"]) for i in range(s, e)], dtype=torch.float64, device=device)
        c = torch.as_tensor(np.stack([warm_lins[i]["c"] for i in range(s, e)]), dtype=torch.float64, device=device)
        yv = torch.as_tensor(np.stack([warm_lins[i]["y"].reshape(-1) for i in range(s, e)]), dtype=torch.float64, device=device)
        sig_t = torch.as_tensor(np.stack([warm_lins[i]["sig"] for i in range(s, e)]), dtype=torch.float64, device=device)
        w_d = Sinv = sand = None
        if kind == "diag_naive":
            w_d = 1.0 / torch.clamp(sig_t, min=0.15) ** 2
        elif kind == "diag_gnm":
            raw = 1.0 / torch.clamp(sig_t, min=0.25) ** 2; med = torch.median(raw, 1, keepdim=True).values
            rel = (raw / med) ** 0.25; w_d = rel * (med / torch.median(rel, 1, keepdim=True).values)
        elif kind == "diag_scaled":
            sr = torch.as_tensor(np.asarray(spec["s_reg"]), dtype=torch.float64, device=device)
            sc = torch.clamp(sig_t * sr[Pt["reg_of7"]].unsqueeze(0), min=0.1); w_d = 1.0 / (sc * sc)
        elif kind == "gls":
            sr, Cmat = Kmat_t; sv = sig_t * sr[Pt["reg_of7"]].unsqueeze(0)
            Sp = sv.unsqueeze(2) * Cmat.unsqueeze(0) * sv.unsqueeze(1) + 1e-8 * eye_m.unsqueeze(0)
            Lc, _ = torch.linalg.cholesky_ex(Sp); Sinv = torch.cholesky_inverse(Lc)
        elif kind == "sandwich":
            w_d = 1.0 / torch.clamp(sig_t, min=0.15) ** 2
            sr, Cmat = Kmat_t; sv = sig_t * sr[Pt["reg_of7"]].unsqueeze(0)
            sand = sv.unsqueeze(2) * Cmat.unsqueeze(0) * sv.unsqueeze(1)
        wv = w_d.repeat_interleave(2, dim=1) if w_d is not None else None
        active = torch.ones(B, dtype=torch.bool, device=device)
        for _ in range(n_gn):
            if not active.any():
                break
            ai = torch.where(active)[0]; Ba = int(ai.numel())
            pred, J = _fwd_and_jac_batch_torch(Pt, R[ai], t[ai], lf[ai], c[ai])
            rv = yv[ai] - pred.reshape(Ba, 2 * L)
            if w_d is not None:
                JW = J * wv[ai].unsqueeze(-1); cur_d = (wv[ai] * rv * rv).sum(-1)
            else:
                Si = Sinv[ai]; JW = torch.empty_like(J)
                JW[:, 0::2, :] = torch.bmm(Si, J[:, 0::2, :]); JW[:, 1::2, :] = torch.bmm(Si, J[:, 1::2, :])
                re_, ro_ = rv[:, 0::2], rv[:, 1::2]
                cur_d = (re_ * torch.bmm(Si, re_.unsqueeze(-1)).squeeze(-1)).sum(-1) + (ro_ * torch.bmm(Si, ro_.unsqueeze(-1)).squeeze(-1)).sum(-1)
            H = torch.bmm(J.transpose(1, 2), JW) + diag_prior
            H[:, d_idx, d_idx] += 1e-6 * torch.clamp(torch.diagonal(H, dim1=-2, dim2=-1), min=1.0)
            dlf = lf[ai] - LOGF_MEAN
            gp = torch.cat([torch.zeros((Ba, 6), dtype=torch.float64, device=device), dlf.unsqueeze(-1), c[ai]], -1) * prior.unsqueeze(0)
            step = torch.linalg.solve(H, (torch.bmm(JW.transpose(1, 2), rv.unsqueeze(-1)).squeeze(-1) - gp).unsqueeze(-1)).squeeze(-1)
            cur = 0.5 * (cur_d + prior[6] * dlf * dlf + (prior[7:].unsqueeze(0) * c[ai] * c[ai]).sum(-1))
            acc = torch.zeros(Ba, dtype=torch.bool, device=device)
            for a_s in (1.0, 0.5, 0.25):
                pend = torch.where(~acc)[0]
                if pend.numel() == 0:
                    break
                gi = ai[pend]; st = a_s * step[pend]
                Rn = torch.bmm(_rotvec_to_mat_torch(st[:, :3]), R[gi]); tn = t[gi] + st[:, 3:6]
                lfn = torch.clamp(lf[gi] + st[:, 6], lf_min, lf_max); cn = c[gi] + st[:, 7:]
                Xn = Pt["Tc"].unsqueeze(0) + torch.matmul(cn, Pt["B_flat"].T).view(len(pend), L, 3)
                Xcn = torch.bmm(Xn, Rn.transpose(1, 2)) + tn.unsqueeze(1)
                zn = torch.clamp(Xcn[:, :, 2], min=0.05); fin = torch.exp(lfn).unsqueeze(1) / zn
                pn = torch.stack([fin * Xcn[:, :, 0] + PX_CX, fin * Xcn[:, :, 1] + PX_CY], -1)
                rnv = yv[gi] - pn.reshape(len(pend), 2 * L)
                if w_d is not None:
                    vd = (wv[gi] * rnv * rnv).sum(-1)
                else:
                    Sip = Sinv[gi]; rne, rno = rnv[:, 0::2], rnv[:, 1::2]
                    vd = (rne * torch.bmm(Sip, rne.unsqueeze(-1)).squeeze(-1)).sum(-1) + (rno * torch.bmm(Sip, rno.unsqueeze(-1)).squeeze(-1)).sum(-1)
                dlfn = lfn - LOGF_MEAN
                ok = (Xcn[:, :, 2].min(1).values >= 0.05) & (0.5 * (vd + prior[6] * dlfn * dlfn + (prior[7:].unsqueeze(0) * cn * cn).sum(-1)) <= cur[pend] + 1e-6)
                if ok.any():
                    ol = torch.where(ok)[0]; op = pend[ol]; og = ai[op]
                    R[og], t[og], lf[og], c[og] = Rn[ol], tn[ol], lfn[ol], cn[ol]; acc[op] = True
            active[ai] = acc & (torch.linalg.norm(step, dim=-1) >= 1e-3)
        _, J = _fwd_and_jac_batch_torch(Pt, R, t, lf, c)
        if w_d is not None:
            JW = J * wv.unsqueeze(-1)
        else:
            JW = torch.empty_like(J); JW[:, 0::2, :] = torch.bmm(Sinv, J[:, 0::2, :]); JW[:, 1::2, :] = torch.bmm(Sinv, J[:, 1::2, :])
        H_inv = torch.linalg.inv(torch.bmm(J.transpose(1, 2), JW) + diag_prior)
        if sand is not None:
            Je = J[:, 0::2, :].transpose(1, 2) * w_d.unsqueeze(1)
            Jo = J[:, 1::2, :].transpose(1, 2) * w_d.unsqueeze(1)
            Cov = torch.bmm(H_inv, torch.bmm(torch.bmm(Je, torch.bmm(sand, Je.transpose(1, 2))) + torch.bmm(Jo, torch.bmm(sand, Jo.transpose(1, 2))) + diag_prior, H_inv))
        else:
            Cov = H_inv
        alpha_out[s:e] = c[:, :K_id].cpu().numpy()
        cov_out[s:e] = Cov[:, 7:7 + K_id, 7:7 + K_id].cpu().numpy()
        if device.type == "cuda":
            del J, JW, H_inv, Cov
            torch.cuda.empty_cache()
    return alpha_out, cov_out


# ----------------------------------------------------------------------------- Stage 4: 3D GT geometry & exact point-to-triangle
def load_pp_landmarks(pp_path: Path) -> np.ndarray:
    tree = ET.parse(pp_path)
    root = tree.getroot()
    pts = []
    for elem in root.iter():
        if elem.tag.lower().endswith("point"):
            pts.append([float(elem.attrib["x"]), float(elem.attrib["y"]), float(elem.attrib["z"])])
    arr = np.asarray(pts, dtype=np.float64)
    if arr.shape != (7, 3):
        raise ValueError(f"Expected 7 landmarks in {pp_path}, got shape {arr.shape}")
    return arr


def load_obj_mesh(obj_path: Path) -> tuple[np.ndarray, np.ndarray]:
    verts, faces = [], []
    with open(obj_path, "r", encoding="utf-8", errors="ignore") as f:
        for line in f:
            if line.startswith("v "):
                parts = line.split()
                verts.append((float(parts[1]), float(parts[2]), float(parts[3])))
            elif line.startswith("f "):
                toks = line.split()[1:]
                idx = []
                for tk in toks:
                    vi = int(tk.split("/")[0])
                    idx.append(vi - 1 if vi > 0 else len(verts) + vi)
                for k in range(1, len(idx) - 1):
                    faces.append((idx[0], idx[k], idx[k + 1]))
    return np.asarray(verts, dtype=np.float64), np.asarray(faces, dtype=np.int64)


def crop_now_scan(verts: np.ndarray, faces: np.ndarray, lm7: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Official NoW circular face crop centered near nose."""
    nose_bottom = lm7[4]
    nose_bridge = 0.5 * (lm7[1] + lm7[2])
    centre = nose_bottom + 0.3 * (nose_bridge - nose_bottom)
    outer_eye = float(np.linalg.norm(lm7[0] - lm7[3]))
    nose_d = float(np.linalg.norm(nose_bridge - nose_bottom))
    radius = 1.4 * (outer_eye + nose_d) / 2.0
    keep = np.linalg.norm(verts - centre, axis=1) <= radius
    v_idx = np.where(keep)[0]
    remap = np.full(len(verts), -1, dtype=np.int64)
    remap[v_idx] = np.arange(len(v_idx), dtype=np.int64)
    f_keep = keep[faces].all(axis=1) if len(faces) else np.zeros(0, dtype=bool)
    c_faces = remap[faces[f_keep]] if f_keep.any() else np.zeros((0, 3), dtype=np.int64)
    return verts[v_idx], c_faces


def umeyama_align(src: np.ndarray, dst: np.ndarray, with_scale: bool = False) -> tuple[float, np.ndarray, np.ndarray]:
    """Proper SO(3) alignment mapping src -> dst: dst ≈ s * (src @ R.T) + t."""
    mu_s, mu_d = src.mean(0), dst.mean(0)
    S, D = src - mu_s, dst - mu_d
    cov = (D.T @ S) / len(src)
    U, sig, Vt = np.linalg.svd(cov)
    det_sign = 1.0 if np.linalg.det(U @ Vt) >= 0 else -1.0
    dm = np.array([1.0, 1.0, det_sign])
    R = U @ np.diag(dm) @ Vt
    var_s = float(np.sum(S ** 2) / len(src))
    s = float(np.sum(sig * dm) / max(var_s, 1e-12)) if with_scale else 1.0
    t = mu_d - s * (R @ mu_s)
    return s, R, t


def compute_vertex_normals(V: np.ndarray, F: np.ndarray) -> np.ndarray:
    e1 = V[F[:, 1]] - V[F[:, 0]]
    e2 = V[F[:, 2]] - V[F[:, 0]]
    fn = np.cross(e1, e2)
    vn = np.zeros_like(V)
    np.add.at(vn, F[:, 0], fn)
    np.add.at(vn, F[:, 1], fn)
    np.add.at(vn, F[:, 2], fn)
    nrm = np.linalg.norm(vn, axis=1, keepdims=True)
    return vn / np.maximum(nrm, 1e-12)


def ericson_point_to_tri_np(P: np.ndarray, A: np.ndarray, B: np.ndarray, C: np.ndarray) -> np.ndarray:
    """Exact closest-point-on-triangle distance (Real-Time Collision Detection §5.1.5).
    Shapes: P, A, B, C all (..., 3) -> returns (...) Euclidean distances in input float dtype.
    """
    dt = P.dtype
    zero = dt.type(0.0)
    one = dt.type(1.0)
    eps = dt.type(1e-12 if dt == np.float32 else 1e-18)
    ab = B - A; ac = C - A; ap = P - A
    d1 = np.sum(ab * ap, axis=-1); d2 = np.sum(ac * ap, axis=-1)
    m1 = (d1 <= zero) & (d2 <= zero)
    Q = A.copy()

    bp = P - B
    d3 = np.sum(ab * bp, axis=-1); d4 = np.sum(ac * bp, axis=-1)
    m2 = (~m1) & (d3 >= zero) & (d4 <= d3)
    Q = np.where(m2[..., None], B, Q)

    vc = d1 * d4 - d3 * d2
    m3 = (~m1) & (~m2) & (vc <= zero) & (d1 >= zero) & (d3 <= zero)
    denom3 = np.where(m3, d1 - d3, one)
    v3 = np.where(m3, d1 / np.where(np.abs(denom3) > eps, denom3, one), zero)
    Q = np.where(m3[..., None], A + v3[..., None] * ab, Q)

    cp = P - C
    d5 = np.sum(ab * cp, axis=-1); d6 = np.sum(ac * cp, axis=-1)
    m4 = (~m1) & (~m2) & (~m3) & (d6 >= zero) & (d5 <= d6)
    Q = np.where(m4[..., None], C, Q)

    vb = d5 * d2 - d1 * d6
    m5 = (~m1) & (~m2) & (~m3) & (~m4) & (vb <= zero) & (d2 >= zero) & (d6 <= zero)
    denom5 = np.where(m5, d2 - d6, one)
    w5 = np.where(m5, d2 / np.where(np.abs(denom5) > eps, denom5, one), zero)
    Q = np.where(m5[..., None], A + w5[..., None] * ac, Q)

    va = d3 * d6 - d5 * d4
    d43 = d4 - d3; d56 = d5 - d6
    m6 = (~m1) & (~m2) & (~m3) & (~m4) & (~m5) & (va <= zero) & (d43 >= zero) & (d56 >= zero)
    denom6 = np.where(m6, d43 + d56, one)
    w6 = np.where(m6, d43 / np.where(np.abs(denom6) > eps, denom6, one), zero)
    Q = np.where(m6[..., None], B + w6[..., None] * (C - B), Q)

    m7 = ~(m1 | m2 | m3 | m4 | m5 | m6)
    s_va = va + vb + vc
    denom7 = np.where(m7 & (np.abs(s_va) > eps), s_va, one)
    v7 = np.where(m7, vb / denom7, zero)
    w7 = np.where(m7, vc / denom7, zero)
    Q = np.where(m7[..., None], A + v7[..., None] * ab + w7[..., None] * ac, Q)
    return np.linalg.norm(P - Q, axis=-1)


def ericson_point_to_tri_torch(P, A, B, C):
    ab = B - A; ac = C - A; ap = P - A
    d1 = (ab * ap).sum(-1); d2 = (ac * ap).sum(-1)
    m1 = (d1 <= 0.0) & (d2 <= 0.0)
    Q = A.clone()

    bp = P - B
    d3 = (ab * bp).sum(-1); d4 = (ac * bp).sum(-1)
    m2 = (~m1) & (d3 >= 0.0) & (d4 <= d3)
    Q = torch.where(m2.unsqueeze(-1), B, Q)

    vc = d1 * d4 - d3 * d2
    m3 = (~m1) & (~m2) & (vc <= 0.0) & (d1 >= 0.0) & (d3 <= 0.0)
    den3 = torch.where(m3, d1 - d3, torch.ones_like(d1))
    v3 = torch.where(m3, d1 / torch.where(den3.abs() > 1e-18, den3, torch.ones_like(den3)), torch.zeros_like(d1))
    Q = torch.where(m3.unsqueeze(-1), A + v3.unsqueeze(-1) * ab, Q)

    cp = P - C
    d5 = (ab * cp).sum(-1); d6 = (ac * cp).sum(-1)
    m4 = (~m1) & (~m2) & (~m3) & (d6 >= 0.0) & (d5 <= d6)
    Q = torch.where(m4.unsqueeze(-1), C, Q)

    vb = d5 * d2 - d1 * d6
    m5 = (~m1) & (~m2) & (~m3) & (~m4) & (vb <= 0.0) & (d2 >= 0.0) & (d6 <= 0.0)
    den5 = torch.where(m5, d2 - d6, torch.ones_like(d2))
    w5 = torch.where(m5, d2 / torch.where(den5.abs() > 1e-18, den5, torch.ones_like(den5)), torch.zeros_like(d2))
    Q = torch.where(m5.unsqueeze(-1), A + w5.unsqueeze(-1) * ac, Q)

    va = d3 * d6 - d5 * d4
    d43 = d4 - d3; d56 = d5 - d6
    m6 = (~m1) & (~m2) & (~m3) & (~m4) & (~m5) & (va <= 0.0) & (d43 >= 0.0) & (d56 >= 0.0)
    den6 = torch.where(m6, d43 + d56, torch.ones_like(d43))
    w6 = torch.where(m6, d43 / torch.where(den6.abs() > 1e-18, den6, torch.ones_like(den6)), torch.zeros_like(d43))
    Q = torch.where(m6.unsqueeze(-1), B + w6.unsqueeze(-1) * (C - B), Q)

    m7 = ~(m1 | m2 | m3 | m4 | m5 | m6)
    sv = va + vb + vc
    den7 = torch.where(m7 & (sv.abs() > 1e-18), sv, torch.ones_like(sv))
    v7 = torch.where(m7, vb / den7, torch.zeros_like(sv))
    w7 = torch.where(m7, vc / den7, torch.zeros_like(sv))
    Q = torch.where(m7.unsqueeze(-1), A + v7.unsqueeze(-1) * ab + w7.unsqueeze(-1) * ac, Q)
    return torch.linalg.norm(P - Q, dim=-1)


def icp_align_and_s2m(scan_v: np.ndarray, pred_v: np.ndarray, pred_tris: np.ndarray,
                      pred_inc: np.ndarray, scan_lm7: np.ndarray, pred_lm7: np.ndarray,
                      *, with_scale: bool = False, n_icp: int = 15, k_nn: int = 2,
                      device=None, pred_tree=None, tri_v_f32=None,
                      skip_s2m: bool = False) -> tuple[np.ndarray, np.ndarray, float]:
    """Proper SO(3) 7-lm init + single-KDTree inverse-transform ICP + exact point-to-triangle S2M.
    Returns (s2m_dists_mm, pred_v_aligned_mm, lm7_init_rmse_mm).
    """
    s, R, t = umeyama_align(pred_lm7, scan_lm7, with_scale=with_scale)
    lm_err = float(np.sqrt(np.mean(np.sum((s * (pred_lm7 @ R.T) + t - scan_lm7) ** 2, axis=1))))

    # Subsample up to 4000 scan vertices evenly for fast ICP
    stride = max(1, len(scan_v) // 4000)
    sv_sub = scan_v[::stride]

    if device is not None and device.type == "cuda":
        pv = s * (pred_v @ R.T) + t
        sv_t = torch.as_tensor(sv_sub, dtype=torch.float32, device=device)
        pv_t = torch.as_tensor(pv, dtype=torch.float32, device=device)
        for _ in range(n_icp):
            D = torch.cdist(sv_t, pv_t)
            nn_idx = torch.argmin(D, dim=1)
            nn_d = D.gather(1, nn_idx.unsqueeze(1)).squeeze(1)
            med = torch.median(nn_d)
            keep = nn_d <= torch.clamp(2.5 * med, min=5.0, max=25.0)
            if int(keep.sum().item()) < 20:
                break
            src = pv_t[nn_idx[keep]].double().cpu().numpy()
            dst = sv_t[keep].double().cpu().numpy()
            si, Ri, ti = umeyama_align(src, dst, with_scale=with_scale)
            pv_t = (si * (pv_t.double() @ torch.as_tensor(Ri.T, device=device)) + torch.as_tensor(ti, device=device)).float()
        pv = pv_t.double().cpu().numpy()
        if skip_s2m:
            return np.zeros(0, dtype=np.float64), pv, lm_err

        tri_v = torch.as_tensor(pv[pred_tris], dtype=torch.float32, device=device)  # (F, 3, 3)
        inc_t = torch.as_tensor(pred_inc, dtype=torch.long, device=device)  # (V, max_inc)
        dists = np.empty(len(scan_v), dtype=np.float32)
        chunk = 2048
        for a in range(0, len(scan_v), chunk):
            b = min(a + chunk, len(scan_v))
            q = torch.as_tensor(scan_v[a:b], dtype=torch.float32, device=device)
            Dq = torch.cdist(q, pv_t)
            top_v = torch.topk(Dq, k=k_nn, dim=1, largest=False).indices
            cand_f = inc_t[top_v].reshape(b - a, -1)
            valid = cand_f >= 0
            cand_safe = torch.clamp(cand_f, min=0)
            tris_q = tri_v[cand_safe]
            pq = q.unsqueeze(1).expand(-1, cand_f.shape[1], -1)
            td = ericson_point_to_tri_torch(pq, tris_q[:, :, 0], tris_q[:, :, 1], tris_q[:, :, 2])
            td = torch.where(valid, td, torch.full_like(td, 1e9))
            dists[a:b] = td.min(dim=1).values.cpu().numpy()
        return dists.astype(np.float64), pv, lm_err

    # Fast CPU single-KDTree inverse-transform ICP (1 tree build per mesh instead of 32!)
    if pred_tree is None:
        pred_tree = cKDTree(pred_v)
    for _ in range(n_icp):
        q_sub = ((sv_sub - t) @ R) / max(s, 1e-12)
        d_pred, nn_i = pred_tree.query(q_sub, k=1, workers=-1)
        nn_d = s * d_pred
        thr = float(np.clip(2.5 * np.median(nn_d), 5.0, 25.0))
        keep = nn_d <= thr
        if keep.sum() < 20:
            break
        s_new, R_new, t_new = umeyama_align(pred_v[nn_i[keep]], sv_sub[keep], with_scale=with_scale)
        converged = (
            abs(s_new - s) < 1e-4
            and float(np.linalg.norm(t_new - t)) < 0.02
            and float(np.linalg.norm(R_new - R)) < 5e-4
        )
        s, R, t = s_new, R_new, t_new
        if converged:
            break
    pv = s * (pred_v @ R.T) + t
    if skip_s2m:
        return np.zeros(0, dtype=np.float64), pv, lm_err

    q_all = ((scan_v - t) @ R) / max(s, 1e-12)
    _, top_v = pred_tree.query(q_all, k=k_nn, workers=-1)
    if k_nn == 1:
        top_v = top_v[:, None]
    tri_v = pred_v[pred_tris].astype(np.float32) if tri_v_f32 is None else tri_v_f32
    q_f32 = q_all.astype(np.float32)
    dists = np.empty(len(scan_v), dtype=np.float32)
    chunk = 1024
    inf32 = np.float32(1e9)
    for a in range(0, len(scan_v), chunk):
        b = min(a + chunk, len(scan_v))
        cand_f = pred_inc[top_v[a:b]].reshape(b - a, -1)
        valid = cand_f >= 0
        cand_safe = np.maximum(cand_f, 0)
        tq = tri_v[cand_safe]
        pq = np.broadcast_to(q_f32[a:b, None, :], (b - a, cand_f.shape[1], 3))
        td = ericson_point_to_tri_np(pq, tq[:, :, 0], tq[:, :, 1], tq[:, :, 2])
        td = np.where(valid, td, inf32)
        dists[a:b] = td.min(axis=1)
    return dists.astype(np.float64) * s, pv, lm_err


def compute_ause(errors: np.ndarray, uncertainties: np.ndarray, n_bins: int = 100) -> float:
    """Area Under Sparsification Error curve (Ilg et al. ECCV 2018)."""
    e = np.asarray(errors, dtype=np.float64)
    u = np.asarray(uncertainties, dtype=np.float64)
    n = len(e)
    if n < 10:
        return float("nan")
    ord_u = np.argsort(u)
    ord_e = np.argsort(e)
    c_u = np.cumsum(e[ord_u]) / np.arange(1, n + 1)
    c_e = np.cumsum(e[ord_e]) / np.arange(1, n + 1)
    # Remove highest-uncertainty points progressively -> reverse cumulative means
    idx = np.linspace(0, n - 1, n_bins).astype(int)
    # Keep fraction (1 - f): smallest (n - k) elements
    sp_u = c_u[idx[::-1]]
    sp_o = c_e[idx[::-1]]
    denom = max(float(e.mean()), 1e-12)
    return float(np.trapezoid((sp_u - sp_o) / denom, dx=1.0 / max(n_bins - 1, 1)))


def compute_ece(abs_z: np.ndarray, n_levels: int = 9) -> float:
    levels = np.linspace(0.1, 0.9, n_levels)
    qs = stats.norm.ppf(0.5 + 0.5 * levels)
    return float(np.mean([abs(float((abs_z <= q).mean()) - lv) for q, lv in zip(qs, levels)]))


def eval_track_a(meas_pred: np.ndarray, meas_sd: np.ndarray, meas_gt: np.ndarray,
                 subj_ids: np.ndarray, challenges: np.ndarray) -> dict:
    err = meas_pred - meas_gt
    z = err / np.maximum(meas_sd, 1e-6)
    abs_z = np.abs(z)

    # Bias-Variance decomposition across subjects
    uniq_s = np.unique(subj_ids)
    bias_s2, var_s = [], []
    for s in uniq_s:
        es = err[subj_ids == s]
        mu = es.mean(0)
        bias_s2.append(mu ** 2)
        var_s.append(((es - mu) ** 2).mean(0))
    bias_var = dict(
        mean_bias2_mm2=float(np.mean(bias_s2)),
        mean_within_var_mm2=float(np.mean(var_s)),
        total_mse_mm2=float(np.mean(err ** 2)),
        bias_share=float(np.mean(bias_s2) / max(float(np.mean(err ** 2)), 1e-12)),
    )

    # 20-fold Leave-One-Subject-Out (LOSO) Split Conformal
    loso_cov = np.zeros(meas_pred.shape, dtype=bool)
    loso_w = np.zeros(meas_pred.shape, dtype=np.float64)
    loso_j6_cov = np.zeros(len(meas_pred), dtype=bool)
    loso_j6_w = np.zeros(meas_pred.shape, dtype=np.float64)
    for s in uniq_s:
        tr = subj_ids != s
        te = subj_ids == s
        n_tr = int(tr.sum())
        lvl = min(1.0, np.ceil(0.90 * (n_tr + 1)) / max(n_tr, 1))
        # Per-measurement normalized conformal score
        qs = np.quantile(abs_z[tr], lvl, axis=0)
        hw = qs[None, :] * meas_sd[te]
        loso_cov[te] = np.abs(err[te]) <= hw
        loso_w[te] = 2.0 * hw
        # Joint-6 max normalized score
        max_sc = abs_z[tr].max(axis=1)
        qj = float(np.quantile(max_sc, lvl))
        hwj = qj * meas_sd[te]
        loso_j6_cov[te] = (np.abs(err[te]) <= hwj).all(axis=1)
        loso_j6_w[te] = 2.0 * hwj

    def _summarize(mask):
        em, sm, zm = err[mask], meas_sd[mask], z[mask]
        az = np.abs(zm)
        return dict(
            n=int(mask.sum()),
            signed_bias_mm=float(em.mean()),
            rmse_mm=float(np.sqrt(np.mean(em ** 2))),
            mae_mm=float(np.mean(np.abs(em))),
            raw_cov90=float((az <= Z90).mean()),
            joint6_cov90=float((az <= Z90_JOINT6).all(axis=1).mean()),
            raw_width90_mm=float(np.mean(2.0 * Z90 * sm)),
            nll=float(np.mean(0.5 * np.log(2.0 * np.pi) + np.log(np.maximum(sm, 1e-6)) + 0.5 * zm ** 2)),
            ece=compute_ece(az.reshape(-1)),
            loso_cov90=float(loso_cov[mask].mean()),
            loso_width90_mm=float(loso_w[mask].mean()),
            loso_joint6_cov90=float(loso_j6_cov[mask].mean()),
            loso_joint6_width_mm=float(loso_j6_w[mask].mean()),
        )

    per_meas = {}
    for qi, nm in enumerate(NOW_MEAS_NAMES):
        per_meas[nm] = dict(
            signed_bias_mm=float(err[:, qi].mean()),
            rmse_mm=float(np.sqrt(np.mean(err[:, qi] ** 2))),
            raw_cov90=float((abs_z[:, qi] <= Z90).mean()),
            loso_cov90=float(loso_cov[:, qi].mean()),
            loso_width90_mm=float(loso_w[:, qi].mean()),
        )
    per_chal = {ch: _summarize(challenges == ch) for ch in CHALLENGE_ORDER if (challenges == ch).any()}
    return dict(overall=_summarize(np.ones(len(err), dtype=bool)),
                bias_variance=bias_var, per_measurement=per_meas, per_challenge=per_chal)


def compute_hm_vertex_sds(P, alpha_id: np.ndarray, Cov_id: np.ndarray, device=None, batch_size: int = 16):
    """Computes hockey_mask per-vertex 3D isotropic SD (1D axis RMS) and normal-direction SD in mm."""
    N = len(alpha_id)
    hm_idx = P["hm_in_se"]
    V_hm = len(hm_idx)
    sd_iso = np.zeros((N, V_hm), dtype=np.float32)
    sd_norm = np.zeros((N, V_hm), dtype=np.float32)
    B_hm = P["se_B_id"][hm_idx]  # (V_hm, 3, K_id)
    se_T = P["se_T"]; se_B = P["se_B_id"]; se_tris = P["se_tris"]
    B_hm_flat = B_hm.reshape(V_hm * 3, P["K_id"])

    if device is not None and device.type == "cuda":
        B_hm_t = torch.as_tensor(B_hm_flat, dtype=torch.float32, device=device)  # (3*V_hm, K)
        B_hm3_t = torch.as_tensor(B_hm, dtype=torch.float32, device=device)
        for i in range(N):
            V_i = se_T + np.einsum("vdk,k->vd", se_B, alpha_id[i])
            n_v = compute_vertex_normals(V_i, se_tris)[hm_idx]
            C_t = torch.as_tensor(Cov_id[i], dtype=torch.float32, device=device)
            U = torch.matmul(B_hm_t, C_t)  # (3*V_hm, K)
            var_3d = (U * B_hm_t).sum(dim=-1).view(V_hm, 3).sum(dim=-1)
            sd_iso[i] = (torch.sqrt(torch.clamp(var_3d / 3.0, min=1e-12)) * 1000.0).cpu().numpy()
            n_t = torch.as_tensor(n_v, dtype=torch.float32, device=device)
            g_v = (n_t.unsqueeze(-1) * B_hm3_t).sum(dim=1)  # (V_hm, K)
            var_n = (torch.matmul(g_v, C_t) * g_v).sum(dim=-1)
            sd_norm[i] = (torch.sqrt(torch.clamp(var_n, min=1e-12)) * 1000.0).cpu().numpy()
        return sd_iso, sd_norm

    for i in range(N):
        V_i = se_T + np.einsum("vdk,k->vd", se_B, alpha_id[i])
        n_v = compute_vertex_normals(V_i, se_tris)[hm_idx]
        U = B_hm_flat @ Cov_id[i]
        var_3d = (U * B_hm_flat).sum(axis=-1).reshape(V_hm, 3).sum(axis=-1)
        sd_iso[i] = np.sqrt(np.maximum(var_3d / 3.0, 1e-12)) * 1000.0
        g_v = (n_v[:, :, None] * B_hm).sum(axis=1)
        var_n = ((g_v @ Cov_id[i]) * g_v).sum(axis=-1)
        sd_norm[i] = np.sqrt(np.maximum(var_n, 1e-12)) * 1000.0
    return sd_iso, sd_norm


def compute_naive_hm_ev(P, alpha_id, scans_dict, subj_ids, subj_names, device=None) -> np.ndarray:
    """Fast metrical-only alignment + hockey_mask vertex->scan distance cache for identical-alpha reuse."""
    N = len(alpha_id)
    hm_idx = P["hm_in_se"]
    se_T, se_B, se_tris, se_inc = P["se_T"], P["se_B_id"], P["se_tris"], P["se_inc_tris"]
    lm7_T, lm7_G = P["lm7_T"], P["lm7_G"]
    scan_tree = {sname: cKDTree(sd["v"]) for sname, sd in scans_dict.items()}
    ev_mat = np.zeros((N, len(hm_idx)), dtype=np.float32)
    t0 = time.perf_counter()
    for i in range(N):
        sname = str(subj_names[subj_ids[i]])
        sd = scans_dict[sname]
        pred_v = (se_T + np.einsum("vdk,k->vd", se_B, alpha_id[i])) * 1000.0
        pred_lm7 = (lm7_T + np.einsum("qdk,k->qd", lm7_G, alpha_id[i])) * 1000.0
        _, pv_met, _ = icp_align_and_s2m(
            sd["v"], pred_v, se_tris, se_inc, sd["lm7"], pred_lm7,
            with_scale=False, n_icp=15, k_nn=2, device=device, skip_s2m=True,
        )
        ev, _ = scan_tree[sname].query(pv_met[hm_idx], k=1, workers=-1)
        ev_mat[i] = ev.astype(np.float32)
    print(f"    [reuse cache] computed naive hm_ev in {time.perf_counter() - t0:.1f}s", flush=True)
    return ev_mat


def eval_3d_tracks_bc(P, alpha_id, sd_iso_mm, sd_norm_mm, scans_dict, subj_ids, subj_names,
                      challenges, device=None, save_ev_path: Path | None = None,
                      reuse_geom: tuple[dict, np.ndarray] | None = None):
    N = len(alpha_id)
    hm_idx = P["hm_in_se"]
    se_T, se_B, se_tris, se_inc = P["se_T"], P["se_B_id"], P["se_tris"], P["se_inc_tris"]
    lm7_T, lm7_G = P["lm7_T"], P["lm7_G"]
    sp_iso, sp_norm, ause_norm, cov_iso, cov_norm = [], [], [], [], []
    if reuse_geom is not None:
        track_b, ev_mat = reuse_geom
        for i in range(N):
            ev = ev_mat[i].astype(np.float64)
            s_i = sd_iso_mm[i].astype(np.float64)
            s_n = sd_norm_mm[i].astype(np.float64)
            sp_iso.append(float(stats.spearmanr(ev, s_i).statistic))
            sp_norm.append(float(stats.spearmanr(ev, s_n).statistic))
            ause_norm.append(compute_ause(ev, s_n))
            cov_iso.append(float((ev <= CHI2_3_90_SQRT * s_i).mean()))
            cov_norm.append(float((ev <= Z90 * s_n).mean()))
        track_c = dict(
            spearman_iso_med=float(np.nanmedian(sp_iso)),
            spearman_norm_med=float(np.nanmedian(sp_norm)),
            ause_norm_med=float(np.nanmedian(ause_norm)),
            cov90_iso_3d=float(np.mean(cov_iso)),
            cov90_norm_1d=float(np.mean(cov_norm)),
        )
        return track_b, track_c

    met_med, met_mean, met_std, init_errs = [], [], [], []
    nonmet_med, nonmet_mean, nonmet_std = [], [], []
    ev_mat = np.zeros((N, len(hm_idx)), dtype=np.float32) if save_ev_path is not None else None
    t0 = time.perf_counter()

    scan_gpu = {}
    scan_tree = {}
    for sname, sd in scans_dict.items():
        if device is not None and device.type == "cuda":
            scan_gpu[sname] = torch.as_tensor(sd["v"], dtype=torch.float32, device=device)
        else:
            scan_tree[sname] = cKDTree(sd["v"])

    for i in range(N):
        sname = str(subj_names[subj_ids[i]])
        sd = scans_dict[sname]
        pred_v = (se_T + np.einsum("vdk,k->vd", se_B, alpha_id[i])) * 1000.0
        pred_lm7 = (lm7_T + np.einsum("qdk,k->qd", lm7_G, alpha_id[i])) * 1000.0
        pred_tree = None if (device is not None and device.type == "cuda") else cKDTree(pred_v)
        tri_v_f32 = None if (device is not None and device.type == "cuda") else pred_v[se_tris].astype(np.float32)

        d_met, pv_met, lm_e = icp_align_and_s2m(
            sd["v"], pred_v, se_tris, se_inc, sd["lm7"], pred_lm7,
            with_scale=False, n_icp=15, k_nn=2, device=device,
            pred_tree=pred_tree, tri_v_f32=tri_v_f32,
        )
        met_med.append(float(np.median(d_met)))
        met_mean.append(float(np.mean(d_met)))
        met_std.append(float(np.std(d_met)))
        init_errs.append(lm_e)

        d_nm, _, _ = icp_align_and_s2m(
            sd["v"], pred_v, se_tris, se_inc, sd["lm7"], pred_lm7,
            with_scale=True, n_icp=15, k_nn=2, device=device,
            pred_tree=pred_tree, tri_v_f32=tri_v_f32,
        )
        nonmet_med.append(float(np.median(d_nm)))
        nonmet_mean.append(float(np.mean(d_nm)))
        nonmet_std.append(float(np.std(d_nm)))

        hm_v = pv_met[hm_idx]
        if device is not None and device.type == "cuda":
            sv_t = scan_gpu[sname]
            hv_t = torch.as_tensor(hm_v, dtype=torch.float32, device=device)
            ev = np.empty(len(hm_v), dtype=np.float64)
            for a in range(0, len(hm_v), 512):
                b = min(a + 512, len(hm_v))
                ev[a:b] = torch.cdist(hv_t[a:b], sv_t).min(dim=1).values.cpu().numpy()
        else:
            ev, _ = scan_tree[sname].query(hm_v, k=1, workers=-1)
        if ev_mat is not None:
            ev_mat[i] = ev.astype(np.float32)

        s_i = sd_iso_mm[i].astype(np.float64)
        s_n = sd_norm_mm[i].astype(np.float64)
        sp_iso.append(float(stats.spearmanr(ev, s_i).statistic))
        sp_norm.append(float(stats.spearmanr(ev, s_n).statistic))
        ause_norm.append(compute_ause(ev, s_n))
        cov_iso.append(float((ev <= CHI2_3_90_SQRT * s_i).mean()))
        cov_norm.append(float((ev <= Z90 * s_n).mean()))
        if N >= 100 and (i + 1) % 100 == 0:
            print(f"    [3D eval] {i + 1}/{N} ({time.perf_counter() - t0:.1f}s)", flush=True)

    if ev_mat is not None and save_ev_path is not None:
        atomic_savez(save_ev_path, ev_mat=ev_mat)

    met_med = np.array(met_med); met_mean = np.array(met_mean); met_std = np.array(met_std)
    nonmet_med = np.array(nonmet_med); nonmet_mean = np.array(nonmet_mean); nonmet_std = np.array(nonmet_std)
    track_b = dict(
        runtime_s=float(time.perf_counter() - t0),
        lm7_init_rmse_p50_mm=float(np.median(init_errs)),
        n_init_gt20mm=int((np.array(init_errs) > 20.0).sum()),
        metrical=dict(median_mm=float(np.median(met_med)), mean_mm=float(np.mean(met_mean)), std_mm=float(np.mean(met_std))),
        non_metrical=dict(median_mm=float(np.median(nonmet_med)), mean_mm=float(np.mean(nonmet_mean)), std_mm=float(np.mean(nonmet_std))),
        per_challenge={},
    )
    for ch in CHALLENGE_ORDER:
        m = challenges == ch
        if m.any():
            track_b["per_challenge"][ch] = dict(
                n=int(m.sum()),
                metrical_median_mm=float(np.median(met_med[m])),
                metrical_mean_mm=float(np.mean(met_mean[m])),
                non_metrical_median_mm=float(np.median(nonmet_med[m])),
                non_metrical_mean_mm=float(np.mean(nonmet_mean[m])),
            )
    track_c = dict(
        spearman_iso_med=float(np.nanmedian(sp_iso)),
        spearman_norm_med=float(np.nanmedian(sp_norm)),
        ause_norm_med=float(np.nanmedian(ause_norm)),
        cov90_iso_3d=float(np.mean(cov_iso)),
        cov90_norm_1d=float(np.mean(cov_norm)),
    )
    return track_b, track_c


def render_summary_plot(summary: dict, out_png: Path) -> None:
    methods = list(summary["methods"].keys())
    labels = [m.replace("gls_eb_", "GLS-").replace("sandwich_eb", "Sand") for m in methods]
    x = np.arange(len(methods))
    fig, axes = plt.subplots(1, 3, figsize=(15.5, 4.6))

    # Panel A: Track A RMSE & Track B Metrical Median Scan-to-Mesh
    w = 0.36
    a_rmse = [summary["methods"][m]["track_a"]["overall"]["rmse_mm"] for m in methods]
    b_med = [summary["methods"][m]["track_b"]["metrical"]["median_mm"] for m in methods]
    axes[0].bar(x - w / 2, a_rmse, w, label="6-dist 3D RMSE (mm)", color="#2b6cb0")
    axes[0].bar(x + w / 2, b_med, w, label="Metrical S2M Med (mm)", color="#dd6b20")
    axes[0].set_xticks(x); axes[0].set_xticklabels(labels, rotation=28, ha="right", fontsize=8)
    axes[0].set_ylabel("mm"); axes[0].set_title("A. 3D Accuracy (NoW Val, 352 imgs)")
    axes[0].legend(fontsize=8); axes[0].grid(axis="y", alpha=0.3)

    # Panel B: R2-M2 Bias vs Within-Subject Variance Decomposition
    b2 = [summary["methods"][m]["track_a"]["bias_variance"]["mean_bias2_mm2"] for m in methods]
    wv = [summary["methods"][m]["track_a"]["bias_variance"]["mean_within_var_mm2"] for m in methods]
    axes[1].bar(x, b2, label="Cross-subj Bias^2 (R2-M2)", color="#c53030")
    axes[1].bar(x, wv, bottom=b2, label="Within-subj Var (E2)", color="#319795")
    axes[1].set_xticks(x); axes[1].set_xticklabels(labels, rotation=28, ha="right", fontsize=8)
    axes[1].set_ylabel("mm^2"); axes[1].set_title("B. R2-M2 Bias-Variance Decomposition")
    axes[1].legend(fontsize=8); axes[1].grid(axis="y", alpha=0.3)

    # Panel C: Raw vs LOSO Conformal Coverage & Width (dual)
    raw_c = [summary["methods"][m]["track_a"]["overall"]["raw_cov90"] for m in methods]
    loso_c = [summary["methods"][m]["track_a"]["overall"]["loso_cov90"] for m in methods]
    loso_w = [summary["methods"][m]["track_a"]["overall"]["loso_width90_mm"] for m in methods]
    axes[2].plot(x, raw_c, "o--", label="Raw cov90", color="#718096")
    axes[2].plot(x, loso_c, "s-", label="LOSO conf cov90", color="#2f855a")
    axes[2].axhline(0.90, color="#c53030", ls=":", lw=1.2, label="Target 0.90")
    axes[2].set_ylim(0.0, 1.05); axes[2].set_ylabel("Coverage")
    axes[2].set_xticks(x); axes[2].set_xticklabels(labels, rotation=28, ha="right", fontsize=8)
    axes[2].set_title("C. Coverage & LOSO Conformal Width")
    ax2 = axes[2].twinx()
    ax2.bar(x, loso_w, alpha=0.18, width=0.5, color="#805ad5", label="LOSO width (mm)")
    ax2.set_ylabel("Width (mm)", color="#553c9a")
    lines1, l1 = axes[2].get_legend_handles_labels()
    lines2, l2 = ax2.get_legend_handles_labels()
    axes[2].legend(lines1 + lines2, l1 + l2, fontsize=7.5, loc="lower right")
    axes[2].grid(axis="y", alpha=0.3)

    fig.tight_layout()
    tmp = out_png.with_suffix(".tmp.png")
    fig.savefig(tmp, dpi=150)
    plt.close(fig)
    os.replace(tmp, out_png)


def print_summary_table(summary: dict):
    print("\n================ NoW Validation 3D Ground-Truth Audit ================", flush=True)
    print(f"{'Method':16s} | {'Bias':>6s} | {'RMSE':>5s} | {'Raw90':>5s} | {'LOSO':>5s} | {'W_mm':>5s} | "
          f"{'S2M_m':>5s} | {'S2M_nm':>6s} | {'Sp_n':>5s} | {'AUSE':>5s} | {'Bias%':>5s}", flush=True)
    for m, d in summary["methods"].items():
        a = d["track_a"]["overall"]; bv = d["track_a"]["bias_variance"]
        bm = d["track_b"]["metrical"]["median_mm"]; bnm = d["track_b"]["non_metrical"]["median_mm"]
        c = d["track_c"]
        print(f"{m:16s} | {a['signed_bias_mm']:+5.2f} | {a['rmse_mm']:5.2f} | {a['raw_cov90']:5.3f} | "
              f"{a['loso_cov90']:5.3f} | {a['loso_width90_mm']:5.2f} | {bm:5.2f} | {bnm:6.2f} | "
              f"{c['spearman_norm_med']:+5.2f} | {c['ause_norm_med']:5.3f} | {100*bv['bias_share']:4.0f}%", flush=True)
    print("======================================================================", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw-dir", default="/content/drive/MyDrive/gnm-uq/raw_now")
    ap.add_argument("--cache-dir", default="/content/drive/MyDrive/gnm-uq/cache")
    ap.add_argument("--ckpt-dir", default="/content/drive/MyDrive/gnm-uq/checkpoints/now_3d_audit")
    ap.add_argument("--ffhq-eb-json", default="/content/drive/MyDrive/gnm-uq/checkpoints/vit_large_audit/ffhq_eb_stage.json")
    ap.add_argument("--workdir", default="/content/work_now")
    ap.add_argument("--model-dir", default="/content/models")
    ap.add_argument("--accelerator", choices=["auto", "gpu", "cpu"], default="auto")
    ap.add_argument("--device", choices=["auto", "cuda", "cpu"], default="auto")
    ap.add_argument("--num-threads", type=int, default=None)
    ap.add_argument("--save-every", type=int, default=10)
    ap.add_argument("--batch-size", type=int, default=24)
    ap.add_argument("--n-eb", type=int, default=35)
    ap.add_argument("--allow-slow-cpu", action="store_true")
    args = ap.parse_args()

    raw_dir, cache_dir = Path(args.raw_dir), Path(args.cache_dir)
    ckpt_dir, workdir, model_dir = Path(args.ckpt_dir), Path(args.workdir), Path(args.model_dir)
    for p in (cache_dir, ckpt_dir, workdir, model_dir):
        p.mkdir(parents=True, exist_ok=True)

    # Stage 0: Extract NoW validation assets (cached compact tar on Drive)
    val_dir, rels, ver = prepare_now_val_data(raw_dir, cache_dir, workdir)

    gnm_path = download_file(URLS["gnm_head"], model_dir / "gnm_head_v4.npz", "GNM Head v4")
    sp_path = download_file(URLS["sparse_68"], model_dir / "head_sparse_68.txt", "sparse_68")
    meta_path = download_file(URLS["glr_large_meta"], model_dir / "glr_large_metadata.json", "GLR vit_large metadata")
    model_path = download_file(URLS["glr_large_model"], model_dir / "glr_large.tflite", "GLR vit_large (1.59 GB)")

    # Stage 1: GLR vit_large 2-pass inference (closed cleanly before PyTorch CUDA!)
    glr = run_now_glr(val_dir, rels, model_path, meta_path, ckpt_dir,
                      accelerator=args.accelerator, num_threads=args.num_threads,
                      save_every=args.save_every, allow_slow_cpu=args.allow_slow_cpu)

    device = select_torch_device(args.device)
    print(f"[Compute] fitting & 3D eval device = {device if device is not None else 'NumPy/CPU'}", flush=True)

    P = load_problem_no_eye(gnm_path, sp_path, glr["landmark_indices"])
    act = P["active_mask"]
    n_imgs = len(rels)
    subj_ids = glr["subject_ids"]
    subj_names = glr["subjects"]
    challenges = glr["challenges"]

    # Stage 2: EB covariance params (FFHQ cross-domain transfer + NoW in-domain unlabeled EB)
    ffhq_eb = None
    ffhq_eb_p = Path(args.ffhq_eb_json) if args.ffhq_eb_json else None
    if ffhq_eb_p is not None and ffhq_eb_p.exists():
        cand = json.loads(ffhq_eb_p.read_text(encoding="utf-8"))
        if {"eb_temp", "eb_reg_diag", "eb_global", "eb_reg"}.issubset(cand.keys()):
            ffhq_eb = cand
            print(f"[Stage 2] loaded cross-domain FFHQ EB from {ffhq_eb_p}", flush=True)
    if ffhq_eb is None:
        print(f"[Stage 2] FFHQ EB file not found at {ffhq_eb_p}; main methods will use unlabeled in-domain NoW EB", flush=True)

    step_eb = max(1, n_imgs // args.n_eb)
    pick_eb = list(range(0, n_imgs, step_eb))[:args.n_eb]
    now_eb = run_eb_suite(P, glr, pick_eb, ckpt_dir / "now_in_domain_eb_stage.json",
                          device=device, batch_size=args.batch_size)
    primary_eb = ffhq_eb if ffhq_eb is not None else now_eb
    primary_src = "ffhq_transfer" if ffhq_eb is not None else "now_unlabeled"

    # Stage 3: Warm-start fits (all 352 images)
    warm_npz = ckpt_dir / "now_warm_fits.npz"
    if warm_npz.exists():
        w = np.load(warm_npz, allow_pickle=False)
        warm_lins = [dict(R=w["R"][i], t=w["t"][i], lf=float(w["lf"][i]), c=w["c"][i],
                          sig=w["sig"][i], y=w["y"][i], hm_rmse=float(w["hm_rmse"][i]))
                     for i in range(len(w["lf"]))]
        print(f"[cache] {warm_npz.name} ({len(warm_lins)} fits)", flush=True)
    else:
        t0 = time.perf_counter()
        warm_lins = fit_batch_torch(P, glr["coords_roi"][:, act], glr["sigmas_roi"][:, act],
                                    mode="bayes", batch_size=args.batch_size, device=device)
        atomic_savez(
            warm_npz,
            R=np.stack([x["R"] for x in warm_lins]), t=np.stack([x["t"] for x in warm_lins]),
            lf=np.array([x["lf"] for x in warm_lins]), c=np.stack([x["c"] for x in warm_lins]),
            sig=np.stack([x["sig"] for x in warm_lins]), y=np.stack([x["y"] for x in warm_lins]),
            hm_rmse=np.array([x["hm_rmse"] for x in warm_lins]),
        )
        rm = np.array([x["hm_rmse"] for x in warm_lins])
        print(f"[Stage 3] warm-fitted {n_imgs} imgs in {time.perf_counter() - t0:.1f}s "
              f"(p50={np.median(rm):.2f}, p90={np.quantile(rm, 0.9):.2f}, max={rm.max():.2f} px)", flush=True)

    # Load & crop 20 GT scans ONCE (+ unit auto-check)
    scans_dict = {}
    eye_dists = []
    for sname in subj_names:
        s = str(sname)
        lm7 = load_pp_landmarks(Path(ver["lmk_by_subj"][s]))
        v, f = load_obj_mesh(Path(ver["scan_by_subj"][s]))
        eye_dists.append(float(np.linalg.norm(lm7[0] - lm7[3])))
        scans_dict[s] = dict(v_raw=v, f_raw=f, lm7=lm7)
    med_eye = float(np.median(eye_dists))
    scale_scan = 1000.0 if med_eye < 1.0 else 1.0
    if scale_scan != 1.0:
        print(f"[Stage 4] auto-scaled NoW scans from m to mm (median outer_eye={med_eye:.4f})", flush=True)
    else:
        print(f"[Stage 4] NoW scan units confirmed mm (median outer_eye={med_eye:.1f} mm)", flush=True)
    gt_meas = np.zeros((n_imgs, len(NOW_MEAS_NAMES)), dtype=np.float64)
    for s, sd in scans_dict.items():
        sd["lm7"] = sd["lm7"] * scale_scan
        sd["v"], sd["f"] = crop_now_scan(sd["v_raw"] * scale_scan, sd["f_raw"], sd["lm7"])
        del sd["v_raw"], sd["f_raw"]
        lm = sd["lm7"]
        sd["meas_mm"] = np.array([
            np.linalg.norm(lm[0] - lm[3]),
            np.linalg.norm(lm[1] - lm[2]),
            np.linalg.norm(lm[5] - lm[6]),
            np.linalg.norm(0.5 * (lm[1] + lm[2]) - lm[4]),
            np.linalg.norm(lm[0] - lm[5]),
            np.linalg.norm(lm[3] - lm[6]),
        ], dtype=np.float64)
    for i in range(n_imgs):
        gt_meas[i] = scans_dict[str(subj_names[subj_ids[i]])]["meas_mm"]

    # Build method list
    method_specs = [
        ("naive", dict(kind="diag_naive", n_gn=0)),
        ("gnm_style", dict(kind="diag_gnm", n_gn=3)),
        ("temp_ml", dict(kind="diag_scaled", s_reg=primary_eb["eb_temp"]["s_reg"], n_gn=3)),
        ("reg_diag_eb", dict(kind="diag_scaled", s_reg=primary_eb["eb_reg_diag"]["s_reg"], n_gn=3)),
        ("gls_eb_global", dict(kind="gls", par=primary_eb["eb_global"], n_gn=3)),
        ("gls_eb_reg", dict(kind="gls", par=primary_eb["eb_reg"], n_gn=3)),
        ("sandwich_eb", dict(kind="sandwich", par=primary_eb["eb_reg"], n_gn=0)),
    ]
    if ffhq_eb is not None:
        method_specs.extend([
            ("gls_eb_now_reg", dict(kind="gls", par=now_eb["eb_reg"], n_gn=3)),
            ("sandwich_eb_now", dict(kind="sandwich", par=now_eb["eb_reg"], n_gn=0)),
        ])

    summary = dict(
        gnm_commit=GNM_COMMIT, glr_preset="vit_large", eb_source=primary_src,
        n_images=n_imgs, n_subjects=len(subj_names),
        n_landmarks=P["L"], n_excluded_eye=P["n_excluded_eye"],
        ffhq_eb=ffhq_eb, now_in_domain_eb=now_eb,
        methods={},
    )

    for mname, spec in method_specs:
        eval_json = ckpt_dir / f"now_3d_eval_{mname}.json"
        if eval_json.exists():
            summary["methods"][mname] = json.loads(eval_json.read_text(encoding="utf-8"))
            print(f"[cache eval] {mname}", flush=True)
            continue

        m_npz = ckpt_dir / f"now_method_{mname}.npz"
        if m_npz.exists():
            md = np.load(m_npz, allow_pickle=False)
            al, meas_pred, meas_sd = md["alpha_id"], md["meas_pred_mm"], md["meas_sd_mm"]
            sd_iso, sd_norm = md["vtx_sd_iso_mm"], md["vtx_sd_norm_mm"]
            print(f"[cache fit] {mname}", flush=True)
        else:
            t0 = time.perf_counter()
            al, Covs = solve_batch_torch(P, warm_lins, spec, batch_size=min(args.batch_size, 16), device=device)
            v = P["mc"][None] + np.einsum("qdk,nk->nqd", P["mG"], al)
            meas_pred = np.linalg.norm(v, axis=-1) * 1000.0
            u = v / np.linalg.norm(v, axis=-1, keepdims=True)
            g = np.einsum("nqd,qdk->nqk", u, P["mG"])
            meas_sd = np.sqrt(np.maximum(np.einsum("nqk,nkl,nql->nq", g, Covs, g), 1e-12)) * 1000.0
            sd_iso, sd_norm = compute_hm_vertex_sds(P, al, Covs, device=device)
            atomic_savez(
                m_npz, alpha_id=al.astype(np.float32),
                diag_cov_id=np.diagonal(Covs, axis1=-2, axis2=-1).astype(np.float32),
                meas_pred_mm=meas_pred.astype(np.float32), meas_sd_mm=meas_sd.astype(np.float32),
                vtx_sd_iso_mm=sd_iso, vtx_sd_norm_mm=sd_norm,
            )
            print(f"[Stage 3 fit] {mname:16s} done in {time.perf_counter() - t0:.1f}s", flush=True)

        track_a = eval_track_a(meas_pred, meas_sd, gt_meas, subj_ids, challenges)
        reuse_geom = None
        naive_ev_path = ckpt_dir / "now_naive_hm_ev.npz"
        naive_eval_json = ckpt_dir / "now_3d_eval_naive.json"
        naive_npz = ckpt_dir / "now_method_naive.npz"
        if (mname in ("sandwich_eb", "sandwich_eb_now")
                and naive_eval_json.exists() and naive_npz.exists()):
            naive_al = np.load(naive_npz, allow_pickle=False)["alpha_id"]
            if np.allclose(al, naive_al, atol=1e-4):
                naive_tb = json.loads(naive_eval_json.read_text(encoding="utf-8"))["track_b"]
                if naive_ev_path.exists():
                    ev_mat = np.load(naive_ev_path, allow_pickle=False)["ev_mat"]
                else:
                    ev_mat = compute_naive_hm_ev(P, naive_al, scans_dict, subj_ids, subj_names, device=device)
                    atomic_savez(naive_ev_path, ev_mat=ev_mat)
                reuse_geom = (naive_tb, ev_mat)
                print(f"    [reuse geom] {mname} reusing naive Track B & hm_ev (<1s)", flush=True)
        track_b, track_c = eval_3d_tracks_bc(
            P, al, sd_iso, sd_norm, scans_dict, subj_ids, subj_names, challenges, device=device,
            save_ev_path=(naive_ev_path if mname == "naive" else None),
            reuse_geom=reuse_geom,
        )
        m_res = dict(track_a=track_a, track_b=track_b, track_c=track_c)
        atomic_write_json(eval_json, m_res)
        summary["methods"][mname] = m_res
        a0 = track_a["overall"]
        print(f"  [Eval {mname:16s}] bias={a0['signed_bias_mm']:+.2f} RMSE={a0['rmse_mm']:.2f} "
              f"raw90={a0['raw_cov90']:.3f} LOSO={a0['loso_cov90']:.3f} w={a0['loso_width90_mm']:.2f} "
              f"S2M_m={track_b['metrical']['median_mm']:.2f}mm Sp_n={track_c['spearman_norm_med']:+.2f}",
              flush=True)

    atomic_write_json(ckpt_dir / "now_3d_audit_summary.json", summary)
    atomic_write_json(workdir / "now_3d_audit_summary.json", summary)
    render_summary_plot(summary, ckpt_dir / "now_3d_audit_summary.png")
    print_summary_table(summary)
    print(f"wrote {ckpt_dir / 'now_3d_audit_summary.json'} and .png", flush=True)


if __name__ == "__main__":
    main()
