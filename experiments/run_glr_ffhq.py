# /// script
# requires-python = ">=3.12"
# dependencies = ["numpy", "pillow", "ai-edge-litert"]
# ///
"""Run GLR edge_xxs (TFLite) on the local FFHQ sample with 2-pass ROI refinement."""
from __future__ import annotations

import json
from pathlib import Path
import time

from ai_edge_litert.interpreter import Interpreter
import numpy as np
from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parents[1]
GLR_DIR = ROOT / "data" / "glr_edge_xxs"
IMG_DIR = ROOT / "data" / "ffhq_sample"
OUT_DIR = ROOT / "results"


def crop_square_roi(img: np.ndarray, box_xyxy: tuple[float, float, float, float],
                    out_size: int = 448, expansion: float = 0.2):
    """Square crop centered on box, expanded by `expansion`, zero-padded if OOB."""
    x0, y0, x1, y1 = box_xyxy
    cx, cy = 0.5 * (x0 + x1), 0.5 * (y0 + y1)
    side = max(x1 - x0, y1 - y0, 1.0) * (1.0 + expansion)
    sx0, sy0 = cx - 0.5 * side, cy - 0.5 * side
    sx1, sy1 = cx + 0.5 * side, cy + 0.5 * side
    scale = out_size / side
    # PIL crop supports out-of-bounds zero-padding cleanly via transform/paste
    H, W = img.shape[:2]
    src_x0, src_y0 = int(np.floor(sx0)), int(np.floor(sy0))
    src_x1, src_y1 = int(np.ceil(sx1)), int(np.ceil(sy1))
    canvas = np.zeros((src_y1 - src_y0, src_x1 - src_x0, 3), dtype=np.uint8)
    ix0, iy0 = max(src_x0, 0), max(src_y0, 0)
    ix1, iy1 = min(src_x1, W), min(src_y1, H)
    if ix1 > ix0 and iy1 > iy0:
        canvas[iy0 - src_y0:iy1 - src_y0, ix0 - src_x0:ix1 - src_x0] = img[iy0:iy1, ix0:ix1]
    # Exact subpixel square crop via PIL resize with float box
    crop = Image.fromarray(canvas).resize(
        (out_size, out_size),
        Image.Resampling.BILINEAR,
        box=(sx0 - src_x0, sy0 - src_y0, sx1 - src_x0, sy1 - src_y0),
    )
    return np.asarray(crop, dtype=np.uint8), (sx0, sy0, scale)


def run_once(interp: Interpreter, in_idx: int, out_xy: int, out_var: int, roi_img: np.ndarray):
    interp.set_tensor(in_idx, roi_img[None])
    interp.invoke()
    xy = interp.get_tensor(out_xy)[0].astype(np.float32)       # (729, 2)
    var = interp.get_tensor(out_var)[0].reshape(-1).astype(np.float32)  # (729,)
    sig = np.sqrt(np.maximum(var, 0.0))
    return xy, sig


def save_overlay(img: np.ndarray, xy: np.ndarray, sig: np.ndarray,
                 group_masks: dict[str, np.ndarray], dest: Path):
    im = Image.fromarray(img.copy())
    dr = ImageDraw.Draw(im)
    colors = {
        "skin": (0, 220, 80),
        "upper_lip": (255, 220, 0),
        "lower_lip": (255, 180, 0),
        "eyes": (0, 220, 255),
        "teeth": (255, 60, 60),
        "tongue": (255, 0, 220),
    }
    for i in range(len(xy)):
        c = colors["skin"]
        for g in ("upper_lip", "lower_lip", "eyes", "teeth", "tongue"):
            if group_masks[g][i]:
                c = colors[g]
                break
        x, y = float(xy[i, 0]), float(xy[i, 1])
        r = float(np.clip(sig[i] * 0.4, 1.0, 4.0))
        dr.ellipse((x - r, y - r, x + r, y + r), outline=c, fill=c if r <= 2.0 else None)
    im.save(dest)


def main():
    meta = json.loads((GLR_DIR / "metadata.json").read_text())
    lm_meta = meta["signatures"][0]["tasks"][0]["landmarks"]
    lm_idx = np.array(lm_meta["landmark_indices"], dtype=np.int32)
    exp_factor = float(meta["roi_info"]["expansion_factor"])
    roi_size = int(meta["roi_info"]["roi_size"]["width"])

    interp = Interpreter(model_path=str(GLR_DIR / "model.tflite"))
    interp.allocate_tensors()
    in_idx = interp.get_input_details()[0]["index"]
    outs = {o["name"]: o["index"] for o in interp.get_output_details()}
    out_xy = outs[lm_meta["coordinates_key"]]
    out_var = outs[lm_meta["variances_key"]]

    d_gnm = np.load(ROOT / "data" / "gnm_head_v4.npz")
    gnames = [str(n) for n in d_gnm["vertex_group_names"]]
    G = d_gnm["vertex_groups"]
    gmasks = {n: G[gnames.index(n), lm_idx] > 0.5
              for n in ("skin", "upper_lip", "lower_lip", "eyes", "teeth", "tongue")}

    manifest = json.loads((IMG_DIR / "manifest.json").read_text())["items"]
    n = len(manifest)
    coords_img = np.zeros((n, len(lm_idx), 2), dtype=np.float32)
    sigmas_img = np.zeros((n, len(lm_idx)), dtype=np.float32)
    coords_roi = np.zeros((n, len(lm_idx), 2), dtype=np.float32)
    sigmas_roi = np.zeros((n, len(lm_idx)), dtype=np.float32)
    roi_scales = np.zeros(n, dtype=np.float32)
    keys = []

    t0 = time.perf_counter()
    for i, item in enumerate(manifest):
        img = np.asarray(Image.open(IMG_DIR / item["file"]).convert("RGB"), dtype=np.uint8)
        H, W = img.shape[:2]
        # Pass 1: full image
        roi1, (sx1, sy1, sc1) = crop_square_roi(img, (0, 0, W, H), roi_size, expansion=0.0)
        xy1, _ = run_once(interp, in_idx, out_xy, out_var, roi1)
        xy1_img = xy1 / sc1 + np.array([sx1, sy1], dtype=np.float32)
        # Pass 2: expanded square crop around predicted landmarks (skin/face box)
        finite = np.all(np.isfinite(xy1_img), axis=-1)
        pts = xy1_img[finite]
        box = (float(pts[:, 0].min()), float(pts[:, 1].min()),
               float(pts[:, 0].max()), float(pts[:, 1].max()))
        roi2, (sx2, sy2, sc2) = crop_square_roi(img, box, roi_size, expansion=exp_factor)
        xy2, sig2 = run_once(interp, in_idx, out_xy, out_var, roi2)
        xy2_img = xy2 / sc2 + np.array([sx2, sy2], dtype=np.float32)
        sig2_img = sig2 / sc2

        coords_roi[i] = xy2
        sigmas_roi[i] = sig2
        coords_img[i] = xy2_img
        sigmas_img[i] = sig2_img
        roi_scales[i] = sc2
        keys.append(item["key"])
        if i < 3:
            save_overlay(img, xy2_img, sig2_img, gmasks, OUT_DIR / f"glr_overlay_{i}.png")
            # also save roi coordinates range for sanity
            print(f"img {i} ({item['key']}): xy_roi min={xy2.min(0).round(1)} max={xy2.max(0).round(1)} "
                  f"| sigma_roi med={np.median(sig2):.2f} max={sig2.max():.2f} | scale={sc2:.3f}")
    dt = time.perf_counter() - t0
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        OUT_DIR / "ffhq_glr_edge_xxs.npz",
        coords_img=coords_img,
        sigmas_img=sigmas_img,
        coords_roi=coords_roi,
        sigmas_roi=sigmas_roi,
        roi_scales=roi_scales,
        landmark_indices=lm_idx,
        keys=np.array(keys),
    )
    print(f"ran {n} images (2 passes each) in {dt:.1f}s ({dt/n*1e3:.1f} ms/img)")
    print("sigma_roi quantiles (skin/upper_lip/eyes/teeth/tongue):")
    for g in ("skin", "upper_lip", "lower_lip", "eyes", "teeth", "tongue"):
        s = sigmas_roi[:, gmasks[g]]
        print(f"  {g:12s}: p10={np.percentile(s,10):.2f}  p50={np.percentile(s,50):.2f}  p90={np.percentile(s,90):.2f}  max={s.max():.2f}")


if __name__ == "__main__":
    main()
