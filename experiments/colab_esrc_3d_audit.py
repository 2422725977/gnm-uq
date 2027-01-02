"""Self-contained Stirling/ESRC 3D Ground-Truth Audit (133 subjects / 2,168 high-res images).

Extends the NoW validation 3D audit (20 subjects / 352 images) to 133 unique ESRC subjects
by reusing verified math, loaders, fitting, S2M, EB, oracle, and conformal helpers from:
  - colab_now_3d_audit.py
  - colab_now_diag_and_ebfix.py
  - colab_now_conformal_and_glssand.py

Dataset scope (default high-resolution union, 2,168 3D-paired images across 133/133 subjects):
  - fg2018_hq     : 649 images (97 subjects, 1200x1200) from Subset_2D_FG2018.zip
  - free_indoors  : 958 images (421 M + 537 F, 800x1200) from M/F_Free_Indoors.zip
  - free_outdoors : 561 images (239 M + 322 F, 800x1200) from M/F_Free_Outdoors.zip
  - fg2018_lq     : optional (--include-lq), 1,324 images (~163-191 px) from Subset_2D_FG2018.zip

3D ground truth (zero manual .pp clicking):
  - Exact case-insensitive stem pairing across all 133 subjects between FLAME.zip
    (MICA FLAME2020, meters -> x1000 mm) and raw Di3D .obj scans (M_3D_N.zip + F_3D_N.zip, mm).
  - Canonical 7 NoW landmarks extracted via DECA FLAME2020 static landmark embedding
    (static indices [19, 22, 25, 28, 16, 31, 37] == iBUG [36, 39, 42, 45, 33, 48, 54]).
  - Pure 3D oracle fits (reg_lam=25.0) onto all 133 raw Di3D scans to isolate the
    landmark-convention gap (total_bias = scale_bias + shape_glr_bias + convention_gap).

Every stage is atomically checkpointed under --ckpt-dir for seamless Colab resume.
"""
from __future__ import annotations

import argparse
import collections
from concurrent.futures import ThreadPoolExecutor
import gc
import io
import json
import math
import os
from pathlib import Path
import re
import shutil
import sys
import tarfile
import threading
import time
import zipfile

os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")

_THIS_DIR = Path(__file__).resolve().parent
if str(_THIS_DIR) not in sys.path:
    sys.path.insert(0, str(_THIS_DIR))

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image, ImageDraw, ImageOps
from scipy import stats
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation

try:
    import torch
except ImportError:
    torch = None

import colab_now_3d_audit as now_mod
import colab_now_diag_and_ebfix as diag_mod
import colab_now_conformal_and_glssand as conf_mod
import gpu_linalg_t4 as t4_gpu

# Override regime order on shared module so reused evaluators stratify cleanly by ESRC regime.
ESRC_REGIME_ORDER = ("fg2018_hq", "free_indoors", "free_outdoors", "fg2018_lq")
now_mod.CHALLENGE_ORDER = ESRC_REGIME_ORDER

EXTRA_URLS = {
    "flame_lmk_emb": "https://raw.githubusercontent.com/yfeng95/DECA/master/data/landmark_embedding.npy",
    "yunet": "https://github.com/opencv/opencv_zoo/raw/main/models/face_detection_yunet/face_detection_yunet_2023mar.onnx",
}
NOW7_IN_FLAME51 = (19, 22, 25, 28, 16, 31, 37)  # iBUG [36, 39, 42, 45, 33, 48, 54]

CONFORMAL_VARIANTS = (
    "sym_norm",
    "sym_abs",
    "shift_sym_norm_loo",
    "shift_sym_abs_loo",
    "asym_norm",
    "asym_abs",
    "sym_norm_subj_wt",
    "shift_sym_norm_subj_wt",
)
PRIMARY_TRANSFER_METHODS = ("naive", "gnm_style", "reg_diag_eb", "gls_eb_global", "gls_eb_reg", "sandwich_eb")
DIAG_METHODS = ("naive", "gnm_style", "reg_diag_eb", "gls_eb_global", "gls_eb_reg")
YAW_BINS = (
    ("lt15", 0.0, 15.0),
    ("15_30", 15.0, 30.0),
    ("ge30", 30.0, 1e9),
)
ZIPS_2D = (
    "Subset_2D_FG2018.zip",
    "M_Free_Indoors.zip",
    "M_Free_Outdoors.zip",
    "F_Free_Indoors.zip",
    "F_Free_Outdoors.zip",
)


# ----------------------------------------------------------------------------- pure utilities
def parse_esrc_subject_id(name: str) -> str | None:
    m = re.search(r"(?i)([mf]\d{4})", name)
    return m.group(1).upper() if m else None


def extract_yaw_deg(R: np.ndarray) -> float:
    return float(Rotation.from_matrix(R).as_euler("YXZ", degrees=True)[0])


def parse_obj_bytes(raw_bytes: bytes) -> tuple[np.ndarray, np.ndarray]:
    verts, faces = [], []
    for line in raw_bytes.decode("utf-8", errors="ignore").splitlines():
        if line.startswith("v "):
            p = line.split()
            verts.append((float(p[1]), float(p[2]), float(p[3])))
        elif line.startswith("f "):
            toks = line.split()[1:]
            idx = []
            for tk in toks:
                vi = int(tk.split("/")[0])
                idx.append(vi - 1 if vi > 0 else len(verts) + vi)
            for k in range(1, len(idx) - 1):
                faces.append((idx[0], idx[k], idx[k + 1]))
    return np.asarray(verts, dtype=np.float64), np.asarray(faces, dtype=np.int64)


def pack_ragged_scans(scans_dict: dict, subjects: list[str], stems: list[str],
                      lm7_to_raw_med_mm: list[float]) -> dict:
    v_parts, f_parts = [], []
    v_off, f_off = [0], [0]
    lm7_list = []
    for s in subjects:
        sd = scans_dict[s]
        v = np.asarray(sd["v"], dtype=np.float32)
        f = np.asarray(sd["f"], dtype=np.int32)
        v_parts.append(v)
        f_parts.append(f)
        v_off.append(v_off[-1] + len(v))
        f_off.append(f_off[-1] + len(f))
        lm7_list.append(np.asarray(sd["lm7"], dtype=np.float64))
    return dict(
        v_all=np.concatenate(v_parts, axis=0),
        f_all=np.concatenate(f_parts, axis=0),
        v_offsets=np.asarray(v_off, dtype=np.int64),
        f_offsets=np.asarray(f_off, dtype=np.int64),
        lm7_all=np.stack(lm7_list, axis=0),
        subjects=np.asarray(subjects),
        stems=np.asarray(stems),
        lm7_to_raw_med_mm=np.asarray(lm7_to_raw_med_mm, dtype=np.float64),
    )


def unpack_ragged_scans(data: dict) -> tuple[dict, list[str], list[str], np.ndarray]:
    v_all = data["v_all"].astype(np.float64)
    f_all = data["f_all"].astype(np.int64)
    v_off = data["v_offsets"]
    f_off = data["f_offsets"]
    lm7_all = data["lm7_all"].astype(np.float64)
    subjects = [str(s) for s in data["subjects"]]
    stems = [str(s) for s in data["stems"]]
    dists = data["lm7_to_raw_med_mm"].astype(np.float64)
    scans_dict = {}
    for i, s in enumerate(subjects):
        lm = lm7_all[i]
        scans_dict[s] = dict(
            v=v_all[v_off[i]:v_off[i + 1]],
            f=f_all[f_off[i]:f_off[i + 1]],
            lm7=lm,
            meas_mm=diag_mod.compute_6_meas_from_lm7(lm),
        )
    return scans_dict, subjects, stems, dists


def select_linalg_device(device_arg: str = "auto"):
    """Select CUDA device for batched float64 solve_ex/cholesky_ex at real problem sizes (643/713)."""
    if device_arg == "cpu" or torch is None:
        return None
    if not torch.cuda.is_available():
        if device_arg == "cuda":
            raise RuntimeError("CUDA requested (--device cuda) but torch.cuda.is_available() is False")
        return None
    dev = torch.device("cuda")
    try:
        a = torch.eye(643, dtype=torch.float64, device=dev).unsqueeze(0).repeat(2, 1, 1).contiguous()
        b = torch.ones((2, 643, 1), dtype=torch.float64, device=dev)
        torch.linalg.solve_ex(a, b)
        c = torch.eye(713, dtype=torch.float64, device=dev).unsqueeze(0).repeat(2, 1, 1).contiguous()
        torch.linalg.cholesky_ex(c)
        torch.cuda.synchronize()
        return dev
    except Exception as e:
        if device_arg == "cuda":
            raise
        print(f"[Compute] PyTorch CUDA float64 linalg unsupported at real size 643/713 ({e}); "
              "falling back to NumPy/LAPACK CPU", flush=True)
        return None


def select_f32_gpu_device(device_arg: str = "auto"):
    """Select CUDA device for float32 cdist/dgemm/Ericson S2M without requiring sm_75 cuSOLVER."""
    if device_arg == "cpu" or torch is None:
        return None
    if not torch.cuda.is_available():
        if device_arg == "cuda":
            raise RuntimeError("CUDA requested (--device cuda) but torch.cuda.is_available() is False")
        return None
    dev = torch.device("cuda")
    try:
        a = torch.randn(32, 3, dtype=torch.float32, device=dev)
        b = torch.randn(64, 3, dtype=torch.float32, device=dev)
        _ = torch.cdist(a, b)
        x = torch.randn(8, 3, dtype=torch.float64, device=dev)
        r = torch.eye(3, dtype=torch.float64, device=dev)
        _ = x @ r
        p = torch.randn(4, 2, 3, dtype=torch.float32, device=dev)
        _ = now_mod.ericson_point_to_tri_torch(p, p + 0.1, p - 0.1, p + 0.2)
        torch.cuda.synchronize()
        return dev
    except Exception as e:
        if device_arg == "cuda":
            raise
        print(f"[Compute] float32 S2M GPU probe failed ({e}); using CPU KDTree/Ericson", flush=True)
        return None


def assert_all_finite_json(obj, path: str = "root") -> list[str]:
    bad = []
    if isinstance(obj, float):
        if not math.isfinite(obj):
            bad.append(f"{path}={obj}")
    elif isinstance(obj, dict):
        for k, v in obj.items():
            bad.extend(assert_all_finite_json(v, f"{path}.{k}"))
    elif isinstance(obj, (list, tuple)):
        for i, v in enumerate(obj):
            bad.extend(assert_all_finite_json(v, f"{path}[{i}]"))
    return bad


# ----------------------------------------------------------------------------- Stage 0: scans, oracle & 2D manifest
def prepare_esrc_scans(raw_dir: Path, ckpt_dir: Path, model_dir: Path):
    cache_p = ckpt_dir / "esrc_scans_133_cropped.npz"
    emb_path = now_mod.download_file(EXTRA_URLS["flame_lmk_emb"], model_dir / "flame_landmark_embedding.npy", "FLAME lmk emb")
    if cache_p.exists():
        data = dict(np.load(cache_p, allow_pickle=False))
        scans_dict, subjects, stems, dists = unpack_ragged_scans(data)
        print(f"[cache] {cache_p.name}: {len(subjects)} scans, lm7->raw med={np.median(dists):.2f} mm "
              f"(max={np.max(dists):.2f} mm)", flush=True)
        return scans_dict, subjects, stems, dists

    t0 = time.perf_counter()
    emb = np.load(emb_path, allow_pickle=True, encoding="latin1").item()
    lmk_fi = np.asarray(emb["static_lmk_faces_idx"], dtype=np.int32).ravel()
    lmk_bc = np.asarray(emb["static_lmk_bary_coords"], dtype=np.float64).reshape(-1, 3)

    raw_by_stem: dict[str, tuple[str, str]] = {}
    for zn in ("M_3D_N.zip", "F_3D_N.zip"):
        zp = raw_dir / zn
        with zipfile.ZipFile(zp) as zf:
            for nm in sorted(n for n in zf.namelist() if n.lower().endswith(".obj")):
                raw_by_stem[Path(nm).stem.lower()] = (zn, nm)

    scans_dict = {}
    subjects, stems, dists, outer_eyes = [], [], [], []
    with zipfile.ZipFile(raw_dir / "FLAME.zip") as zf_fl, \
         zipfile.ZipFile(raw_dir / "M_3D_N.zip") as zf_m, \
         zipfile.ZipFile(raw_dir / "F_3D_N.zip") as zf_f:
        zmap = {"M_3D_N.zip": zf_m, "F_3D_N.zip": zf_f}
        fl_objs = sorted(n for n in zf_fl.namelist() if n.lower().endswith(".obj"))
        pairs = []
        for fo in fl_objs:
            stem = Path(fo).stem.lower()
            sid = parse_esrc_subject_id(fo)
            if sid is None or stem not in raw_by_stem:
                raise RuntimeError(f"Missing exact stem match for FLAME obj {fo} (sid={sid})")
            pairs.append((sid, stem, fo, raw_by_stem[stem]))
        pairs.sort(key=lambda x: x[0])
        if len(pairs) != len({p[0] for p in pairs}):
            raise RuntimeError("Duplicate subject ID found in FLAME.zip!")
        print(f"[Stage 0] exact FLAME<->raw stem pairs verified: {len(pairs)}/{len(fl_objs)}", flush=True)

        for idx, (sid, stem, fo, (zn, ro)) in enumerate(pairs):
            vf, ff = parse_obj_bytes(zf_fl.read(fo))
            vf_mm = vf * 1000.0
            lm51 = np.einsum("ij,ijk->ik", lmk_bc, vf_mm[ff[lmk_fi]])
            lm7 = lm51[list(NOW7_IN_FLAME51)]
            outer_eye = float(np.linalg.norm(lm7[0] - lm7[3]))
            if not (70.0 <= outer_eye <= 120.0):
                raise RuntimeError(f"Unexpected outer_eye={outer_eye:.2f} mm for {sid} ({fo})")
            vr, fr = parse_obj_bytes(zmap[zn].read(ro))
            d_lm7, _ = cKDTree(vr).query(lm7, k=1)
            med_d = float(np.median(d_lm7))
            vc, fc = now_mod.crop_now_scan(vr, fr, lm7)
            scans_dict[sid] = dict(v=vc, f=fc, lm7=lm7, meas_mm=diag_mod.compute_6_meas_from_lm7(lm7))
            subjects.append(sid)
            stems.append(stem)
            dists.append(med_d)
            outer_eyes.append(outer_eye)
            if (idx + 1) % 25 == 0 or idx + 1 == len(pairs):
                print(f"  [scans] {idx + 1}/{len(pairs)} ({time.perf_counter() - t0:.1f}s) "
                      f"outer_eye med={np.median(outer_eyes):.2f}mm, lm7->raw med={np.median(dists):.2f}mm",
                      flush=True)

    packed = pack_ragged_scans(scans_dict, subjects, stems, dists)
    now_mod.atomic_savez(cache_p, **packed)
    dists_arr = np.asarray(dists, dtype=np.float64)
    print(f"[Stage 0] cached {cache_p.name} ({cache_p.stat().st_size / 1e6:.1f} MB): "
          f"outer_eye={np.median(outer_eyes):.2f} [{np.min(outer_eyes):.1f}, {np.max(outer_eyes):.1f}] mm | "
          f"lm7->raw med={np.median(dists_arr):.2f} p90={np.quantile(dists_arr, 0.9):.2f} max={np.max(dists_arr):.2f} mm",
          flush=True)
    return scans_dict, subjects, stems, dists_arr


def get_or_compute_esrc_oracle(P: dict, scans_dict: dict, subjects: list[str], ckpt_dir: Path,
                               reg_lam: float = 25.0, n_outer: int = 10) -> dict:
    cache_p = ckpt_dir / "esrc_oracle_reg25_133subj.npz"
    n_subj = len(subjects)
    if cache_p.exists():
        d = dict(np.load(cache_p, allow_pickle=False))
        cached_s = [str(x) for x in d["subjects"]]
        if cached_s == list(subjects):
            print(f"[cache] {cache_p.name} ({n_subj} subjects, "
                  f"S2M med={np.median(d['s2m_median_mm']):.3f} mm, s_tpl={np.mean(d['s_template_icp']):.4f})",
                  flush=True)
            return d

    se_T_mm = P["se_T"] * 1000.0
    se_B_mm = P["se_B_id"] * 1000.0
    lm7_T_mm = P["lm7_T"] * 1000.0
    lm7_G_mm = P["lm7_G"] * 1000.0
    se_tris = P["se_tris"]
    se_inc = P["se_inc_tris"]
    tpl_tree = cKDTree(se_T_mm)
    tpl_tri_f32 = se_T_mm[se_tris].astype(np.float32)

    meas_arr = np.zeros((n_subj, len(now_mod.NOW_MEAS_NAMES)), dtype=np.float64)
    alpha_arr = np.zeros((n_subj, P["K_id"]), dtype=np.float64)
    s2m_med = np.zeros(n_subj, dtype=np.float64)
    s2m_mean = np.zeros(n_subj, dtype=np.float64)
    s_tpl = np.zeros(n_subj, dtype=np.float64)
    tpl_rig_med = np.zeros(n_subj, dtype=np.float64)
    alpha_rms = np.zeros(n_subj, dtype=np.float64)
    lm7_off = np.zeros((n_subj, 7, 3), dtype=np.float64)
    lm7_norm = np.zeros((n_subj, 7), dtype=np.float64)
    lm7_tang = np.zeros((n_subj, 7), dtype=np.float64)

    t0 = time.perf_counter()
    for si, sid in enumerate(subjects):
        sd = scans_dict[sid]
        st, _, _, _ = diag_mod.icp_align_return_srt(
            sd["v"], se_T_mm, sd["lm7"], lm7_T_mm,
            with_scale=True, n_icp=15, pred_tree=tpl_tree,
        )
        d_tr, _, _ = now_mod.icp_align_and_s2m(
            sd["v"], se_T_mm, se_tris, se_inc, sd["lm7"], lm7_T_mm,
            with_scale=False, n_icp=15, k_nn=2, pred_tree=tpl_tree, tri_v_f32=tpl_tri_f32,
        )
        s_tpl[si] = st
        tpl_rig_med[si] = float(np.median(d_tr))
        r = diag_mod.fit_3d_oracle_to_scan(
            se_T_mm, se_B_mm, se_tris, se_inc, lm7_T_mm, lm7_G_mm,
            sd["v"], sd["lm7"], reg_lam=reg_lam, n_outer=n_outer,
        )
        meas_arr[si] = r["meas_mm"]
        alpha_arr[si] = r["alpha"]
        s2m_med[si] = r["s2m_median_mm"]
        s2m_mean[si] = r["s2m_mean_mm"]
        alpha_rms[si] = r["alpha_rms"]
        lm7_off[si] = r["lm7_offset_mm"]
        lm7_norm[si] = r["lm7_normal_mm"]
        lm7_tang[si] = r["lm7_tang_mm"]
        if (si + 1) % 25 == 0 or si + 1 == n_subj:
            print(f"  [oracle_reg{reg_lam:.0f}] {si + 1}/{n_subj} ({time.perf_counter() - t0:.1f}s) "
                  f"S2M med={np.median(s2m_med[:si + 1]):.3f} mm", flush=True)

    out = dict(
        subjects=np.asarray(subjects),
        meas_oracle_reg25_mm=meas_arr,
        alpha=alpha_arr,
        s2m_median_mm=s2m_med,
        s2m_mean_mm=s2m_mean,
        s_template_icp=s_tpl,
        tpl_rig_med_mm=tpl_rig_med,
        alpha_rms=alpha_rms,
        lm7_offset_mm=lm7_off,
        lm7_normal_mm=lm7_norm,
        lm7_tang_mm=lm7_tang,
    )
    now_mod.atomic_savez(cache_p, **out)
    return out


def stage_local_2d_zips(raw_dir: Path, local_2d_dir: Path) -> dict[str, Path]:
    local_2d_dir.mkdir(parents=True, exist_ok=True)
    paths = {}
    for zn in ZIPS_2D:
        src = raw_dir / zn
        dst = local_2d_dir / zn
        if not src.exists():
            raise FileNotFoundError(f"Missing 2D zip on Drive: {src}")
        exp_sz = src.stat().st_size
        if dst.exists() and dst.stat().st_size == exp_sz:
            paths[zn] = dst
            continue
        t0 = time.perf_counter()
        tmp = dst.with_suffix(".tmp.zip")
        shutil.copy2(src, tmp)
        os.replace(tmp, dst)
        print(f"[stage 2D] copied {zn} ({exp_sz / 1e6:.1f} MB) in {time.perf_counter() - t0:.1f}s", flush=True)
        paths[zn] = dst
    return paths


def build_esrc_2d_manifest(
    local_zips: dict[str, Path],
    valid_subjects: list[str],
    *,
    include_lq: bool = False,
    max_subjects: int | None = None,
    max_images: int | None = None,
) -> list[dict]:
    valid_set = set(valid_subjects)
    items = []

    def _add(zn: str, member: str, regime: str):
        sid = parse_esrc_subject_id(member)
        if sid is None or sid not in valid_set:
            return
        items.append(dict(
            uid=f"{regime}:{Path(zn).stem}:{member}",
            zip_name=zn,
            member=member,
            subject=sid,
            regime=regime,
            sub_e=("/" in member and regime in ("free_indoors", "free_outdoors")),
        ))

    with zipfile.ZipFile(local_zips["Subset_2D_FG2018.zip"]) as zf:
        for nm in sorted(zf.namelist()):
            nl = nm.lower()
            if not nl.endswith(".jpg") or "__macosx" in nl:
                continue
            if nm.startswith("Subset_2D_FG2018/HQ/"):
                _add("Subset_2D_FG2018.zip", nm, "fg2018_hq")
            elif include_lq and nm.startswith("Subset_2D_FG2018/LQ/"):
                _add("Subset_2D_FG2018.zip", nm, "fg2018_lq")

    for zn, regime in (
        ("M_Free_Indoors.zip", "free_indoors"),
        ("F_Free_Indoors.zip", "free_indoors"),
        ("M_Free_Outdoors.zip", "free_outdoors"),
        ("F_Free_Outdoors.zip", "free_outdoors"),
    ):
        with zipfile.ZipFile(local_zips[zn]) as zf:
            for nm in sorted(zf.namelist()):
                nl = nm.lower()
                if not nl.endswith(".jpg") or "__macosx" in nl:
                    continue
                _add(zn, nm, regime)

    # Deduplicate safety check
    seen = set()
    uniq = []
    for it in items:
        if it["uid"] not in seen:
            seen.add(it["uid"])
            uniq.append(it)
    items = uniq

    if max_subjects is not None:
        # Prefer subjects present in all 3 high-res regimes for realistic smoke testing
        by_s_reg = collections.defaultdict(set)
        for it in items:
            by_s_reg[it["subject"]].add(it["regime"])
        ranked = sorted(by_s_reg.keys(), key=lambda s: (-len(by_s_reg[s]), s))
        keep_s = set(ranked[:max_subjects])
        items = [it for it in items if it["subject"] in keep_s]

    if max_images is not None and len(items) > max_images:
        # Stratified round-robin selection across (subject, regime)
        buckets = collections.defaultdict(list)
        for it in items:
            buckets[(it["regime"], it["subject"])].append(it)
        keys = sorted(buckets.keys())
        picked = []
        rnd = 0
        while len(picked) < max_images:
            added = False
            for k in keys:
                if rnd < len(buckets[k]):
                    picked.append(buckets[k][rnd])
                    added = True
                    if len(picked) >= max_images:
                        break
            if not added:
                break
            rnd += 1
        items = picked

    items.sort(key=lambda x: (ESRC_REGIME_ORDER.index(x["regime"]), x["subject"], x["zip_name"], x["member"]))
    cnt = collections.Counter(it["regime"] for it in items)
    uniq_s = len({it["subject"] for it in items})
    print(f"[manifest] {len(items)} images across {uniq_s} subjects | regimes={dict(cnt)} "
          f"| sub_e={sum(it['sub_e'] for it in items)}", flush=True)
    return items


# ----------------------------------------------------------------------------- Stage 1: YuNet + GLR vit_large
class YuNetSeeding:
    def __init__(self, model_path: Path):
        self._det_hi = cv2.FaceDetectorYN.create(
            str(model_path), "", (320, 320), score_threshold=0.5, nms_threshold=0.3, top_k=5000,
        )
        self._det_lo = cv2.FaceDetectorYN.create(
            str(model_path), "", (320, 320), score_threshold=0.25, nms_threshold=0.3, top_k=5000,
        )

    @staticmethod
    def _pick_best(faces: np.ndarray | None, W: int, H: int, inv_sc: float):
        if faces is None or len(faces) == 0:
            return None, 0.0
        best_box, best_rank, best_score = None, -1.0, 0.0
        cx0, cy0 = 0.5 * W, 0.5 * H
        norm_d = math.hypot(W, H) * 0.5
        for row in faces:
            x, y, w, h = float(row[0]) * inv_sc, float(row[1]) * inv_sc, float(row[2]) * inv_sc, float(row[3]) * inv_sc
            sc = float(row[14])
            if w <= 4.0 or h <= 4.0:
                continue
            bx0, by0 = max(0.0, x), max(0.0, y)
            bx1, by1 = min(float(W), x + w), min(float(H), y + h)
            if bx1 <= bx0 + 4.0 or by1 <= by0 + 4.0:
                continue
            fx, fy = 0.5 * (bx0 + bx1), 0.5 * (by0 + by1)
            dist = math.hypot(fx - cx0, fy - cy0) / max(norm_d, 1.0)
            cw = max(0.35, 1.0 - 0.5 * dist)
            rank = sc * math.sqrt((bx1 - bx0) * (by1 - by0)) * cw
            if rank > best_rank:
                best_rank = rank
                best_box = (bx0, by0, bx1, by1)
                best_score = sc
        return best_box, best_score

    def detect(self, rgb_u8: np.ndarray) -> tuple[tuple[float, float, float, float], str, float]:
        H, W = rgb_u8.shape[:2]
        bgr = np.ascontiguousarray(rgb_u8[:, :, ::-1])
        max_dim = max(H, W)
        if max_dim > 640:
            sc = 640.0 / float(max_dim)
            dw, dh = max(16, int(round(W * sc))), max(16, int(round(H * sc)))
            inp = cv2.resize(bgr, (dw, dh), interpolation=cv2.INTER_AREA)
            inv_sc = 1.0 / sc
        else:
            dw, dh = W, H
            inp = bgr
            inv_sc = 1.0

        self._det_hi.setInputSize((dw, dh))
        _, faces = self._det_hi.detect(inp)
        box, score = self._pick_best(faces, W, H, inv_sc)
        if box is not None:
            return box, "yunet_050", score

        self._det_lo.setInputSize((dw, dh))
        _, faces = self._det_lo.detect(inp)
        box, score = self._pick_best(faces, W, H, inv_sc)
        if box is not None:
            return box, "yunet_025", score

        return (0.0, 0.0, float(W), float(H)), "full_frame", 0.0


def run_esrc_glr(
    local_zips: dict[str, Path],
    manifest: list[dict],
    model_path: Path,
    meta_path: Path,
    yunet_path: Path,
    ckpt_dir: Path,
    *,
    accelerator: str = "auto",
    num_threads: int | None = None,
    save_every: int = 50,
    allow_slow_cpu: bool = False,
) -> dict:
    ckpt_path = ckpt_dir / "esrc_glr_vit_large.npz"
    n = len(manifest)
    uids = np.asarray([it["uid"] for it in manifest])
    subj_uniq = sorted({it["subject"] for it in manifest})
    subj_map = {s: i for i, s in enumerate(subj_uniq)}
    subject_ids = np.asarray([subj_map[it["subject"]] for it in manifest], dtype=np.int32)
    regimes = np.asarray([it["regime"] for it in manifest])
    sub_e_mask = np.asarray([bool(it["sub_e"]) for it in manifest], dtype=bool)
    members = np.asarray([it["member"] for it in manifest])
    zip_names = np.asarray([it["zip_name"] for it in manifest])

    coords_roi = sigmas_roi = done_mask = lm_idx = det_source = det_score = img_wh = None
    if ckpt_path.exists():
        cached = dict(np.load(ckpt_path, allow_pickle=False))
        same_uids = (len(cached.get("uids", [])) == n and np.array_equal(cached["uids"], uids))
        if same_uids and bool(cached["done_mask"].all()):
            cnt = dict(collections.Counter(str(x) for x in cached["det_source"]))
            print(f"[cache] {ckpt_path.name} ({n}/{n} complete) det_source={cnt}", flush=True)
            return cached
        if same_uids:
            coords_roi = cached["coords_roi"].copy()
            sigmas_roi = cached["sigmas_roi"].copy()
            done_mask = cached["done_mask"].astype(bool).copy()
            lm_idx = cached["landmark_indices"]
            det_source = list(cached["det_source"].astype(str))
            det_score = cached["det_score"].copy()
            img_wh = cached["img_wh"].copy()
            print(f"[resume] {ckpt_path.name}: {int(done_mask.sum())}/{n} done", flush=True)

    runner = now_mod.GLRRunner(
        model_path, meta_path, accelerator=accelerator,
        num_threads=num_threads, allow_slow_cpu=allow_slow_cpu,
    )
    roi_size = runner.roi_size
    worker_lock = threading.Lock()
    all_zhandles: list[dict[str, zipfile.ZipFile]] = []
    tls = threading.local()

    def _get_tls():
        if not hasattr(tls, "det"):
            tls.det = YuNetSeeding(yunet_path)
            zh = {zn: zipfile.ZipFile(zp) for zn, zp in local_zips.items()}
            tls.zh = zh
            with worker_lock:
                all_zhandles.append(zh)
        return tls.det, tls.zh

    def _prep_one(idx: int):
        it_p = manifest[idx]
        det_t, zh_t = _get_tls()
        raw_b = zh_t[it_p["zip_name"]].read(it_p["member"])
        with Image.open(io.BytesIO(raw_b)) as im_raw:
            im = ImageOps.exif_transpose(im_raw).convert("RGB")
            img_arr = np.asarray(im, dtype=np.uint8)
        H_p, W_p = img_arr.shape[:2]
        box_p, src_p, sc_p = det_t.detect(img_arr)
        exp_p = 0.45 if src_p != "full_frame" else 0.05
        roi1_p, meta1_p = now_mod.crop_square_roi(img_arr, box_p, roi_size, expansion=exp_p)
        return idx, img_arr, (W_p, H_p), src_p, float(sc_p), roi1_p, meta1_p

    try:
        if lm_idx is None:
            lm_idx = runner.landmark_indices
            coords_roi = np.zeros((n, len(lm_idx), 2), dtype=np.float32)
            sigmas_roi = np.zeros((n, len(lm_idx)), dtype=np.float32)
            done_mask = np.zeros(n, dtype=bool)
            det_source = [""] * n
            det_score = np.zeros(n, dtype=np.float32)
            img_wh = np.zeros((n, 2), dtype=np.int32)

        def _save():
            now_mod.atomic_savez(
                ckpt_path,
                coords_roi=coords_roi, sigmas_roi=sigmas_roi,
                landmark_indices=lm_idx, done_mask=done_mask,
                uids=uids, subject_ids=subject_ids, subjects=np.asarray(subj_uniq),
                regimes=regimes, sub_e_mask=sub_e_mask, members=members, zip_names=zip_names,
                det_source=np.asarray(det_source, dtype="U16"),
                det_score=det_score, img_wh=img_wh,
            )

        # Select QC overlay slots: up to 2 per regime, preferring at least 1 sub_e image
        qc_targets: dict[int, str] = {}
        for rg in ESRC_REGIME_ORDER:
            idxs = np.where(regimes == rg)[0]
            if len(idxs) == 0:
                continue
            qc_targets[int(idxs[0])] = f"{rg}_0"
            sub_e_idxs = [int(i) for i in idxs if sub_e_mask[i]]
            if sub_e_idxs and sub_e_idxs[0] != int(idxs[0]):
                qc_targets[sub_e_idxs[0]] = f"{rg}_sube"
            elif len(idxs) > 1:
                qc_targets[int(idxs[len(idxs) // 2])] = f"{rg}_1"

        todo = np.where(~done_mask)[0].tolist()
        t0 = time.perf_counter()
        newly = 0
        prefetch = 4
        with ThreadPoolExecutor(max_workers=2) as ex:
            buf = collections.deque()
            next_pos = 0
            while next_pos < min(prefetch, len(todo)):
                buf.append(ex.submit(_prep_one, todo[next_pos]))
                next_pos += 1
            while buf:
                i, img, (W, H), src, sc, roi1, (sx1, sy1, sc1) = buf.popleft().result()
                if next_pos < len(todo):
                    buf.append(ex.submit(_prep_one, todo[next_pos]))
                    next_pos += 1
                it = manifest[i]
                img_wh[i] = (W, H)
                det_source[i] = src
                det_score[i] = sc

                xy1, sig1 = runner.infer(roi1)
                xy1_img = xy1 / sc1 + np.array([sx1, sy1], dtype=np.float32)
                ok = np.all(np.isfinite(xy1_img), axis=-1)
                if ok.sum() >= 10:
                    pts = xy1_img[ok]
                    box2 = (float(pts[:, 0].min()), float(pts[:, 1].min()),
                            float(pts[:, 0].max()), float(pts[:, 1].max()))
                    roi2, _ = now_mod.crop_square_roi(img, box2, runner.roi_size, expansion=runner.exp_factor)
                    xy2, sig2 = runner.infer(roi2)
                    coords_roi[i], sigmas_roi[i] = xy2, sig2
                    qc_img, qc_xy = roi2, xy2
                else:
                    coords_roi[i], sigmas_roi[i] = xy1, sig1
                    qc_img, qc_xy = roi1, xy1

                done_mask[i] = True
                newly += 1
                if i in qc_targets:
                    ov = Image.fromarray(qc_img.copy())
                    dr = ImageDraw.Draw(ov)
                    for x_p, y_p in qc_xy[::2]:
                        if np.isfinite(x_p) and np.isfinite(y_p):
                            dr.ellipse((x_p - 1.5, y_p - 1.5, x_p + 1.5, y_p + 1.5), fill=(0, 255, 120))
                    dr.text((6, 6), f"{it['subject']} {src} ({sc:.2f})", fill=(255, 255, 0))
                    ov.save(ckpt_dir / f"esrc_glr_overlay_{qc_targets[i]}.png")

                if newly % save_every == 0 or newly == len(todo):
                    _save()
                if newly == 1 or newly % 25 == 0 or newly == len(todo):
                    el = time.perf_counter() - t0
                    ms_img = el / newly * 1e3
                    rem = len(todo) - newly
                    eta_m = (rem * ms_img / 1e3) / 60.0
                    print(f"  GLR ESRC: {int(done_mask.sum())}/{n} ({el:.1f}s, {ms_img:.1f} ms/img, "
                          f"ETA {eta_m:.1f} min, {runner.backend_label})", flush=True)
        _save()
        cnt = dict(collections.Counter(det_source))
        print(f"[Stage 1] finished {n}/{n} | det_source={cnt}", flush=True)
    finally:
        for zh_d in all_zhandles:
            for zf in zh_d.values():
                zf.close()
        runner.close()
        gc.collect()
        print("[GLRRunner] closed cleanly before PyTorch CUDA stages", flush=True)

    return dict(np.load(ckpt_path, allow_pickle=False))


# ----------------------------------------------------------------------------- Stage 2: warm-start & multi-start EB
def run_esrc_warm_fits(P: dict, glr: dict, ckpt_dir: Path, t4_cfg=None,
                       batch_size: int = 32, save_every: int = 200) -> list[dict]:
    warm_npz = ckpt_dir / "esrc_warm_fits.npz"
    act = P["active_mask"]
    n = len(glr["uids"])
    coords_act = glr["coords_roi"][:, act]
    sigs_act = glr["sigmas_roi"][:, act]

    R_all = np.zeros((n, 3, 3), dtype=np.float64)
    t_all = np.zeros((n, 3), dtype=np.float64)
    lf_all = np.zeros(n, dtype=np.float64)
    c_all = np.zeros((n, P["K"]), dtype=np.float64)
    sig_all = np.zeros((n, P["L"]), dtype=np.float64)
    y_all = np.zeros((n, P["L"], 2), dtype=np.float64)
    hm_rmse = np.zeros(n, dtype=np.float64)
    yaw_deg = np.zeros(n, dtype=np.float64)
    done_mask = np.zeros(n, dtype=bool)

    if warm_npz.exists():
        w = np.load(warm_npz, allow_pickle=False)
        if len(w["lf"]) == n:
            if "done_mask" not in w or bool(w["done_mask"].all()):
                print(f"[cache] {warm_npz.name} ({n}/{n} fits, p50={np.median(w['hm_rmse']):.2f} px)", flush=True)
                return [dict(R=w["R"][i], t=w["t"][i], lf=float(w["lf"][i]), c=w["c"][i],
                             sig=w["sig"][i], y=w["y"][i], hm_rmse=float(w["hm_rmse"][i]),
                             yaw_deg=float(w["yaw_deg"][i])) for i in range(n)]
            R_all[:] = w["R"]; t_all[:] = w["t"]; lf_all[:] = w["lf"]; c_all[:] = w["c"]
            sig_all[:] = w["sig"]; y_all[:] = w["y"]; hm_rmse[:] = w["hm_rmse"]; yaw_deg[:] = w["yaw_deg"]
            done_mask[:] = w["done_mask"].astype(bool)
            print(f"[resume] {warm_npz.name}: {int(done_mask.sum())}/{n} done", flush=True)

    todo = np.where(~done_mask)[0].tolist()
    t0 = time.perf_counter()
    for a in range(0, len(todo), save_every):
        chunk = todo[a:a + save_every]
        if t4_cfg is not None:
            fits = t4_gpu.fit_batch_gpu_t4(
                P, coords_act[chunk], sigs_act[chunk],
                mode="bayes", batch_size=batch_size, cfg=t4_cfg,
            )
        else:
            fits = now_mod.fit_batch_torch(
                P, coords_act[chunk], sigs_act[chunk],
                mode="bayes", batch_size=batch_size, device=None,
            )
        for idx, ft in zip(chunk, fits):
            R_all[idx] = ft["R"]; t_all[idx] = ft["t"]; lf_all[idx] = float(ft["lf"])
            c_all[idx] = ft["c"]; sig_all[idx] = ft["sig"]; y_all[idx] = ft["y"]
            hm_rmse[idx] = float(ft["hm_rmse"])
            yaw_deg[idx] = extract_yaw_deg(ft["R"])
            done_mask[idx] = True
        now_mod.atomic_savez(
            warm_npz,
            R=R_all, t=t_all, lf=lf_all, c=c_all, sig=sig_all, y=y_all,
            hm_rmse=hm_rmse, yaw_deg=yaw_deg, done_mask=done_mask,
        )
        print(f"  [warm-fit] {int(done_mask.sum())}/{n} ({time.perf_counter() - t0:.1f}s) "
              f"p50={np.median(hm_rmse[done_mask]):.2f} p90={np.quantile(hm_rmse[done_mask], 0.9):.2f} "
              f"max={hm_rmse[done_mask].max():.2f} px", flush=True)

    return [dict(R=R_all[i], t=t_all[i], lf=float(lf_all[i]), c=c_all[i],
                 sig=sig_all[i], y=y_all[i], hm_rmse=float(hm_rmse[i]),
                 yaw_deg=float(yaw_deg[i])) for i in range(n)]


def pick_stratified_eb_indices(regimes: np.ndarray, n_eb: int) -> list[int]:
    n = len(regimes)
    target = min(int(n_eb), n)
    if target == n:
        return list(range(n))
    by_rg = {rg: np.where(regimes == rg)[0] for rg in ESRC_REGIME_ORDER if (regimes == rg).any()}
    total_rg = len(by_rg)
    picked = []
    # Proportional allocation with >= 1 per present regime
    quotas = {}
    rem_pool = target
    for rg, idxs in by_rg.items():
        q = max(1, int(round(target * len(idxs) / n)))
        quotas[rg] = min(q, len(idxs))
    while sum(quotas.values()) > target:
        rg_max = max(quotas, key=lambda r: quotas[r])
        if quotas[rg_max] > 1:
            quotas[rg_max] -= 1
        else:
            break
    while sum(quotas.values()) < target:
        for rg in sorted(by_rg, key=lambda r: -(len(by_rg[r]) - quotas[r])):
            if quotas[rg] < len(by_rg[rg]):
                quotas[rg] += 1
                if sum(quotas.values()) == target:
                    break
    for rg, idxs in by_rg.items():
        q = quotas[rg]
        sel = np.linspace(0, len(idxs) - 1, q).round().astype(int)
        picked.extend(int(idxs[k]) for k in sel)
    picked = sorted(set(picked))
    if len(picked) < target:
        for i in range(n):
            if i not in picked:
                picked.append(i)
                if len(picked) == target:
                    break
    return sorted(picked[:target])


def run_esrc_eb_multistart(P: dict, warm_lins: list[dict], pick_eb: list[int], out_json: Path,
                           maxiter_reg: int = 60, t4_cfg=None) -> dict:
    res = now_mod.load_json_if_exists(out_json, {})
    req_keys = ("eb_temp", "eb_reg_diag", "eb_global", "eb_reg_starts", "eb_reg")
    if all(k in res for k in req_keys) and res.get("pick_eb") == pick_eb:
        print(f"[cache] {out_json.name}: glob(rho={res['eb_global']['rho']:.4f}, ell={res['eb_global']['ell_cm']:.2f}cm) "
              f"reg_best={res['eb_reg']['label']}(rho={res['eb_reg']['rho']:.4f}, ell={res['eb_reg']['ell_cm']:.2f}cm)",
              flush=True)
        return res

    eb_lins = diag_mod.build_eb_lins_from_warm(P, warm_lins, pick_eb)
    res["pick_eb"] = pick_eb
    res["n_eb"] = len(pick_eb)

    def _run_eb(per_region, with_corr, maxiter, label, init_s=None, init_corr=None):
        if t4_cfg is not None:
            return t4_gpu.fit_eb_gpu_t4(
                P, eb_lins, per_region=per_region, with_corr=with_corr,
                init_s=init_s, init_corr=init_corr, maxiter=maxiter,
                label=label, cfg=t4_cfg, eb_batch=10,
            )
        return diag_mod.fit_eb_with_fun(
            P, eb_lins, per_region=per_region, with_corr=with_corr,
            init_s=init_s, init_corr=init_corr, maxiter=maxiter, label=label,
        )

    if "eb_temp" not in res:
        res["eb_temp"] = _run_eb(False, False, 40, "esrc_eb_temp")
        now_mod.atomic_write_json(out_json, res)
    if "eb_reg_diag" not in res:
        res["eb_reg_diag"] = _run_eb(True, False, 50, "esrc_eb_reg_diag", init_s=res["eb_temp"]["s_reg"])
        now_mod.atomic_write_json(out_json, res)
    if "eb_global" not in res:
        res["eb_global"] = _run_eb(False, True, 60, "esrc_eb_global",
                                   init_s=res["eb_temp"]["s_reg"], init_corr=(0.6, 0.025))
        now_mod.atomic_write_json(out_json, res)

    starts = res.setdefault("eb_reg_starts", {})
    start_specs = [
        ("from_global", res["eb_global"]["s_reg"], (res["eb_global"]["rho"], res["eb_global"]["ell"])),
        ("balanced", [1.0] * len(now_mod.REGION_NAMES), (0.65, 0.03)),
        ("from_reg_diag", res["eb_reg_diag"]["s_reg"], (0.65, 0.03)),
    ]
    for sname, s0, c0 in start_specs:
        if sname not in starts:
            starts[sname] = _run_eb(True, True, maxiter_reg, f"esrc_eb_reg_{sname}", init_s=s0, init_corr=c0)
            now_mod.atomic_write_json(out_json, res)

    best_key = min(starts, key=lambda k: starts[k]["fun"])
    res["eb_reg"] = starts[best_key]
    res["eb_reg_best_start"] = best_key
    now_mod.atomic_write_json(out_json, res)
    print(f"[Stage 2 EB] best eb_reg={best_key}: fun={res['eb_reg']['fun']:.2f}, "
          f"rho={res['eb_reg']['rho']:.4f}, ell={res['eb_reg']['ell_cm']:.2f}cm", flush=True)
    return res


# ----------------------------------------------------------------------------- fast exact O(S) LOSO conformal
def fast_loso_conformal_variant(
    meas_pred: np.ndarray,
    meas_sd: np.ndarray,
    target: np.ndarray,
    subj_ids: np.ndarray,
    regimes: np.ndarray,
    variant: str,
    *,
    alpha: float = 0.10,
) -> dict:
    """Exact O(S) implementation matching conf_mod.run_conformal_variant to float64 precision."""
    N, Q = meas_pred.shape
    err = target - meas_pred
    sd = np.maximum(meas_sd, 1e-6)
    uniq_s = np.unique(subj_ids)
    n_s_total = len(uniq_s)
    if n_s_total < 2:
        raise ValueError(f"Need >= 2 subjects for LOSO conformal, got {n_s_total}")

    # Precompute subject counts and mean residuals for O(S) LOO-in-fold shift
    s_masks = {s: (subj_ids == s) for s in uniq_s}
    s_counts = {s: int(s_masks[s].sum()) for s in uniq_s}
    s_means = {s: err[s_masks[s]].mean(axis=0) for s in uniq_s}
    sum_all_means = sum(s_means.values())

    lo = np.zeros((N, Q), dtype=np.float64)
    hi = np.zeros((N, Q), dtype=np.float64)
    j6_cov = np.zeros(N, dtype=bool)
    j6_w = np.zeros((N, Q), dtype=np.float64)
    shifts_log = []

    for s in uniq_s:
        te = s_masks[s]
        tr = ~te
        s_tr_ids = subj_ids[tr]
        n_tr = int(tr.sum())
        n_str = n_s_total - 1

        lvl_sym = min(1.0, math.ceil((1.0 - alpha) * (n_tr + 1)) / max(n_tr, 1))
        lvl_tail = min(1.0, math.ceil((1.0 - 0.5 * alpha) * (n_tr + 1)) / max(n_tr, 1))
        lvl_subj = min(1.0, math.ceil((1.0 - alpha) * (n_str + 1)) / max(n_str, 1))

        e_tr = err[tr]
        sd_tr = sd[tr]
        sd_te = sd[te]
        p_te = meas_pred[te]
        wt_tr = conf_mod.subject_equal_weights(s_tr_ids)

        if variant == "sym_norm":
            sc = np.abs(e_tr) / sd_tr
            q = np.quantile(sc, lvl_sym, axis=0)
            hw = q[None, :] * sd_te
            lo[te], hi[te] = p_te - hw, p_te + hw
            qj = float(np.quantile(sc.max(axis=1), lvl_sym))
            hwj = qj * sd_te
            j6_cov[te] = (np.abs(err[te]) <= hwj).all(axis=1)
            j6_w[te] = 2.0 * hwj

        elif variant == "sym_abs":
            sc = np.abs(e_tr)
            q = np.quantile(sc, lvl_sym, axis=0)
            hw = np.broadcast_to(q[None, :], sd_te.shape)
            lo[te], hi[te] = p_te - hw, p_te + hw
            qj = float(np.quantile(sc.max(axis=1), lvl_sym))
            hwj = np.full_like(sd_te, qj)
            j6_cov[te] = (np.abs(err[te]) <= hwj).all(axis=1)
            j6_w[te] = 2.0 * hwj

        elif variant in ("shift_sym_norm_loo", "shift_sym_abs_loo", "shift_sym_norm_subj_wt"):
            sum_tr_means = sum_all_means - s_means[s]
            b_full = sum_tr_means / max(n_str, 1)
            shifts_log.append(b_full)
            if n_str >= 2:
                b_per_row = np.empty_like(e_tr)
                for k in uniq_s:
                    if k == s:
                        continue
                    b_per_row[s_tr_ids == k] = (sum_tr_means - s_means[k]) / (n_str - 1)
                e_loo = e_tr - b_per_row
            else:
                e_loo = e_tr.copy()

            use_norm = variant != "shift_sym_abs_loo"
            sc = (np.abs(e_loo) / sd_tr) if use_norm else np.abs(e_loo)
            if variant == "shift_sym_norm_subj_wt":
                q = conf_mod.weighted_quantile_2d(sc, wt_tr, lvl_subj)
                qj = conf_mod.weighted_quantile_1d(sc.max(axis=1), wt_tr, lvl_subj)
            else:
                q = np.quantile(sc, lvl_sym, axis=0)
                qj = float(np.quantile(sc.max(axis=1), lvl_sym))

            hw = (q[None, :] * sd_te) if use_norm else np.broadcast_to(q[None, :], sd_te.shape)
            ctr = p_te + b_full[None, :]
            lo[te], hi[te] = ctr - hw, ctr + hw
            hwj = (qj * sd_te) if use_norm else np.full_like(sd_te, qj)
            j6_cov[te] = (np.abs(target[te] - ctr) <= hwj).all(axis=1)
            j6_w[te] = 2.0 * hwj

        elif variant == "asym_norm":
            z_tr = e_tr / sd_tr
            q_lo = -np.quantile(-z_tr, lvl_tail, axis=0)
            q_hi = np.quantile(z_tr, lvl_tail, axis=0)
            lo[te] = p_te + q_lo[None, :] * sd_te
            hi[te] = p_te + q_hi[None, :] * sd_te
            lvl_j = min(1.0, math.ceil((1.0 - alpha / (2.0 * Q)) * (n_tr + 1)) / max(n_tr, 1))
            qj_lo = -np.quantile(-z_tr, lvl_j, axis=0)
            qj_hi = np.quantile(z_tr, lvl_j, axis=0)
            loj = p_te + qj_lo[None, :] * sd_te
            hij = p_te + qj_hi[None, :] * sd_te
            j6_cov[te] = ((target[te] >= loj) & (target[te] <= hij)).all(axis=1)
            j6_w[te] = hij - loj

        elif variant == "asym_abs":
            q_lo = -np.quantile(-e_tr, lvl_tail, axis=0)
            q_hi = np.quantile(e_tr, lvl_tail, axis=0)
            lo[te] = p_te + q_lo[None, :]
            hi[te] = p_te + q_hi[None, :]
            lvl_j = min(1.0, math.ceil((1.0 - alpha / (2.0 * Q)) * (n_tr + 1)) / max(n_tr, 1))
            qj_lo = -np.quantile(-e_tr, lvl_j, axis=0)
            qj_hi = np.quantile(e_tr, lvl_j, axis=0)
            loj = p_te + qj_lo[None, :]
            hij = p_te + qj_hi[None, :]
            j6_cov[te] = ((target[te] >= loj) & (target[te] <= hij)).all(axis=1)
            j6_w[te] = hij - loj

        elif variant == "sym_norm_subj_wt":
            sc = np.abs(e_tr) / sd_tr
            q = conf_mod.weighted_quantile_2d(sc, wt_tr, lvl_subj)
            hw = q[None, :] * sd_te
            lo[te], hi[te] = p_te - hw, p_te + hw
            qj = conf_mod.weighted_quantile_1d(sc.max(axis=1), wt_tr, lvl_subj)
            hwj = qj * sd_te
            j6_cov[te] = (np.abs(err[te]) <= hwj).all(axis=1)
            j6_w[te] = 2.0 * hwj

        else:
            raise ValueError(f"Unknown conformal variant: {variant}")

    hit = (target >= lo) & (target <= hi)
    width = hi - lo
    subj_covs = np.asarray([float(hit[s_masks[s]].mean()) for s in uniq_s], dtype=np.float64)

    per_regime = {}
    for rg in ESRC_REGIME_ORDER:
        m = regimes == rg
        if m.any():
            per_regime[rg] = dict(
                n=int(m.sum()),
                cov90=float(hit[m].mean()),
                width90_mm=float(width[m].mean()),
                joint6_cov90=float(j6_cov[m].mean()),
            )
    per_meas = {}
    mean_shift = np.mean(shifts_log, axis=0) if shifts_log else None
    for qi, nm in enumerate(now_mod.NOW_MEAS_NAMES):
        item = dict(cov90=float(hit[:, qi].mean()), width90_mm=float(width[:, qi].mean()))
        if mean_shift is not None:
            item["mean_shift_mm"] = float(mean_shift[qi])
        per_meas[nm] = item

    return dict(
        cov90=float(hit.mean()),
        width90_mm=float(width.mean()),
        joint6_cov90=float(j6_cov.mean()),
        joint6_width_mm=float(j6_w.mean()),
        subj_cov_mean=float(subj_covs.mean()),
        subj_cov_std=float(subj_covs.std()),
        subj_cov_min=float(subj_covs.min()),
        subj_cov_max=float(subj_covs.max()),
        per_regime=per_regime,
        per_measurement=per_meas,
    )


def run_cross_dataset_conformal_transfer(
    cal_pred: np.ndarray, cal_sd: np.ndarray, cal_target: np.ndarray, cal_subj: np.ndarray,
    te_pred: np.ndarray, te_sd: np.ndarray, te_target: np.ndarray, te_subj: np.ndarray,
    *,
    alpha: float = 0.10,
) -> dict:
    """Calibrate conformal quantiles on one cohort and evaluate strictly zero-shot on the other."""
    e_cal = cal_target - cal_pred
    sd_cal = np.maximum(cal_sd, 1e-6)
    sd_te = np.maximum(te_sd, 1e-6)
    n_cal = len(cal_pred)
    uniq_cal = np.unique(cal_subj)
    n_scal = len(uniq_cal)
    lvl = min(1.0, math.ceil((1.0 - alpha) * (n_cal + 1)) / max(n_cal, 1))
    lvl_s = min(1.0, math.ceil((1.0 - alpha) * (n_scal + 1)) / max(n_scal, 1))
    wt_cal = conf_mod.subject_equal_weights(cal_subj)
    uniq_te = np.unique(te_subj)

    def _pack(lo, hi, j6_hit, j6_w):
        hit = (te_target >= lo) & (te_target <= hi)
        w = hi - lo
        scovs = np.asarray([float(hit[te_subj == s].mean()) for s in uniq_te], dtype=np.float64)
        return dict(
            cov90=float(hit.mean()),
            width90_mm=float(w.mean()),
            joint6_cov90=float(j6_hit.mean()),
            joint6_width_mm=float(j6_w.mean()),
            subj_cov_std=float(scovs.std()),
        )

    out = {}
    # sym_norm
    sc = np.abs(e_cal) / sd_cal
    q = np.quantile(sc, lvl, axis=0)
    hw = q[None, :] * sd_te
    qj = float(np.quantile(sc.max(axis=1), lvl))
    hwj = qj * sd_te
    out["sym_norm"] = _pack(te_pred - hw, te_pred + hw, (np.abs(te_target - te_pred) <= hwj).all(axis=1), 2.0 * hwj)

    # sym_abs
    sc_a = np.abs(e_cal)
    qa = np.quantile(sc_a, lvl, axis=0)
    hwa = np.broadcast_to(qa[None, :], sd_te.shape)
    qja = float(np.quantile(sc_a.max(axis=1), lvl))
    hwja = np.full_like(sd_te, qja)
    out["sym_abs"] = _pack(te_pred - hwa, te_pred + hwa, (np.abs(te_target - te_pred) <= hwja).all(axis=1), 2.0 * hwja)

    # shift_sym_norm (LOO shift on cal cohort)
    s_means = {s: e_cal[cal_subj == s].mean(axis=0) for s in uniq_cal}
    sum_m = sum(s_means.values())
    b_full = sum_m / max(n_scal, 1)
    if n_scal >= 2:
        b_row = np.empty_like(e_cal)
        for k in uniq_cal:
            b_row[cal_subj == k] = (sum_m - s_means[k]) / (n_scal - 1)
        e_loo = e_cal - b_row
    else:
        e_loo = e_cal
    sc_sh = np.abs(e_loo) / sd_cal
    qsh = np.quantile(sc_sh, lvl, axis=0)
    hwsh = qsh[None, :] * sd_te
    ctr = te_pred + b_full[None, :]
    qjsh = float(np.quantile(sc_sh.max(axis=1), lvl))
    hwjsh = qjsh * sd_te
    out["shift_sym_norm"] = _pack(ctr - hwsh, ctr + hwsh, (np.abs(te_target - ctr) <= hwjsh).all(axis=1), 2.0 * hwjsh)

    # sym_norm_subj_wt
    qw = conf_mod.weighted_quantile_2d(sc, wt_cal, lvl_s)
    hww = qw[None, :] * sd_te
    qjw = conf_mod.weighted_quantile_1d(sc.max(axis=1), wt_cal, lvl_s)
    hwjw = qjw * sd_te
    out["sym_norm_subj_wt"] = _pack(te_pred - hww, te_pred + hww, (np.abs(te_target - te_pred) <= hwjw).all(axis=1), 2.0 * hwjw)
    return out


# ----------------------------------------------------------------------------- Stage 3: GLS empirical LW sandwich
def compute_esrc_gls_emp_lw(
    P: dict,
    warm_lins: list[dict],
    par_w: dict,
    pick_eb: list[int],
    al_ref: np.ndarray,
    ckpt_dir: Path,
    *,
    s2m_device=None,
) -> tuple[dict, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    m_npz = ckpt_dir / "esrc_method_gls_global_sand_emp_lw.npz"
    diag_json = ckpt_dir / "esrc_gls_emp_lw_diag.json"
    if m_npz.exists() and diag_json.exists():
        md = np.load(m_npz, allow_pickle=False)
        diag_info = json.loads(diag_json.read_text(encoding="utf-8"))
        print("[cache fit] gls_global_sand_emp_lw", flush=True)
        return (diag_info, md["alpha_id"], md["meas_pred_mm"], md["meas_sd_mm"],
                md["vtx_sd_iso_mm"], md["vtx_sd_norm_mm"])

    N, L, K_id = len(warm_lins), P["L"], P["K_id"]
    prior = P["prior_map"]
    diag_prior = np.diag(prior)
    s_w = np.asarray(par_w["s_reg"], dtype=np.float64)
    rho_w = float(par_w["rho"])
    C_w = (1.0 - rho_w) * np.eye(L) + rho_w * now_mod.se_kernel(P["Dist"], float(par_w["ell"]))

    t0 = time.perf_counter()
    cached_eb = {}
    phis, dfs, Z_rows = [], [], []
    for idx in pick_eb:
        fit = conf_mod._fit_gls_one(P, warm_lins[idx], C_w, s_w, n_gn=3)
        phis.append(fit["phi"]); dfs.append(fit["eff_df"])
        z_i = fit["resid"] / np.maximum(fit["sig"][:, None], 1e-6)
        Z_rows.append(z_i[:, 0]); Z_rows.append(z_i[:, 1])
        cached_eb[idx] = fit

    df_mean = float(np.mean(dfs))
    lev_factor = float((2.0 * L) / max(2.0 * L - df_mean, 1.0))
    Z_mat = np.asarray(Z_rows, dtype=np.float64)
    lw = conf_mod.ledoit_wolf_corr_from_rows(Z_mat)
    C_lw = lw["C_lw"] * lev_factor
    sand_id_err = conf_mod.verify_sandwich_identity(cached_eb[pick_eb[0]]["J"], cached_eb[pick_eb[0]]["Sinv"], prior)
    if sand_id_err > 1e-8:
        raise RuntimeError(f"Sandwich algebra identity failed: {sand_id_err}")

    phis_arr = np.asarray(phis, dtype=np.float64)
    print(f"  [emp_lw Pass 1: n_eb={len(pick_eb)}] {time.perf_counter() - t0:.1f}s | df={df_mean:.1f} "
          f"phi_med={np.median(phis_arr):.4f} shrink={lw['shrinkage']:.4f} sand_err={sand_id_err:.2e}",
          flush=True)

    V_hm = len(P["hm_in_se"])
    B_hm = P["se_B_id"][P["hm_in_se"]]
    B_hm_flat = B_hm.reshape(V_hm * 3, K_id)
    se_T, se_B, se_tris, hm_idx = P["se_T"], P["se_B_id"], P["se_tris"], P["hm_in_se"]

    al_out = np.zeros((N, K_id), dtype=np.float64)
    diag_cov_out = np.zeros((N, K_id), dtype=np.float64)
    meas_pred = np.zeros((N, len(now_mod.NOW_MEAS_NAMES)), dtype=np.float64)
    meas_sd = np.zeros((N, len(now_mod.NOW_MEAS_NAMES)), dtype=np.float64)
    sd_iso = np.zeros((N, V_hm), dtype=np.float32)
    sd_norm = np.zeros((N, V_hm), dtype=np.float32)
    min_eig_worst = 1e18

    if s2m_device is not None and s2m_device.type == "cuda":
        B_hm_t = torch.as_tensor(B_hm_flat, dtype=torch.float32, device=s2m_device)
        B_hm3_t = torch.as_tensor(B_hm, dtype=torch.float32, device=s2m_device)
    else:
        B_hm_t = B_hm3_t = None

    pick_set = set(pick_eb)
    t1 = time.perf_counter()
    for i in range(N):
        fit = cached_eb.pop(i) if i in pick_set else conf_mod._fit_gls_one(P, warm_lins[i], C_w, s_w, n_gn=3)
        al_i = fit["c"][:K_id]
        al_out[i] = al_i
        sig = fit["sig"]
        JW = fit["JW"]
        Je, Jo = JW[0::2].T, JW[1::2].T
        H_inv = fit["H_inv"]
        Sm_lw = sig[:, None] * C_lw * sig[None, :]
        M_lw = Je @ (Sm_lw @ Je.T) + Jo @ (Sm_lw @ Jo.T) + diag_prior
        Cov_i, me = conf_mod._psd_check_and_clip((H_inv @ M_lw @ H_inv)[7:7 + K_id, 7:7 + K_id], "gls_global_sand_emp_lw")
        min_eig_worst = min(min_eig_worst, me)
        diag_cov_out[i] = np.diag(Cov_i)
        mp, ms = conf_mod._meas_stats_from_cov(P, al_i, Cov_i)
        meas_pred[i], meas_sd[i] = mp, ms

        V_i = se_T + np.einsum("vdk,k->vd", se_B, al_i)
        n_v = now_mod.compute_vertex_normals(V_i, se_tris)[hm_idx]
        if B_hm_t is not None:
            C_t = torch.as_tensor(Cov_i, dtype=torch.float32, device=s2m_device)
            U = torch.matmul(B_hm_t, C_t)
            var_3d = (U * B_hm_t).sum(dim=-1).view(V_hm, 3).sum(dim=-1)
            sd_iso[i] = (torch.sqrt(torch.clamp(var_3d / 3.0, min=1e-12)) * 1000.0).cpu().numpy()
            n_t = torch.as_tensor(n_v, dtype=torch.float32, device=s2m_device)
            g_v = (n_t.unsqueeze(-1) * B_hm3_t).sum(dim=1)
            var_n = (torch.matmul(g_v, C_t) * g_v).sum(dim=-1)
            sd_norm[i] = (torch.sqrt(torch.clamp(var_n, min=1e-12)) * 1000.0).cpu().numpy()
        else:
            U = B_hm_flat @ Cov_i
            var_3d = (U * B_hm_flat).sum(axis=-1).reshape(V_hm, 3).sum(axis=-1)
            sd_iso[i] = np.sqrt(np.maximum(var_3d / 3.0, 1e-12)) * 1000.0
            g_v = (n_v[:, :, None] * B_hm).sum(axis=1)
            var_n = ((g_v @ Cov_i) * g_v).sum(axis=-1)
            sd_norm[i] = np.sqrt(np.maximum(var_n, 1e-12)) * 1000.0
        if N >= 200 and (i + 1) % 250 == 0:
            print(f"    [emp_lw] {i + 1}/{N} ({time.perf_counter() - t1:.1f}s)", flush=True)

    max_dalpha = float(np.max(np.abs(al_out - al_ref)))
    print(f"  [emp_lw Pass 2] {N} imgs in {time.perf_counter() - t1:.1f}s | max|dalpha|={max_dalpha:.3e} | min_eig={min_eig_worst:.3e}",
          flush=True)
    diag_info = dict(
        n_eb=len(pick_eb), n_vec=int(Z_mat.shape[0]), eff_df_mean=df_mean, lev_factor=lev_factor,
        phi_median=float(np.median(phis_arr)), phi_mean=float(np.mean(phis_arr)),
        lw_shrinkage=float(lw["shrinkage"]), lw_diag_mean=float(lw["diag_mean"]),
        lw_offdiag_abs_mean=float(lw["offdiag_abs_mean"]),
        lw_eig_min=float(lw["eig_min"]), lw_eig_max=float(lw["eig_max"]),
        sandwich_identity_err=float(sand_id_err),
        max_abs_dalpha_vs_gls_global=max_dalpha,
        min_eig_worst=float(min_eig_worst),
    )
    now_mod.atomic_savez(
        m_npz,
        alpha_id=al_out.astype(np.float32), diag_cov_id=diag_cov_out.astype(np.float32),
        meas_pred_mm=meas_pred.astype(np.float32), meas_sd_mm=meas_sd.astype(np.float32),
        vtx_sd_iso_mm=sd_iso, vtx_sd_norm_mm=sd_norm,
    )
    now_mod.atomic_write_json(diag_json, diag_info)
    return diag_info, al_out, meas_pred, meas_sd, sd_iso, sd_norm


# ----------------------------------------------------------------------------- Stage 4: bias decomp & NoW transfer
def run_3way_bias_decomp(
    P: dict,
    scans_dict: dict,
    subjects: list[str],
    subj_ids: np.ndarray,
    gt_meas: np.ndarray,
    oracle_data: dict,
    method_data: dict[str, dict],
) -> dict:
    se_T_mm = P["se_T"] * 1000.0
    se_B_mm = P["se_B_id"] * 1000.0
    lm7_T_mm = P["lm7_T"] * 1000.0
    lm7_G_mm = P["lm7_G"] * 1000.0
    n_imgs = len(subj_ids)
    oracle_imgs = oracle_data["meas_oracle_reg25_mm"][subj_ids]
    conv_gap_mean = np.mean(oracle_imgs - gt_meas, axis=0)

    out = dict(
        n_subjects=len(subjects),
        n_images=n_imgs,
        template_s_icp_mean=float(np.mean(oracle_data["s_template_icp"])),
        template_s_icp_std=float(np.std(oracle_data["s_template_icp"])),
        template_rig_s2m_med_mm=float(np.median(oracle_data["tpl_rig_med_mm"])),
        oracle_reg25_s2m_med_mm=float(np.median(oracle_data["s2m_median_mm"])),
        oracle_reg25_s2m_mean_mm=float(np.mean(oracle_data["s2m_mean_mm"])),
        oracle_reg25_alpha_rms_mean=float(np.mean(oracle_data["alpha_rms"])),
        lm7_offset_mean_mm=np.mean(oracle_data["lm7_offset_mm"], axis=0).tolist(),
        lm7_normal_mean_mm=np.mean(oracle_data["lm7_normal_mm"], axis=0).tolist(),
        lm7_tang_mean_mm=np.mean(oracle_data["lm7_tang_mm"], axis=0).tolist(),
        convention_gap_mean_mm={nm: float(conv_gap_mean[q]) for q, nm in enumerate(now_mod.NOW_MEAS_NAMES)},
        max_identity_err_mm=0.0,
        methods={},
    )
    max_id_err = 0.0
    for mname in DIAG_METHODS:
        if mname not in method_data:
            continue
        al = method_data[mname]["alpha_id"].astype(np.float64)
        pred_meas = method_data[mname]["meas_pred_mm"].astype(np.float64)
        pred_sd = method_data[mname]["meas_sd_mm"].astype(np.float64)
        s_icp = np.zeros(n_imgs, dtype=np.float64)
        scaled_meas = np.zeros_like(pred_meas)
        # Speed up ICP by sampling up to 133 subjects' cached trees
        for i in range(n_imgs):
            sd = scans_dict[subjects[subj_ids[i]]]
            pv = se_T_mm + np.einsum("vdk,k->vd", se_B_mm, al[i])
            plm = lm7_T_mm + np.einsum("qdk,k->qd", lm7_G_mm, al[i])
            s_i, _, _, _ = diag_mod.icp_align_return_srt(
                sd["v"], pv, sd["lm7"], plm, with_scale=True, n_icp=10,
            )
            s_icp[i] = s_i
            scaled_meas[i] = s_i * pred_meas[i]
        total_b = np.mean(pred_meas - gt_meas, axis=0)
        scale_b = np.mean(pred_meas - scaled_meas, axis=0)
        shape_b = np.mean(scaled_meas - oracle_imgs, axis=0)
        conv_b = np.mean(oracle_imgs - gt_meas, axis=0)
        id_err = float(np.max(np.abs(total_b - (scale_b + shape_b + conv_b))))
        max_id_err = max(max_id_err, id_err)

        # Within-subject scale SD
        uniq_s = np.unique(subj_ids)
        ws = [float(np.std(s_icp[subj_ids == s])) for s in uniq_s if (subj_ids == s).sum() >= 2]
        err_orc = pred_meas - oracle_imgs
        az_orc = np.abs(err_orc / np.maximum(pred_sd, 1e-6))
        out["methods"][mname] = dict(
            s_icp_mean=float(np.mean(s_icp)),
            s_icp_within_std_mean=float(np.mean(ws)) if ws else 0.0,
            vs_oracle_rmse_mm=float(np.sqrt(np.mean(err_orc ** 2))),
            vs_oracle_raw90=float((az_orc <= now_mod.Z90).mean()),
            identity_err_mm=id_err,
            per_measurement={
                nm: dict(
                    total_mm=float(total_b[q]),
                    scale_mm=float(scale_b[q]),
                    shape_glr_mm=float(shape_b[q]),
                    convention_mm=float(conv_b[q]),
                )
                for q, nm in enumerate(now_mod.NOW_MEAS_NAMES)
            },
        )
    out["max_identity_err_mm"] = float(max_id_err)
    return out


def load_now_gt_from_tar(now_cache_tar: Path, now_subjects: list[str]) -> np.ndarray | None:
    if now_cache_tar is None or not now_cache_tar.exists():
        return None
    pp_by_subj = {}
    with tarfile.open(now_cache_tar, "r") as tf:
        for mem in tf.getmembers():
            if mem.isfile() and mem.name.lower().endswith(".pp"):
                # Match subject folder or filename prefix
                stem = Path(mem.name).stem
                parts = mem.name.split("/")
                for s in now_subjects:
                    if s in parts or stem == s or stem.startswith(s):
                        raw = tf.extractfile(mem).read().decode("utf-8", errors="ignore")
                        import xml.etree.ElementTree as ET
                        root = ET.fromstring(raw)
                        pts = [[float(el.attrib["x"]), float(el.attrib["y"]), float(el.attrib["z"])]
                               for el in root.findall(".//point")]
                        if len(pts) == 7:
                            pp_by_subj[s] = np.asarray(pts, dtype=np.float64)
                            break
    if len(pp_by_subj) != len(now_subjects):
        print(f"[transfer] NoW tar .pp incomplete ({len(pp_by_subj)}/{len(now_subjects)}); skipping raw gt_meas transfer",
              flush=True)
        return None
    arr = np.stack([diag_mod.compute_6_meas_from_lm7(pp_by_subj[s]) for s in now_subjects], axis=0)
    eye_med = float(np.median(arr[:, 0]))
    if eye_med < 1.0:
        arr = arr * 1000.0
    return arr


def evaluate_cross_dataset_transfers(
    now_ckpt_dir: Path | None,
    now_cache_tar: Path | None,
    esrc_method_data: dict[str, dict],
    esrc_subj_ids: np.ndarray,
    esrc_gt_meas: np.ndarray,
    esrc_oracle_imgs: np.ndarray,
) -> dict | None:
    if now_ckpt_dir is None or not now_ckpt_dir.exists():
        return None
    glr_p = now_ckpt_dir / "now_glr_vit_large.npz"
    orc_p = now_ckpt_dir / "now_oracle_reg25_20subj.npz"
    if not (glr_p.exists() and orc_p.exists()):
        print(f"[transfer] missing NoW artifacts in {now_ckpt_dir}; skipping cross-dataset transfer", flush=True)
        return None
    ng = np.load(glr_p, allow_pickle=False)
    now_subj_ids = ng["subject_ids"].astype(np.int32)
    now_subjects = [str(s) for s in ng["subjects"]]
    now_orc_subj = np.load(orc_p, allow_pickle=False)["meas_oracle_reg25_mm"].astype(np.float64)
    now_orc_imgs = now_orc_subj[now_subj_ids]
    now_gt_subj = load_now_gt_from_tar(now_cache_tar, now_subjects) if now_cache_tar else None
    now_gt_imgs = now_gt_subj[now_subj_ids] if now_gt_subj is not None else None

    out = dict(oracle_reg25={}, gt_meas_raw={} if now_gt_imgs is not None else None)
    for mname in PRIMARY_TRANSFER_METHODS:
        m_p = now_ckpt_dir / f"now_method_{mname}.npz"
        if mname not in esrc_method_data or not m_p.exists():
            continue
        nd = np.load(m_p, allow_pickle=False)
        n_pred = nd["meas_pred_mm"].astype(np.float64)
        n_sd = nd["meas_sd_mm"].astype(np.float64)
        e_pred = esrc_method_data[mname]["meas_pred_mm"].astype(np.float64)
        e_sd = esrc_method_data[mname]["meas_sd_mm"].astype(np.float64)
        out["oracle_reg25"][mname] = dict(
            esrc_to_now=run_cross_dataset_conformal_transfer(
                e_pred, e_sd, esrc_oracle_imgs, esrc_subj_ids,
                n_pred, n_sd, now_orc_imgs, now_subj_ids,
            ),
            now_to_esrc=run_cross_dataset_conformal_transfer(
                n_pred, n_sd, now_orc_imgs, now_subj_ids,
                e_pred, e_sd, esrc_oracle_imgs, esrc_subj_ids,
            ),
        )
        if now_gt_imgs is not None:
            out["gt_meas_raw"][mname] = dict(
                esrc_to_now=run_cross_dataset_conformal_transfer(
                    e_pred, e_sd, esrc_gt_meas, esrc_subj_ids,
                    n_pred, n_sd, now_gt_imgs, now_subj_ids,
                ),
                now_to_esrc=run_cross_dataset_conformal_transfer(
                    n_pred, n_sd, now_gt_imgs, now_subj_ids,
                    e_pred, e_sd, esrc_gt_meas, esrc_subj_ids,
                ),
            )
    return out


def compute_yaw_and_filtered_metrics(meas_pred, meas_sd, target, yaw_deg, hm_rmse):
    err = meas_pred - target
    abs_z = np.abs(err / np.maximum(meas_sd, 1e-6))
    yaw_abs = np.abs(yaw_deg)
    by_yaw = {}
    for label, lo, hi in YAW_BINS:
        m = (yaw_abs >= lo) & (yaw_abs < hi)
        if m.any():
            by_yaw[label] = dict(
                n=int(m.sum()),
                rmse_mm=float(np.sqrt(np.mean(err[m] ** 2))),
                raw_cov90=float((abs_z[m] <= now_mod.Z90).mean()),
            )
    m_f = hm_rmse <= 5.0
    filt = dict(n=int(m_f.sum()), frac=float(m_f.mean()))
    if m_f.any():
        filt["rmse_mm"] = float(np.sqrt(np.mean(err[m_f] ** 2)))
        filt["raw_cov90"] = float((abs_z[m_f] <= now_mod.Z90).mean())
    return dict(by_yaw_abs=by_yaw, rmse_le_5px=filt)


# ----------------------------------------------------------------------------- plotting & reporting
def render_esrc_summary_plot(summary: dict, out_png: Path) -> None:
    methods = list(summary["methods"].keys())
    labels = [m.replace("gls_eb_", "GLS-").replace("gls_global_sand_emp_lw", "GLS-LW")
               .replace("sandwich_eb", "Sand").replace("reg_diag_eb", "RegDiag") for m in methods]
    x = np.arange(len(methods))
    fig, axes = plt.subplots(1, 3, figsize=(16.5, 5.2))

    # Panel A: 6-dist RMSE & Metrical S2M median
    w = 0.36
    a_rmse = [summary["methods"][m]["track_a"]["overall"]["rmse_mm"] for m in methods]
    b_med = [summary["methods"][m]["track_b"]["metrical"]["median_mm"] for m in methods]
    axes[0].bar(x - w / 2, a_rmse, w, label="6-dist RMSE (mm)", color="#2b6cb0")
    axes[0].bar(x + w / 2, b_med, w, label="Metrical S2M Med (mm)", color="#dd6b20")
    axes[0].set_xticks(x); axes[0].set_xticklabels(labels, rotation=30, ha="right", fontsize=8)
    axes[0].set_ylabel("mm")
    axes[0].set_title(f"A. 3D Accuracy (ESRC: {summary['n_images']} imgs / {summary['n_subjects']} subj)")
    axes[0].legend(fontsize=8, loc="upper right"); axes[0].grid(axis="y", alpha=0.3)

    # Panel B: Bias^2 vs Within-subject Variance
    b2 = [summary["methods"][m]["track_a"]["bias_variance"]["mean_bias2_mm2"] for m in methods]
    wv = [summary["methods"][m]["track_a"]["bias_variance"]["mean_within_var_mm2"] for m in methods]
    axes[1].bar(x, b2, label="Cross-subj Bias^2", color="#c53030")
    axes[1].bar(x, wv, bottom=b2, label="Within-subj Var", color="#319795")
    axes[1].set_xticks(x); axes[1].set_xticklabels(labels, rotation=30, ha="right", fontsize=8)
    axes[1].set_ylabel("mm^2")
    axes[1].set_title("B. Bias-Variance Decomposition")
    axes[1].legend(fontsize=8, loc="upper right"); axes[1].grid(axis="y", alpha=0.3)

    # Panel C: Raw cov90, LOSO sym_norm cov90 & width (legend above plot — zero overlap)
    raw_c = [summary["methods"][m]["track_a"]["overall"]["raw_cov90"] for m in methods]
    loso_c = [summary["methods"][m]["conformal_gt"]["sym_norm"]["cov90"] for m in methods]
    loso_w = [summary["methods"][m]["conformal_gt"]["sym_norm"]["width90_mm"] for m in methods]
    axes[2].plot(x, raw_c, "o--", label="Raw cov90", color="#4a5568")
    axes[2].plot(x, loso_c, "s-", label="LOSO sym_norm cov90", color="#2f855a")
    axes[2].axhline(0.90, color="#c53030", ls=":", lw=1.2, label="Target 0.90")
    axes[2].set_ylim(0.0, 1.08); axes[2].set_ylabel("Coverage")
    axes[2].set_xticks(x); axes[2].set_xticklabels(labels, rotation=30, ha="right", fontsize=8)
    axes[2].set_title("C. Coverage & LOSO Width")
    ax2 = axes[2].twinx()
    ax2.bar(x, loso_w, alpha=0.18, width=0.48, color="#805ad5", label="LOSO width (mm)")
    ax2.set_ylabel("Width (mm)", color="#553c9a")
    ax2.set_ylim(0.0, max(loso_w + [1.0]) * 1.25)
    h1, l1 = axes[2].get_legend_handles_labels()
    h2, l2 = ax2.get_legend_handles_labels()
    axes[2].legend(h1 + h2, l1 + l2, fontsize=7.5, loc="upper center", bbox_to_anchor=(0.5, 1.22), ncol=2)
    axes[2].grid(axis="y", alpha=0.3)

    fig.tight_layout(rect=[0.0, 0.0, 1.0, 0.94])
    tmp = out_png.with_suffix(".tmp.png")
    fig.savefig(tmp, dpi=150)
    plt.close(fig)
    os.replace(tmp, out_png)


def print_summary_table(summary: dict) -> None:
    print(f"\n================ ESRC 3D Audit ({summary['n_images']} imgs / {summary['n_subjects']} subj) ================", flush=True)
    print(f"{'Method':24s} | {'Bias':>6s} | {'RMSE':>5s} | {'Raw90':>5s} | {'NLL':>6s} | {'symN':>5s} | "
          f"{'W_mm':>5s} | {'shfW':>5s} | {'S2M_m':>5s} | {'Sp_n':>5s} | {'Bias%':>5s}", flush=True)
    for m, d in summary["methods"].items():
        a = d["track_a"]["overall"]; bv = d["track_a"]["bias_variance"]
        sn = d["conformal_gt"]["sym_norm"]
        shf = d["conformal_gt"]["shift_sym_norm_loo"]["width90_mm"]
        bm = d["track_b"]["metrical"]["median_mm"]
        c = d["track_c"]
        print(f"{m:24s} | {a['signed_bias_mm']:+5.2f} | {a['rmse_mm']:5.2f} | {a['raw_cov90']:5.3f} | "
              f"{a['nll']:6.2f} | {sn['cov90']:5.3f} | {sn['width90_mm']:5.2f} | {shf:5.2f} | "
              f"{bm:5.2f} | {c['spearman_norm_med']:+5.2f} | {100 * bv['bias_share']:4.0f}%", flush=True)
    print("=====================================================================================================", flush=True)


# ----------------------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw-dir", default="/content/drive/MyDrive/gnm-uq/raw_esrc")
    ap.add_argument("--ckpt-dir", default="/content/drive/MyDrive/gnm-uq/checkpoints/esrc_3d_audit")
    ap.add_argument("--workdir", default="/content/work_esrc")
    ap.add_argument("--local-2d-dir", default="/content/esrc_2d_local")
    ap.add_argument("--model-dir", default="/content/models")
    ap.add_argument("--ffhq-eb-json", default="/content/drive/MyDrive/gnm-uq/checkpoints/vit_large_audit/ffhq_eb_stage.json")
    ap.add_argument("--now-ckpt-dir", default="/content/drive/MyDrive/gnm-uq/checkpoints/now_3d_audit")
    ap.add_argument("--now-cache-tar", default="/content/drive/MyDrive/gnm-uq/cache/now_val_352.tar")
    ap.add_argument("--accelerator", choices=["auto", "gpu", "cpu"], default="auto")
    ap.add_argument("--device", choices=["auto", "cuda", "cpu"], default="auto")
    ap.add_argument("--num-threads", type=int, default=None)
    ap.add_argument("--save-every", type=int, default=50)
    ap.add_argument("--batch-size", type=int, default=24)
    ap.add_argument("--n-eb", type=int, default=50)
    ap.add_argument("--include-lq", action="store_true")
    ap.add_argument("--max-subjects", type=int, default=None)
    ap.add_argument("--max-images", type=int, default=None)
    ap.add_argument("--stop-after", choices=["scans", "glr", "warm", "eb", "all"], default="all")
    ap.add_argument("--benchmark-t4", action="store_true")
    ap.add_argument("--allow-slow-cpu", action="store_true")
    args = ap.parse_args()

    if args.benchmark_t4:
        import subprocess
        print("=== T4 GPU BENCHMARK ===", flush=True)
        print(subprocess.getoutput("nvidia-smi --query-gpu=name,memory.used,memory.total,utilization.gpu --format=csv"), flush=True)
        cfg = t4_gpu.select_t4_blocked_linalg_config("auto", verbose=True)
        print(f"BENCH_RESULT={cfg}", flush=True)
        return

    raw_dir, ckpt_dir, workdir = Path(args.raw_dir), Path(args.ckpt_dir), Path(args.workdir)
    local_2d_dir, model_dir = Path(args.local_2d_dir), Path(args.model_dir)
    for p in (ckpt_dir, workdir, local_2d_dir, model_dir):
        p.mkdir(parents=True, exist_ok=True)

    # Stage 0: 133 exact FLAME<->raw Di3D cropped scans + 2D local staging
    scans_dict, all_subjects, all_stems, lm7_raw_dists = prepare_esrc_scans(raw_dir, ckpt_dir, model_dir)
    if args.stop_after == "scans":
        return
    local_zips = stage_local_2d_zips(raw_dir, local_2d_dir)
    manifest = build_esrc_2d_manifest(
        local_zips, all_subjects,
        include_lq=args.include_lq,
        max_subjects=args.max_subjects,
        max_images=args.max_images,
    )

    gnm_path = now_mod.download_file(now_mod.URLS["gnm_head"], model_dir / "gnm_head_v4.npz", "GNM Head v4")
    sp_path = now_mod.download_file(now_mod.URLS["sparse_68"], model_dir / "head_sparse_68.txt", "sparse_68")
    meta_path = now_mod.download_file(now_mod.URLS["glr_large_meta"], model_dir / "glr_large_metadata.json", "GLR vit_large metadata")
    model_path = now_mod.download_file(now_mod.URLS["glr_large_model"], model_dir / "glr_large.tflite", "GLR vit_large (1.59 GB)")
    yunet_path = now_mod.download_file(EXTRA_URLS["yunet"], model_dir / "face_detection_yunet_2023mar.onnx", "YuNet face detector")

    # Stage 1: YuNet + GLR vit_large 2-pass inference (closed cleanly before PyTorch CUDA!)
    glr = run_esrc_glr(
        local_zips, manifest, model_path, meta_path, yunet_path, ckpt_dir,
        accelerator=args.accelerator, num_threads=args.num_threads,
        save_every=args.save_every, allow_slow_cpu=args.allow_slow_cpu,
    )
    if args.stop_after == "glr":
        return

    t4_cfg = t4_gpu.select_t4_blocked_linalg_config(args.device, verbose=True)
    s2m_gpu_device = select_f32_gpu_device(args.device)
    if s2m_gpu_device is not None:
        now_mod.icp_align_and_s2m = t4_gpu.icp_align_and_s2m_fast_gpu
    linalg_label = f"T4-blocked-CUDA(nb={t4_cfg['nb']},cu={t4_cfg['use_cu_small']})" if t4_cfg is not None else "NumPy/CPU"
    print(f"[Compute] linalg_device={linalg_label} | "
          f"s2m_gpu_device={s2m_gpu_device if s2m_gpu_device is not None else 'CPU'}", flush=True)

    P = now_mod.load_problem_no_eye(gnm_path, sp_path, glr["landmark_indices"])
    n_imgs = len(manifest)
    subj_ids = glr["subject_ids"].astype(np.int32)
    subj_names = glr["subjects"]
    used_subjects = [str(s) for s in subj_names]
    regimes = glr["regimes"].astype(str)
    det_counts = dict(collections.Counter(str(x) for x in glr["det_source"]))

    # Pure 3D oracle fits on used subjects (133 in full run, cached)
    oracle_data = get_or_compute_esrc_oracle(P, scans_dict, used_subjects, ckpt_dir, reg_lam=25.0, n_outer=10)
    oracle_imgs = oracle_data["meas_oracle_reg25_mm"][subj_ids]
    gt_meas = np.stack([scans_dict[used_subjects[subj_ids[i]]]["meas_mm"] for i in range(n_imgs)], axis=0)

    # Stage 2A: Warm-start Bayes fits (incremental checkpointing every 200 imgs)
    warm_lins = run_esrc_warm_fits(P, glr, ckpt_dir, t4_cfg=t4_cfg,
                                   batch_size=max(args.batch_size, 32) if t4_cfg is not None else args.batch_size,
                                   save_every=200)
    hm_rmse_arr = np.asarray([x["hm_rmse"] for x in warm_lins], dtype=np.float64)
    yaw_arr = np.asarray([x["yaw_deg"] for x in warm_lins], dtype=np.float64)
    if args.stop_after == "warm":
        return

    # Stage 2B: FFHQ cross-domain EB + unlabeled in-domain multi-start ESRC EB
    ffhq_eb = None
    if args.ffhq_eb_json and Path(args.ffhq_eb_json).exists():
        cand = json.loads(Path(args.ffhq_eb_json).read_text(encoding="utf-8"))
        if {"eb_temp", "eb_reg_diag", "eb_global", "eb_reg"}.issubset(cand.keys()):
            ffhq_eb = cand
            print(f"[Stage 2] loaded FFHQ EB from {args.ffhq_eb_json}", flush=True)
    pick_eb = pick_stratified_eb_indices(regimes, args.n_eb)
    esrc_eb = run_esrc_eb_multistart(P, warm_lins, pick_eb, ckpt_dir / "esrc_in_domain_eb_stage.json", t4_cfg=t4_cfg)
    if args.stop_after == "eb":
        return

    primary_eb = ffhq_eb if ffhq_eb is not None else esrc_eb
    primary_src = "ffhq_transfer" if ffhq_eb is not None else "esrc_unlabeled"

    # Stage 3: 10 methods
    method_specs = [
        ("naive", dict(kind="diag_naive", n_gn=0)),
        ("gnm_style", dict(kind="diag_gnm", n_gn=3)),
        ("temp_ml", dict(kind="diag_scaled", s_reg=primary_eb["eb_temp"]["s_reg"], n_gn=3)),
        ("reg_diag_eb", dict(kind="diag_scaled", s_reg=primary_eb["eb_reg_diag"]["s_reg"], n_gn=3)),
        ("gls_eb_global", dict(kind="gls", par=primary_eb["eb_global"], n_gn=3)),
        ("gls_eb_reg", dict(kind="gls", par=primary_eb["eb_reg"], n_gn=3)),
        ("sandwich_eb", dict(kind="sandwich", par=primary_eb["eb_reg"], n_gn=0)),
        ("gls_eb_esrc_global", dict(kind="gls", par=esrc_eb["eb_global"], n_gn=3)),
        ("gls_eb_esrc_reg_ms", dict(kind="gls", par=esrc_eb["eb_reg"], n_gn=3)),
    ]

    summary = dict(
        gnm_commit=now_mod.GNM_COMMIT,
        glr_preset="vit_large",
        eb_source=primary_src,
        include_lq=bool(args.include_lq),
        n_images=n_imgs,
        n_subjects=len(used_subjects),
        n_landmarks=int(P["L"]),
        n_excluded_eye=int(P["n_excluded_eye"]),
        regime_counts=dict(collections.Counter(regimes.tolist())),
        det_source_counts=det_counts,
        lm7_to_raw_med_mm=float(np.median(lm7_raw_dists)),
        lm7_to_raw_p90_mm=float(np.quantile(lm7_raw_dists, 0.9)),
        lm7_to_raw_max_mm=float(np.max(lm7_raw_dists)),
        warm_hm_rmse_p50_px=float(np.median(hm_rmse_arr)),
        warm_hm_rmse_p90_px=float(np.quantile(hm_rmse_arr, 0.9)),
        warm_hm_rmse_max_px=float(np.max(hm_rmse_arr)),
        ffhq_eb=ffhq_eb,
        esrc_in_domain_eb=esrc_eb,
        gls_emp_lw_diag=None,
        bias_decomposition=None,
        cross_dataset_transfer=None,
        methods={},
    )

    method_data = {}
    naive_ev_path = ckpt_dir / "esrc_naive_hm_ev.npz"
    gls_ev_path = ckpt_dir / "esrc_gls_global_hm_ev.npz"

    def _eval_and_store(mname, al, meas_pred, meas_sd, sd_iso, sd_norm,
                        reuse_from: tuple[str, Path] | None = None,
                        save_ev_path: Path | None = None):
        eval_json = ckpt_dir / f"esrc_3d_eval_{mname}.json"
        method_data[mname] = dict(alpha_id=al, meas_pred_mm=meas_pred, meas_sd_mm=meas_sd)
        if eval_json.exists():
            summary["methods"][mname] = json.loads(eval_json.read_text(encoding="utf-8"))
            print(f"[cache eval] {mname}", flush=True)
            return

        track_a = now_mod.eval_track_a(meas_pred, meas_sd, gt_meas, subj_ids, regimes)
        conformal_gt = {
            v: fast_loso_conformal_variant(meas_pred, meas_sd, gt_meas, subj_ids, regimes, v)
            for v in CONFORMAL_VARIANTS
        }
        conformal_orc = {
            v: fast_loso_conformal_variant(meas_pred, meas_sd, oracle_imgs, subj_ids, regimes, v)
            for v in CONFORMAL_VARIANTS
        }
        yaw_filt_gt = compute_yaw_and_filtered_metrics(meas_pred, meas_sd, gt_meas, yaw_arr, hm_rmse_arr)
        yaw_filt_orc = compute_yaw_and_filtered_metrics(meas_pred, meas_sd, oracle_imgs, yaw_arr, hm_rmse_arr)

        reuse_geom = None
        if reuse_from is not None:
            ref_name, ref_ev_p = reuse_from
            ref_eval_j = ckpt_dir / f"esrc_3d_eval_{ref_name}.json"
            ref_npz = ckpt_dir / f"esrc_method_{ref_name}.npz"
            if ref_eval_j.exists() and ref_npz.exists() and ref_ev_p.exists():
                ref_al = np.load(ref_npz, allow_pickle=False)["alpha_id"]
                if np.allclose(al, ref_al, atol=1e-4):
                    ref_tb = json.loads(ref_eval_j.read_text(encoding="utf-8"))["track_b"]
                    ev_mat = np.load(ref_ev_p, allow_pickle=False)["ev_mat"]
                    reuse_geom = (ref_tb, ev_mat)
                    print(f"    [reuse geom] {mname} reusing {ref_name} Track B & hm_ev (<1s)", flush=True)

        track_b, track_c = now_mod.eval_3d_tracks_bc(
            P, al, sd_iso, sd_norm, scans_dict, subj_ids, subj_names, regimes,
            device=s2m_gpu_device, save_ev_path=save_ev_path, reuse_geom=reuse_geom,
        )
        m_res = dict(
            track_a=track_a, track_b=track_b, track_c=track_c,
            conformal_gt=conformal_gt, conformal_orc=conformal_orc,
            yaw_and_filtered_gt=yaw_filt_gt, yaw_and_filtered_orc=yaw_filt_orc,
        )
        now_mod.atomic_write_json(eval_json, m_res)
        summary["methods"][mname] = m_res
        a0 = track_a["overall"]
        print(f"  [Eval {mname:22s}] bias={a0['signed_bias_mm']:+.2f} RMSE={a0['rmse_mm']:.2f} "
              f"raw90={a0['raw_cov90']:.3f} symN={conformal_gt['sym_norm']['cov90']:.3f} "
              f"w={conformal_gt['sym_norm']['width90_mm']:.2f} "
              f"S2M_m={track_b['metrical']['median_mm']:.2f} Sp_n={track_c['spearman_norm_med']:+.3f}",
              flush=True)

    for mname, spec in method_specs:
        m_npz = ckpt_dir / f"esrc_method_{mname}.npz"
        if m_npz.exists():
            md = np.load(m_npz, allow_pickle=False)
            al = md["alpha_id"].astype(np.float64)
            mp = md["meas_pred_mm"].astype(np.float64)
            ms = md["meas_sd_mm"].astype(np.float64)
            si_arr, sn_arr = md["vtx_sd_iso_mm"], md["vtx_sd_norm_mm"]
            print(f"[cache fit] {mname}", flush=True)
        else:
            t0 = time.perf_counter()
            if t4_cfg is not None:
                al, Covs = t4_gpu.solve_batch_gpu_t4(
                    P, warm_lins, spec, batch_size=min(max(args.batch_size, 24), 24), cfg=t4_cfg,
                )
            else:
                al, Covs = now_mod.solve_batch_torch(
                    P, warm_lins, spec, batch_size=min(args.batch_size, 16), device=None,
                )
            v = P["mc"][None] + np.einsum("qdk,nk->nqd", P["mG"], al)
            mp = np.linalg.norm(v, axis=-1) * 1000.0
            u = v / np.linalg.norm(v, axis=-1, keepdims=True)
            g = np.einsum("nqd,qdk->nqk", u, P["mG"])
            ms = np.sqrt(np.maximum(np.einsum("nqk,nkl,nql->nq", g, Covs, g), 1e-12)) * 1000.0
            si_arr, sn_arr = now_mod.compute_hm_vertex_sds(P, al, Covs, device=s2m_gpu_device)
            now_mod.atomic_savez(
                m_npz, alpha_id=al.astype(np.float32),
                diag_cov_id=np.diagonal(Covs, axis1=-2, axis2=-1).astype(np.float32),
                meas_pred_mm=mp.astype(np.float32), meas_sd_mm=ms.astype(np.float32),
                vtx_sd_iso_mm=si_arr, vtx_sd_norm_mm=sn_arr,
            )
            del Covs
            gc.collect()
            print(f"[Stage 3 fit] {mname:22s} done in {time.perf_counter() - t0:.1f}s", flush=True)

        reuse = ("naive", naive_ev_path) if mname == "sandwich_eb" else None
        save_ev = naive_ev_path if mname == "naive" else (gls_ev_path if mname == "gls_eb_global" else None)
        _eval_and_store(mname, al, mp, ms, si_arr, sn_arr, reuse_from=reuse, save_ev_path=save_ev)

    # 10th method: empirical Ledoit-Wolf GLS-sandwich at gls_eb_global point estimate
    if len(pick_eb) >= 3:
        if t4_cfg is not None:
            lw_diag, al_lw, mp_lw, ms_lw, si_lw, sn_lw = t4_gpu.compute_gls_emp_lw_gpu_t4(
                P, warm_lins, primary_eb["eb_global"], pick_eb,
                method_data["gls_eb_global"]["alpha_id"], ckpt_dir,
                cfg=t4_cfg, s2m_device=s2m_gpu_device, batch_size=16,
            )
        else:
            lw_diag, al_lw, mp_lw, ms_lw, si_lw, sn_lw = compute_esrc_gls_emp_lw(
                P, warm_lins, primary_eb["eb_global"], pick_eb,
                method_data["gls_eb_global"]["alpha_id"], ckpt_dir, s2m_device=s2m_gpu_device,
            )
        summary["gls_emp_lw_diag"] = lw_diag
        _eval_and_store("gls_global_sand_emp_lw", al_lw, mp_lw, ms_lw, si_lw, sn_lw,
                        reuse_from=("gls_eb_global", gls_ev_path))
    else:
        print(f"[emp_lw] skipped (n_eb={len(pick_eb)} < 3)", flush=True)

    # Stage 4: 3-way bias decomposition & cross-dataset NoW <-> ESRC transfer
    bd_json = ckpt_dir / "esrc_bias_decomp.json"
    if bd_json.exists():
        summary["bias_decomposition"] = json.loads(bd_json.read_text(encoding="utf-8"))
        print("[cache] esrc_bias_decomp.json", flush=True)
    else:
        t0 = time.perf_counter()
        bd = run_3way_bias_decomp(P, scans_dict, used_subjects, subj_ids, gt_meas, oracle_data, method_data)
        now_mod.atomic_write_json(bd_json, bd)
        summary["bias_decomposition"] = bd
        print(f"[Stage 4] 3-way bias decomp done in {time.perf_counter() - t0:.1f}s "
              f"(max_id_err={bd['max_identity_err_mm']:.2e} mm)", flush=True)

    if args.now_ckpt_dir:
        nc_p = Path(args.now_ckpt_dir)
        nt_p = Path(args.now_cache_tar) if args.now_cache_tar else None
        summary["cross_dataset_transfer"] = evaluate_cross_dataset_transfers(
            nc_p, nt_p, method_data, subj_ids, gt_meas, oracle_imgs,
        )

    bad_vals = assert_all_finite_json(summary)
    if bad_vals:
        print(f"[WARN] Non-finite entries detected ({len(bad_vals)}): {bad_vals[:10]}", flush=True)
    else:
        print("[check] 0 non-finite entries in esrc_3d_audit_summary.json", flush=True)

    now_mod.atomic_write_json(ckpt_dir / "esrc_3d_audit_summary.json", summary)
    now_mod.atomic_write_json(workdir / "esrc_3d_audit_summary.json", summary)
    render_esrc_summary_plot(summary, ckpt_dir / "esrc_3d_audit_summary.png")
    print_summary_table(summary)
    print(f"wrote {ckpt_dir / 'esrc_3d_audit_summary.json'} and .png", flush=True)


if __name__ == "__main__":
    main()
