"""Self-contained GLR vit_large replication audit for Google Colab (GPU/CPU).

Replicates our local GLR edge_xxs study on the exact same cohorts:
  1. First 200 FFHQ portraits (gaunernst/ffhq-1024-wds, offsets 0..199, resized 512x512)
  2. 50 identities x 4 photos LFW cohort (marcelohaps/lfw, alphabetically evenly spaced)

Accelerations & resume features:
  - LiteRT CompiledModel GPU inference (enforce_f32=True) with 3-tier automatic fallback
  - 4-thread PIL image decode prefetch pipeline
  - Optional PyTorch CUDA float64 batched LM fitting, mini-chunked analytic-gradient EB,
    and block-separable GLS/Sandwich Gauss-Newton (exact NumPy/LAPACK fallback on CPU)
  - Incremental atomic checkpointing to --ckpt-dir (resume safely after Colab disconnects)

Outputs (in --ckpt-dir and --workdir):
  - ffhq_glr_vit_large.npz, lfw_glr_vit_large.npz
  - v3_ffhq_stage.json, ffhq_eb_stage.json, lfw_e2_stage.json
  - real_audit_vit_large.json (final summary; download back into gnm-uq/results/)

Usage in Colab:
  !pip install -q "ai-edge-litert>=2.5.0" numpy scipy pillow matplotlib
  !python -u colab_vit_large_audit.py \
      --workdir /content/work_vit_large \
      --ckpt-dir /content/drive/MyDrive/gnm-uq/checkpoints/vit_large_audit
"""
from __future__ import annotations

import argparse
import collections
from concurrent.futures import ThreadPoolExecutor, as_completed
import csv
import gc
import io
import json
import os
from pathlib import Path
import shutil
import subprocess
import threading
import time
import urllib.request

os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")

import numpy as np
from PIL import Image
from scipy import optimize, stats
from scipy.linalg import lapack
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
    "lfw_meta": "https://huggingface.co/datasets/marcelohaps/lfw/resolve/main/train/metadata.csv",
}
LFW_IMG_BASE = "https://huggingface.co/datasets/marcelohaps/lfw/resolve/main/train/"
FFHQ_DATASET = "gaunernst/ffhq-1024-wds"

PX_CX, PX_CY = 224.0, 224.0
Z90 = 1.6448536269514722
Z90_JOINT4 = float(stats.norm.ppf(1.0 - (1.0 - 0.90 ** 0.25) / 2.0))
REGION_NAMES = ("upper_lip", "lower_lip", "teeth", "tongue",
                "ears", "hockey_mask", "outer_skin")
OUTER_MEAS = {
    "outer_eye_dist": (36, 45),
    "nose_width": (31, 35),
    "mouth_width": (48, 54),
    "face_height": (27, 8),
}
ALL_MEAS_NAMES = list(OUTER_MEAS.keys()) + ["dental_arch_width"]
ID_SD, EX_SD, LOGF_MEAN = 1.0, 1.0, float(np.log(1300.0))

# Reference values recorded locally on GLR edge_xxs (200/200 FFHQ, commit 69a73d4).
EDGE_XXS_REF = {
    "v3_ffhq": {
        "bayes_full": {"rmse_px": 0.549, "sig50_px": 1.450, "ratio_vs_null": 0.152,
                       "rho": 0.331, "ell_cm": 0.672, "t_df": 5.93, "eyes_ratio": 1.204},
        "gnm_tempered_full": {"rmse_px": 0.688, "eyes_rmse_px": 1.843, "eyes_ratio": 8.077, "eyes_gt3s": 0.239},
        "bayes_ho50": {"rmse_px": 0.737, "sig50_px": 1.454, "ratio_vs_null": 0.218,
                       "p_0.25": 0.446, "p_0.75": 0.341, "rho": 0.479, "ell_cm": 0.842,
                       "t_df": 5.07, "id20_vs_null": 1.008},
        "bayes_ho_nose": {"rmse_px": 1.119, "sig50_px": 1.198, "ratio_vs_null": 0.718,
                          "p_0.25": 0.583, "p_0.75": 0.709, "p_2.5": 0.379,
                          "rho": 0.622, "ell_cm": 2.593, "id20_vs_null": 2.431},
    },
    "ffhq_eb": {
        "n_landmarks": 713,
        "eb_temp_tau_ml": 0.337,
        "eb_global": {"s": 0.957, "rho": 0.964, "ell_cm": 7.16},
        "eb_reg": {
            "rho": 0.976, "ell_cm": 6.34,
            "s_reg": [1.21, 1.89, 0.86, 0.75, 0.89, 1.36, 0.73],
        },
    },
    "lfw_e2": {
        "naive": {"hit90": 0.753, "jhit": 0.711, "rep_rmse_mm": 2.41, "icc_out": 0.454, "icc_ge_050": 2, "rho_pdi": 0.273},
        "gnm_style": {"hit90": 0.602, "jhit": 0.473, "rep_rmse_mm": 3.41, "icc_out": 0.321, "icc_ge_050": 0, "rho_pdi": 0.170},
        "gls_eb_global": {"hit90": 0.748, "jhit": 0.701, "rep_rmse_mm": 1.82, "icc_out": 0.412, "icc_ge_050": 6, "rho_pdi": 0.509},
        "gls_eb_reg": {"hit90": 0.728, "jhit": 0.639, "rep_rmse_mm": 1.93, "icc_out": 0.467, "icc_ge_050": 7, "rho_pdi": 0.478},
        "sandwich_eb": {"hit90": 0.848, "jhit": 0.830, "rms_z": 1.11, "rep_rmse_mm": 2.41},
    },
}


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


# ----------------------------------------------------------------------------- downloads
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
        req = urllib.request.Request(url, headers={"User-Agent": "gnm-uq-colab/0.3"})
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


def fetch_ffhq_200(out_dir: Path, count: int = 200, size: int = 512) -> list[dict]:
    man_path = out_dir / "manifest.json"
    if man_path.exists():
        items = json.loads(man_path.read_text())["items"]
        if len(items) == count and all((out_dir / it["file"]).exists() for it in items):
            print(f"[cache] FFHQ {count} images", flush=True)
            return items
    out_dir.mkdir(parents=True, exist_ok=True)
    rows = []
    for off in range(0, count, 100):
        url = (
            f"https://datasets-server.huggingface.co/rows?"
            f"dataset={FFHQ_DATASET}&config=default&split=train&offset={off}&length={min(100, count - off)}"
        )
        req = urllib.request.Request(url, headers={"User-Agent": "gnm-uq-colab/0.2"})
        with urllib.request.urlopen(req, timeout=60) as r:
            rows.extend(json.loads(r.read().decode())["rows"])

    def dl(item):
        row_idx = item["row_idx"]
        key = item["row"]["__key__"]
        dest = out_dir / f"{key}.jpg"
        if not dest.exists():
            req = urllib.request.Request(item["row"]["webp"]["src"], headers={"User-Agent": "gnm-uq-colab/0.2"})
            with urllib.request.urlopen(req, timeout=30) as r:
                raw = r.read()
            im = Image.open(io.BytesIO(raw)).convert("RGB")
            if im.width > size or im.height > size:
                im = im.resize((size, size), Image.Resampling.LANCZOS)
            im.save(dest, quality=92)
        return {"row_idx": row_idx, "key": key, "file": dest.name}

    items = []
    with ThreadPoolExecutor(max_workers=12) as ex:
        for f in as_completed([ex.submit(dl, r) for r in rows]):
            try:
                items.append(f.result())
            except Exception as e:
                print(f"WARN FFHQ: {e}", flush=True)
    items.sort(key=lambda x: x["row_idx"])
    atomic_write_json(man_path, {"dataset": FFHQ_DATASET, "size": size, "items": items})
    print(f"fetched {len(items)}/{count} FFHQ images", flush=True)
    return items


def fetch_lfw_cohort(out_dir: Path, n_identities: int = 50, per_identity: int = 4) -> list[dict]:
    man_path = out_dir / "manifest.json"
    if man_path.exists():
        items = json.loads(man_path.read_text())["items"]
        if len(items) == n_identities * per_identity and all((out_dir / it["local_name"]).exists() for it in items):
            print(f"[cache] LFW {len(items)} images", flush=True)
            return items
    out_dir.mkdir(parents=True, exist_ok=True)
    req = urllib.request.Request(URLS["lfw_meta"], headers={"User-Agent": "gnm-uq-colab/0.2"})
    with urllib.request.urlopen(req, timeout=60) as r:
        text = r.read().decode("utf-8")
    by_person = collections.defaultdict(list)
    for row in csv.DictReader(io.StringIO(text)):
        by_person[row["identity"]].append(row["file_name"])
    eligible = sorted([p for p, fs in by_person.items() if len(fs) >= per_identity])
    step = max(1, len(eligible) // n_identities)
    picked = eligible[::step][:n_identities]
    todo = []
    for pid, person in enumerate(picked):
        for k, fn in enumerate(sorted(by_person[person])[:per_identity]):
            todo.append(dict(person_id=pid, identity=person, photo_idx=k,
                             file_name=fn, local_name=f"{pid:03d}_{k}_{Path(fn).name}"))

    def dl(it):
        dest = out_dir / it["local_name"]
        if not dest.exists():
            req = urllib.request.Request(LFW_IMG_BASE + it["file_name"], headers={"User-Agent": "gnm-uq-colab/0.2"})
            with urllib.request.urlopen(req, timeout=30) as r:
                raw = r.read()
            Image.open(io.BytesIO(raw)).convert("RGB").save(dest, quality=92)
        return it

    saved = []
    with ThreadPoolExecutor(max_workers=12) as ex:
        for f in as_completed([ex.submit(dl, it) for it in todo]):
            try:
                saved.append(f.result())
            except Exception as e:
                print(f"WARN LFW: {e}", flush=True)
    saved.sort(key=lambda x: (x["person_id"], x["photo_idx"]))
    atomic_write_json(man_path, {"n_identities": len(picked), "per_identity": per_identity, "items": saved})
    print(f"fetched {len(saved)}/{len(todo)} LFW images across {len(picked)} identities", flush=True)
    return saved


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
        self._sig = None
        self._in_name = None
        self._in_buf = None
        self._out_bufs = None
        self._out_layouts = None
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
                # Warmup & shape-based output verification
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
                # Warmup & finite sanity check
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

        # Last-resort fallback: Interpreter (CPU)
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
        # Warmup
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
        sig = np.sqrt(np.maximum(vr, 0.0))
        return xy, sig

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


def run_glr_batch(runner_factory, img_dir: Path, items: list[dict],
                  file_key: str, ckpt_path: Path, save_every: int = 50,
                  meta_path: Path | None = None) -> dict:
    """2-pass GLR inference with 4-thread decode prefetch and incremental atomic checkpointing."""
    ckpt_path = Path(ckpt_path)
    n = len(items)
    if ckpt_path.exists():
        cached = dict(np.load(ckpt_path, allow_pickle=False))
        if cached["coords_roi"].shape[0] == n:
            if "done_mask" not in cached or bool(cached["done_mask"].all()):
                print(f"[cache] {ckpt_path.name} ({n}/{n} complete)", flush=True)
                return cached
            coords_roi = cached["coords_roi"].copy()
            sigmas_roi = cached["sigmas_roi"].copy()
            done_mask = cached["done_mask"].astype(bool).copy()
            lm_idx = cached["landmark_indices"]
            print(f"[resume] {ckpt_path.name}: {int(done_mask.sum())}/{n} done", flush=True)
        else:
            print(f"[warn] {ckpt_path.name} size mismatch ({cached['coords_roi'].shape[0]} != {n}); restarting", flush=True)
            coords_roi = sigmas_roi = done_mask = lm_idx = None
    else:
        coords_roi = sigmas_roi = done_mask = lm_idx = None

    runner = runner_factory()
    if lm_idx is None:
        lm_idx = runner.landmark_indices
        coords_roi = np.zeros((n, len(lm_idx), 2), dtype=np.float32)
        sigmas_roi = np.zeros((n, len(lm_idx)), dtype=np.float32)
        done_mask = np.zeros(n, dtype=bool)

    person_ids = np.array([int(it["person_id"]) for it in items], dtype=np.int32) if "person_id" in items[0] else None

    def _save():
        payload = dict(coords_roi=coords_roi, sigmas_roi=sigmas_roi,
                       landmark_indices=lm_idx, done_mask=done_mask)
        if person_ids is not None:
            payload["person_ids"] = person_ids
        atomic_savez(ckpt_path, **payload)

    def _load_rgb(idx):
        return idx, np.asarray(Image.open(img_dir / items[idx][file_key]).convert("RGB"), dtype=np.uint8)

    todo = np.where(~done_mask)[0].tolist()
    t0 = time.perf_counter()
    newly_done = 0
    chunk_sz = 16
    with ThreadPoolExecutor(max_workers=4) as ex:
        for start in range(0, len(todo), chunk_sz):
            batch_ids = todo[start:start + chunk_sz]
            loaded = dict(ex.map(_load_rgb, batch_ids))
            for i in batch_ids:
                img = loaded[i]
                H, W = img.shape[:2]
                roi1, (sx1, sy1, sc1) = crop_square_roi(img, (0, 0, W, H), runner.roi_size, expansion=0.0)
                xy1, sig1 = runner.infer(roi1)
                xy1_img = xy1 / sc1 + np.array([sx1, sy1], dtype=np.float32)
                ok = np.all(np.isfinite(xy1_img), axis=-1)
                if ok.sum() >= 10:
                    pts = xy1_img[ok]
                    box = (float(pts[:, 0].min()), float(pts[:, 1].min()),
                           float(pts[:, 0].max()), float(pts[:, 1].max()))
                    roi2, _ = crop_square_roi(img, box, runner.roi_size, expansion=runner.exp_factor)
                    coords_roi[i], sigmas_roi[i] = runner.infer(roi2)
                else:
                    coords_roi[i], sigmas_roi[i] = xy1, sig1
                done_mask[i] = True
                newly_done += 1
                if newly_done % 10 == 0 or start + batch_ids.index(i) + 1 == len(todo):
                    el = time.perf_counter() - t0
                    ms_img = el / newly_done * 1e3
                    rem = len(todo) - newly_done
                    eta_m = (rem * ms_img / 1e3) / 60.0
                    print(f"  GLR {ckpt_path.stem}: {int(done_mask.sum())}/{n} "
                          f"({el:.1f}s, {ms_img:.1f} ms/img, ETA {eta_m:.1f} min, {runner.backend_label})", flush=True)
                if newly_done % save_every == 0:
                    _save()
    _save()
    payload = dict(coords_roi=coords_roi, sigmas_roi=sigmas_roi,
                   landmark_indices=lm_idx, done_mask=done_mask)
    if person_ids is not None:
        payload["person_ids"] = person_ids
    return payload


# ----------------------------------------------------------------------------- GNM model & vectorized NumPy fitting
def load_problem(gnm_path: Path, sp_path: Path, lm_idx: np.ndarray) -> dict:
    d = np.load(gnm_path)
    sp = np.loadtxt(sp_path)
    T_all = d["template_vertex_positions"].astype(np.float64)
    B_id_all = d["vertex_identity_basis"].astype(np.float64)
    B_ex_all = d["expression_basis"].astype(np.float64)
    names = [str(n) for n in d["vertex_group_names"]]
    G_all = d["vertex_groups"]

    T = T_all[lm_idx]
    B_id, B_ex = B_id_all[:, lm_idx, :], B_ex_all[:, lm_idx, :]
    B_full = np.concatenate([B_id, B_ex], axis=0)
    G_lm = G_all[:, lm_idx]

    rids = [i for i, n in enumerate(names) if n.endswith("_region")]
    memb = G_lm[rids]
    region_of = np.where(memb.max(0) > 0.5, memb.argmax(0), -1)
    gmasks = {n: G_lm[names.index(n)] > 0.5
              for n in ("skin", "hockey_mask", "upper_lip", "lower_lip",
                        "eyes", "teeth", "tongue", "ears", "nose_region")}

    sw = d["skinning_weights"][:, lm_idx]  # (4, L): [neck, head, left_eye, right_eye]
    active_mask = sw[2:, :].max(axis=0) <= 0.01  # 713 non-eyeball landmarks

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

    mc, mG = [], []
    for a_i, b_i in OUTER_MEAS.values():
        ca, ga = sparse_lin(a_i)
        cb, gb = sparse_lin(b_i)
        mc.append(ca - cb)
        mG.append(ga - gb)
    ut = np.where(G_lm[names.index("upper_teeth_and_gums")] > 0.5)[0]
    ul_v, ur_v = lm_idx[ut[np.argmin(T[ut, 0])]], lm_idx[ut[np.argmax(T[ut, 0])]]
    mc.append(T_all[ul_v] - T_all[ur_v])
    mG.append(B_id_all[:, ul_v].T - B_id_all[:, ur_v].T)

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

    # Contiguous (L, K) views replace slow einsum in fwd_and_jac
    B_x = np.ascontiguousarray(B_full[:, :, 0].T)
    B_y = np.ascontiguousarray(B_full[:, :, 1].T)
    B_z = np.ascontiguousarray(B_full[:, :, 2].T)

    return dict(
        T=T, Tc=T - T.mean(0), B_id=B_id, B_full=B_full,
        B_flat=np.ascontiguousarray(B_full.reshape(K, -1).T),
        B_x=B_x, B_y=B_y, B_z=B_z,
        K_id=K_id, K_ex=K_ex, K=K, L=len(lm_idx),
        region_of=region_of, reg_of7=reg_of7, active_mask=active_mask,
        n_excluded_eye=int((~active_mask).sum()), gmasks=gmasks,
        Dist=np.linalg.norm(T[:, None] - T[None], axis=-1),
        mc=np.array(mc), mG=np.array(mG),
        prior_map=prior_map, prior_ml=prior_ml, inv_prior_ml=1.0 / prior_ml,
    )


def load_problem_no_eye(gnm_path: Path, sp_path: Path, lm_full: np.ndarray) -> dict:
    d = np.load(gnm_path)
    sw = d["skinning_weights"][:, lm_full]
    act = sw[2:, :].max(axis=0) <= 0.01
    lm = lm_full[act]
    P = load_problem(gnm_path, sp_path, lm)
    P["active_mask"] = act
    P["n_excluded_eye"] = int((~act).sum())
    return P


def compute_lm_weights(y: np.ndarray, sig: np.ndarray, mode: str,
                       obs_mask: np.ndarray | None = None) -> tuple[np.ndarray, np.ndarray]:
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
    invz = 1.0 / z
    invz2 = invz * invz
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
    for yaw in (-45, 0, 45) for pitch in (-25, 0, 25) for roll in (-25, 0, 25)
], axis=0)


def multi_start_rigid(Tc, y, w_lm, hm, f=1300.0):
    keep = hm & (w_lm > 0)
    if keep.sum() < 6:
        keep = w_lm > 0
    wk = w_lm[keep]
    wk = wk / max(float(wk.sum()), 1e-12)
    mu_y = (wk[:, None] * y[keep]).sum(0)
    sy = max(float(np.sqrt((wk * ((y[keep] - mu_y) ** 2).sum(1)).sum())), 1.0)
    X0_all = np.einsum("gij,lj->gli", _EULER_GRID, Tc[keep])  # (27, Lk, 3)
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
            J[0::2, 0] = du_dz * XR[:, 1]
            J[1::2, 0] = -dv_dy * XR[:, 2] + dv_dz * XR[:, 1]
            J[0::2, 1] = du_dx * XR[:, 2] - du_dz * XR[:, 0]
            J[1::2, 1] = -dv_dz * XR[:, 0]
            J[0::2, 2] = -du_dx * XR[:, 1]
            J[1::2, 2] = dv_dy * XR[:, 0]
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


def fit_image(P, y, sig, *, mode="bayes", obs_mask=None, f_init=1300.0, n_iters=25):
    w_lm, sig_safe = compute_lm_weights(y, sig, mode, obs_mask)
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
                damp = max(damp * 0.3, 1e-6)
                ok = True
                break
            damp *= 5.0
        if not ok or np.linalg.norm(step) < 1e-3 or rel < 1e-5:
            break
    pred, J = fwd_and_jac(P, R, t, lf, c)
    resid = y - pred
    Jw = J * w_vec[:, None]
    H_inv = np.linalg.inv(J.T @ Jw + np.diag(prior))
    dth = np.concatenate([np.zeros(6), [lf - lf0], c])
    return dict(R=R, t=t, lf=lf, c=c, pred=pred, resid=resid, z=resid / sig_safe[:, None],
                sig=sig_safe, y=y, J=J, w_vec=w_vec, H_inv=H_inv,
                r_lin=resid.reshape(-1) + J @ dth,
                APAt=(J * P["inv_prior_ml"][None, :]) @ J.T,
                hm_rmse=float(np.sqrt(np.mean(resid[P["gmasks"]["hockey_mask"]] ** 2))))


# ----------------------------------------------------------------------------- PyTorch CUDA float64 accelerators
def _stage_problem_torch(P: dict, device) -> dict:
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
    """Batched Rodrigues formula (B, 3) -> (B, 3, 3) in float64."""
    B = v.shape[0]
    theta2 = (v * v).sum(dim=-1, keepdim=True)  # (B, 1)
    theta = torch.sqrt(torch.clamp(theta2, min=1e-24))
    small = theta2 < 1e-12
    A = torch.where(small, 1.0 - theta2 / 6.0, torch.sin(theta) / theta).unsqueeze(-1)
    Bm = torch.where(small, 0.5 - theta2 / 24.0, (1.0 - torch.cos(theta)) / torch.clamp(theta2, min=1e-24)).unsqueeze(-1)
    zero = torch.zeros(B, dtype=v.dtype, device=v.device)
    vx, vy, vz = v[:, 0], v[:, 1], v[:, 2]
    K = torch.stack([
        torch.stack([zero, -vz, vy], dim=-1),
        torch.stack([vz, zero, -vx], dim=-1),
        torch.stack([-vy, vx, zero], dim=-1),
    ], dim=-2)
    eye = torch.eye(3, dtype=v.dtype, device=v.device).unsqueeze(0).expand(B, 3, 3)
    return eye + A * K + Bm * torch.bmm(K, K)


def _project_batch_torch(X, R, t, f):
    Xc = torch.bmm(X, R.transpose(1, 2)) + t.unsqueeze(1)
    z = torch.clamp(Xc[:, :, 2], min=0.05)
    invz = 1.0 / z
    fi = f.unsqueeze(1) * invz
    pred = torch.stack([fi * Xc[:, :, 0] + PX_CX, fi * Xc[:, :, 1] + PX_CY], dim=-1)
    return pred, Xc, z, invz, fi


def _fwd_and_jac_batch_torch(Pt, R, t, lf, c):
    B, L, K = R.shape[0], Pt["L"], Pt["K"]
    f = torch.exp(lf)
    X = Pt["Tc"].unsqueeze(0) + torch.matmul(c, Pt["B_flat"].T).view(B, L, 3)
    XR = torch.bmm(X, R.transpose(1, 2))
    Xc = XR + t.unsqueeze(1)
    z = torch.clamp(Xc[:, :, 2], min=0.05)
    invz = 1.0 / z
    invz2 = invz * invz
    fi = f.unsqueeze(1) * invz
    fi2 = f.unsqueeze(1) * invz2
    pred = torch.stack([fi * Xc[:, :, 0] + PX_CX, fi * Xc[:, :, 1] + PX_CY], dim=-1)
    du_dx, du_dz = fi, -fi2 * Xc[:, :, 0]
    dv_dy, dv_dz = fi, -fi2 * Xc[:, :, 1]
    J = torch.zeros((B, 2 * L, 7 + K), dtype=R.dtype, device=R.device)
    J[:, 0::2, 0] = du_dz * XR[:, :, 1]
    J[:, 1::2, 0] = -dv_dy * XR[:, :, 2] + dv_dz * XR[:, :, 1]
    J[:, 0::2, 1] = du_dx * XR[:, :, 2] - du_dz * XR[:, :, 0]
    J[:, 1::2, 1] = -dv_dz * XR[:, :, 0]
    J[:, 0::2, 2] = -du_dx * XR[:, :, 1]
    J[:, 1::2, 2] = dv_dy * XR[:, :, 0]
    J[:, 0::2, 3] = du_dx; J[:, 0::2, 5] = du_dz
    J[:, 1::2, 4] = dv_dy; J[:, 1::2, 5] = dv_dz
    J[:, 0::2, 6] = fi * Xc[:, :, 0]
    J[:, 1::2, 6] = fi * Xc[:, :, 1]
    pu0 = du_dx * R[:, 0:1, 0] + du_dz * R[:, 2:3, 0]
    pu1 = du_dx * R[:, 0:1, 1] + du_dz * R[:, 2:3, 1]
    pu2 = du_dx * R[:, 0:1, 2] + du_dz * R[:, 2:3, 2]
    pv0 = dv_dy * R[:, 1:2, 0] + dv_dz * R[:, 2:3, 0]
    pv1 = dv_dy * R[:, 1:2, 1] + dv_dz * R[:, 2:3, 1]
    pv2 = dv_dy * R[:, 1:2, 2] + dv_dz * R[:, 2:3, 2]
    J[:, 0::2, 7:] = (pu0.unsqueeze(-1) * Pt["B_x"].unsqueeze(0)
                      + pu1.unsqueeze(-1) * Pt["B_y"].unsqueeze(0)
                      + pu2.unsqueeze(-1) * Pt["B_z"].unsqueeze(0))
    J[:, 1::2, 7:] = (pv0.unsqueeze(-1) * Pt["B_x"].unsqueeze(0)
                      + pv1.unsqueeze(-1) * Pt["B_y"].unsqueeze(0)
                      + pv2.unsqueeze(-1) * Pt["B_z"].unsqueeze(0))
    return pred, J


def fit_batch_torch(P, coords, sigs, *, mode="bayes", obs_mask=None,
                    f_init=1300.0, n_iters=25, batch_size=24, device=None,
                    return_lin_mats=False, return_h_inv=False) -> list[dict]:
    """Batched Marquardt LM fitter in float64 on PyTorch CUDA (or CPU fallback)."""
    n, L = coords.shape[0], P["L"]
    if device is None:
        t0 = time.perf_counter()
        out_cpu = []
        for i in range(n):
            out_cpu.append(fit_image(P, coords[i].astype(np.float64), sigs[i].astype(np.float64),
                                     mode=mode, obs_mask=obs_mask, f_init=f_init, n_iters=n_iters))
            if n >= 50 and ((i + 1) % 50 == 0 or i + 1 == n):
                print(f"  [fit CPU] {i + 1}/{n} ({time.perf_counter() - t0:.1f}s)", flush=True)
        return out_cpu

    Pt = _stage_problem_torch(P, device)
    hm = P["gmasks"]["hockey_mask"]
    lf0 = float(np.log(f_init))
    lf_min, lf_max = float(np.log(250.0)), float(np.log(3500.0))
    prior = Pt["prior_map"]
    diag_prior = torch.diag(prior).unsqueeze(0)
    results = []

    for s in range(0, n, batch_size):
        e = min(s + batch_size, n)
        B = e - s
        y_np = coords[s:e].astype(np.float64)
        sig_np = sigs[s:e].astype(np.float64)
        R0_l, t0_l, w_lm_l, sig_s_l = [], [], [], []
        for k in range(B):
            w_lm, sig_s = compute_lm_weights(y_np[k], sig_np[k], mode, obs_mask)
            R0, t0 = multi_start_rigid(P["Tc"], y_np[k], w_lm, hm, f=f_init)
            R0_l.append(R0); t0_l.append(t0); w_lm_l.append(w_lm); sig_s_l.append(sig_s)

        y_t = torch.as_tensor(y_np, dtype=torch.float64, device=device)
        yv = y_t.reshape(B, 2 * L)
        sig_t = torch.as_tensor(np.stack(sig_s_l), dtype=torch.float64, device=device)
        w_lm_t = torch.as_tensor(np.stack(w_lm_l), dtype=torch.float64, device=device)
        w_vec = w_lm_t.repeat_interleave(2, dim=1)  # (B, 2L)
        R = torch.as_tensor(np.stack(R0_l), dtype=torch.float64, device=device)
        t = torch.as_tensor(np.stack(t0_l), dtype=torch.float64, device=device)
        lf = torch.full((B,), lf0, dtype=torch.float64, device=device)
        c = torch.zeros((B, P["K"]), dtype=torch.float64, device=device)
        damp = torch.full((B,), 1e-2, dtype=torch.float64, device=device)
        active = torch.ones(B, dtype=torch.bool, device=device)
        d_idx = torch.arange(7 + P["K"], device=device)

        for _ in range(n_iters):
            if not active.any():
                break
            act_i = torch.where(active)[0]
            Ba = int(act_i.numel())
            pred, J = _fwd_and_jac_batch_torch(Pt, R[act_i], t[act_i], lf[act_i], c[act_i])
            r = yv[act_i] - pred.reshape(Ba, 2 * L)
            wa = w_vec[act_i]
            Jw = J * wa.unsqueeze(-1)
            H = torch.bmm(J.transpose(1, 2), Jw) + diag_prior
            dH = torch.clamp(torch.diagonal(H, dim1=-2, dim2=-1), min=1e-6)
            dlf = lf[act_i] - lf0
            gp = torch.cat([
                torch.zeros((Ba, 6), dtype=torch.float64, device=device),
                dlf.unsqueeze(-1),
                c[act_i],
            ], dim=-1) * prior.unsqueeze(0)
            rhs = torch.bmm(Jw.transpose(1, 2), r.unsqueeze(-1)).squeeze(-1) - gp
            cur = 0.5 * ((wa * r * r).sum(dim=-1) + prior[6] * dlf * dlf
                         + (prior[7:].unsqueeze(0) * c[act_i] * c[act_i]).sum(dim=-1))

            accepted = torch.zeros(Ba, dtype=torch.bool, device=device)
            rel_arr = torch.zeros(Ba, dtype=torch.float64, device=device)
            snorm = torch.zeros(Ba, dtype=torch.float64, device=device)
            da = damp[act_i]

            for _ in range(10):
                pend = torch.where(~accepted)[0]
                if pend.numel() == 0:
                    break
                Hp = H[pend].clone()
                Hp[:, d_idx, d_idx] += da[pend].unsqueeze(-1) * dH[pend]
                step, info = torch.linalg.solve_ex(Hp, rhs[pend].unsqueeze(-1))
                step = step.squeeze(-1)
                good_s = (info == 0) & torch.isfinite(step).all(dim=-1)
                # Guard singular solves
                step_safe = torch.where(good_s.unsqueeze(-1), step, torch.zeros_like(step))
                gi = act_i[pend]
                Rn = torch.bmm(_rotvec_to_mat_torch(step_safe[:, :3]), R[gi])
                tn = t[gi] + step_safe[:, 3:6]
                lfn = torch.clamp(lf[gi] + step_safe[:, 6], lf_min, lf_max)
                cn = c[gi] + step_safe[:, 7:]
                Xn = Pt["Tc"].unsqueeze(0) + torch.matmul(cn, Pt["B_flat"].T).view(len(pend), L, 3)
                pn, Xcn, _, _, _ = _project_batch_torch(Xn, Rn, tn, torch.exp(lfn))
                rn = yv[gi] - pn.reshape(len(pend), 2 * L)
                dlfn = lfn - lf0
                val = 0.5 * ((wa[pend] * rn * rn).sum(dim=-1) + prior[6] * dlfn * dlfn
                             + (prior[7:].unsqueeze(0) * cn * cn).sum(dim=-1))
                ok = good_s & (Xcn[:, :, 2].min(dim=1).values >= 0.05) & (val <= cur[pend])
                if ok.any():
                    ok_loc = torch.where(ok)[0]
                    ok_p = pend[ok_loc]
                    ok_g = act_i[ok_p]
                    R[ok_g] = Rn[ok_loc]
                    t[ok_g] = tn[ok_loc]
                    lf[ok_g] = lfn[ok_loc]
                    c[ok_g] = cn[ok_loc]
                    rel_arr[ok_p] = (cur[ok_p] - val[ok_loc]) / torch.clamp(cur[ok_p], min=1.0)
                    snorm[ok_p] = torch.linalg.norm(step_safe[ok_loc], dim=-1)
                    da[ok_p] = torch.clamp(da[ok_p] * 0.3, min=1e-6)
                    accepted[ok_p] = True
                if (~ok).any():
                    bad_p = pend[torch.where(~ok)[0]]
                    da[bad_p] = da[bad_p] * 5.0

            damp[act_i] = da
            still = accepted & (snorm >= 1e-3) & (rel_arr >= 1e-5)
            active[act_i] = still

        # Final forward pass & linearizations
        pred, J = _fwd_and_jac_batch_torch(Pt, R, t, lf, c)
        resid = y_t - pred
        z_t = resid / sig_t.unsqueeze(-1)
        pred_np = pred.cpu().numpy()
        resid_np = resid.cpu().numpy()
        z_np = z_t.cpu().numpy()
        R_np, t_np, lf_np, c_np = R.cpu().numpy(), t.cpu().numpy(), lf.cpu().numpy(), c.cpu().numpy()
        w_np = w_vec.cpu().numpy()
        r_lin_np = H_inv_np = APAt_np = J_np = None
        if return_lin_mats:
            dth = torch.cat([
                torch.zeros((B, 6), dtype=torch.float64, device=device),
                (lf - lf0).unsqueeze(-1),
                c,
            ], dim=-1)
            r_lin_np = (resid.reshape(B, 2 * L) + torch.bmm(J, dth.unsqueeze(-1)).squeeze(-1)).cpu().numpy()
            APAt_np = torch.bmm(J * Pt["inv_prior_ml"].view(1, 1, -1), J.transpose(1, 2)).cpu().numpy()
        if return_h_inv:
            Jw = J * w_vec.unsqueeze(-1)
            H_inv_np = torch.linalg.inv(torch.bmm(J.transpose(1, 2), Jw) + diag_prior).cpu().numpy()
            J_np = J.cpu().numpy()

        for k in range(B):
            item = dict(
                R=R_np[k], t=t_np[k], lf=float(lf_np[k]), c=c_np[k],
                pred=pred_np[k], resid=resid_np[k], z=z_np[k],
                sig=sig_s_l[k], y=y_np[k], w_vec=w_np[k],
                hm_rmse=float(np.sqrt(np.mean(resid_np[k, hm] ** 2))),
            )
            if return_lin_mats:
                item["r_lin"] = r_lin_np[k]
                item["APAt"] = APAt_np[k]
            if return_h_inv:
                item["H_inv"] = H_inv_np[k]
                item["J"] = J_np[k]
            results.append(item)

        if device.type == "cuda":
            del pred, J, y_t, yv, sig_t, w_lm_t, w_vec
            torch.cuda.empty_cache()

    return results


def se_kernel(D, ell):
    return np.exp(-0.5 * (D / ell) ** 2)


def binned_corr(cxy, Dist, pair_mask, bins):
    triu = np.triu(np.ones_like(pair_mask, dtype=bool), k=1) & pair_mask
    d, c = Dist[triu], cxy[triu]
    ok = np.isfinite(c)
    d, c = d[ok], c[ok]
    means, counts = [], []
    for a, b in zip(bins[:-1], bins[1:]):
        m = (d >= a) & (d < b)
        counts.append(int(m.sum()))
        means.append(float(c[m].mean()) if m.sum() else float("nan"))
    return means, counts


def fit_se_curve(centers_cm, vals, counts):
    d = np.array(centers_cm) / 100.0
    y = np.array(vals, dtype=float)
    w = np.sqrt(np.array(counts, dtype=float))
    ok = np.isfinite(y) & (d <= 0.06)
    d, y, w = d[ok], y[ok], w[ok]
    r = optimize.minimize(
        lambda th: float(np.sum(w * (y - (1 / (1 + np.exp(-th[0]))) * np.exp(-0.5 * (d / np.exp(th[1])) ** 2)) ** 2)),
        [0.5, np.log(0.015)], method="Nelder-Mead",
    )
    return dict(rho=float(1 / (1 + np.exp(-r.x[0]))), ell_cm=float(np.exp(r.x[1]) * 100.0))


def run_v3_exp(P, glr, tag, mode, obs_mask, eval_mask, rng, device=None, batch_size=24):
    n, L = glr["coords_roi"].shape[0], P["L"]
    hm = P["gmasks"]["hockey_mask"]
    obs_hm = hm if obs_mask is None else (hm & obs_mask)
    Z_r, Z_n = np.zeros((n, L, 2)), np.zeros((n, L, 2))
    R_r, SIG = np.zeros((n, L, 2)), np.zeros((n, L))
    rmses_obs = []
    t0 = time.perf_counter()
    fits = fit_batch_torch(
        P, glr["coords_roi"], glr["sigmas_roi"], mode=mode, obs_mask=obs_mask,
        batch_size=batch_size, device=device, return_lin_mats=False, return_h_inv=True,
    )
    for i, fit in enumerate(fits):
        Z_r[i], R_r[i], SIG[i] = fit["z"], fit["resid"], fit["sig"]
        rmses_obs.append(float(np.sqrt(np.mean(fit["resid"][obs_hm] ** 2))))
        e_vec = (fit["sig"][:, None] * rng.standard_normal((L, 2))).reshape(-1)
        dh = fit["H_inv"] @ (fit["J"].T @ (fit["w_vec"] * e_vec))
        Z_n[i] = (e_vec - fit["J"] @ dh).reshape(L, 2) / fit["sig"][:, None]
    dt = time.perf_counter() - t0
    rmses_arr = np.array(rmses_obs)
    keep = rmses_arr < 2.0
    nk = int(keep.sum())
    bins = np.array([0.0, 0.005, 0.01, 0.015, 0.02, 0.03, 0.04, 0.06, 0.08, 0.12])
    centers_cm = [round(0.5 * (a + b) * 100, 2) for a, b in zip(bins[:-1], bins[1:])]
    pair = np.outer(eval_mask, eval_mask)
    cxy_r = 0.5 * (np.corrcoef(Z_r[keep, :, 0], rowvar=False) + np.corrcoef(Z_r[keep, :, 1], rowvar=False))
    cxy_n = 0.5 * (np.corrcoef(Z_n[keep, :, 0], rowvar=False) + np.corrcoef(Z_n[keep, :, 1], rowvar=False))
    p_r, cnts = binned_corr(cxy_r, P["Dist"], pair, bins)
    p_n, _ = binned_corr(cxy_n, P["Dist"], pair, bins)
    se_p = fit_se_curve(centers_cm, p_r, cnts)
    Zr = Z_r[keep][:, eval_mask, :].reshape(nk, -1)
    Zn = Z_n[keep][:, eval_mask, :].reshape(nk, -1)
    Zr_u = (Zr - Zr.mean(0)) / np.maximum(Zr.std(0), 1e-6)
    Zn_u = (Zn - Zn.mean(0)) / np.maximum(Zn.std(0), 1e-6)
    B0 = P["B_id"][:20, eval_mask, :2].reshape(20, -1)
    v_r = np.diag(B0 @ (Zr_u.T @ Zr_u / nk) @ B0.T)
    v_n = np.diag(B0 @ (Zn_u.T @ Zn_u / nk) @ B0.T)
    zs = Zr.reshape(-1)
    t_df, _, _ = stats.t.fit(zs[np.abs(zs) < 15], floc=0.0)
    ez2, ez2n = float(np.mean(zs ** 2)), float(np.mean(Zn ** 2))
    reg = {}
    if obs_mask is None:
        for g in ("hockey_mask", "upper_lip", "lower_lip", "eyes", "teeth", "tongue", "ears"):
            gm = P["gmasks"][g]
            zr_g, zn_g = Z_r[keep][:, gm, :].reshape(-1), Z_n[keep][:, gm, :].reshape(-1)
            rr_g = np.linalg.norm(R_r[keep][:, gm, :], axis=-1).reshape(-1)
            ss_g = SIG[keep][:, gm].reshape(-1)
            e1, e2 = float(np.mean(zr_g ** 2)), float(np.mean(zn_g ** 2))
            reg[g] = dict(rmse=float(np.sqrt(np.mean(R_r[keep][:, gm, :] ** 2))),
                          sig50=float(np.median(ss_g)), ratio=e1 / max(e2, 1e-9),
                          gt3s=float(np.mean(np.abs(zr_g) > 3.0)),
                          sp=float(stats.spearmanr(ss_g, rr_g).statistic))
    out = dict(
        tag=tag, runtime_s=dt, n_kept=nk, n_total=n,
        rmse_px=float(np.sqrt(np.mean(R_r[keep][:, eval_mask, :] ** 2))),
        sig50_px=float(np.median(SIG[keep][:, eval_mask])),
        ez2_real=ez2, ez2_null=ez2n, ratio_vs_null=ez2 / max(ez2n, 1e-9),
        student_t_df=float(t_df), centers_cm=centers_cm,
        pearson=p_r, iid_null_p=p_n, se_p=se_p,
        id20_vs_null=float(np.median(v_r / np.maximum(v_n, 1e-9))),
        per_region=reg,
    )
    print(f"[{tag}] {dt:.1f}s | kept={nk}/{n} | rmse={out['rmse_px']:.2f} sig50={out['sig50_px']:.2f} "
          f"ratio={out['ratio_vs_null']:.2f}x | p0.25={p_r[0]:+.3f} p0.75={p_r[1]:+.3f} p2.5={p_r[4]:+.3f} "
          f"| SE rho={se_p['rho']:.2f} ell={se_p['ell_cm']:.2f}cm | id20_vs_null={out['id20_vs_null']:.2f}x | t_df={t_df:.2f}",
          flush=True)
    return out


# ----------------------------------------------------------------------------- Empirical Bayes (LAPACK + PyTorch CUDA)
def fit_eb(P, lins, *, per_region, with_corr, init_s=None, init_corr=None, maxiter=50,
           device=None, chunk_size=12):
    """Exact analytic-gradient per-image marginal-likelihood EB."""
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
        x0[n_s] = np.log(r0 / (1.0 - r0))
        x0[n_s + 1] = np.log(np.clip(e0, 0.0025, 0.07))
        bounds += [(-6.0, 6.0), (np.log(0.002), np.log(0.08))]

    if device is not None:
        N_eb = len(lins)
        D_t = torch.as_tensor(D, dtype=torch.float64, device=device)
        D2_t = D_t * D_t
        eye_m = torch.eye(m, dtype=torch.float64, device=device)
        reg_t = torch.as_tensor(reg_of, dtype=torch.long, device=device)
        APAt_all = torch.as_tensor(np.stack([x["APAt"] for x in lins]), dtype=torch.float64, device=device)
        rlin_all = torch.as_tensor(np.stack([x["r_lin"] for x in lins]), dtype=torch.float64, device=device)
        sig_all = torch.as_tensor(np.stack([x["sig"] for x in lins]), dtype=torch.float64, device=device)
        d_idx = torch.arange(2 * m, device=device)

        def pack_torch(th):
            log_s = th[:n_s]
            s_reg_t = torch.as_tensor(np.exp(log_s), dtype=torch.float64, device=device)
            if with_corr:
                rho = float(1.0 / (1.0 + np.exp(-np.clip(th[n_s], -12.0, 12.0))))
                ell = float(np.exp(th[n_s + 1]))
                Kmat = torch.exp(-0.5 * D2_t / (ell * ell))
                Cmat = (1.0 - rho) * eye_m + rho * Kmat
                K_minus_I = Kmat - eye_m
                dK_dl = Kmat * (D2_t / (ell * ell))
            else:
                rho, ell = 0.0, 0.01
            total = 0.0
            grad_s = torch.zeros(n_s, dtype=torch.float64, device=device)
            g_rho = 0.0
            g_ell = 0.0
            for a in range(0, N_eb, chunk_size):
                b = min(a + chunk_size, N_eb)
                sv = sig_all[a:b] * s_reg_t[reg_t].unsqueeze(0)  # (c, m)
                M = APAt_all[a:b].clone()
                if with_corr:
                    Sp = sv.unsqueeze(2) * Cmat.unsqueeze(0) * sv.unsqueeze(1)
                    M[:, 0::2, 0::2] += Sp
                    M[:, 1::2, 1::2] += Sp
                else:
                    sv2 = sv * sv
                    idx_m = torch.arange(m, device=device)
                    M[:, 2 * idx_m, 2 * idx_m] += sv2
                    M[:, 2 * idx_m + 1, 2 * idx_m + 1] += sv2
                M[:, d_idx, d_idx] += 1e-6
                L_chol, info = torch.linalg.cholesky_ex(M)
                if bool((info != 0).any()):
                    return 1e18, np.zeros_like(th)
                rv = rlin_all[a:b]
                alpha = torch.cholesky_solve(rv.unsqueeze(-1), L_chol).squeeze(-1)
                logdet = 2.0 * torch.log(torch.diagonal(L_chol, dim1=-2, dim2=-1)).sum(dim=-1)
                total += 0.5 * float((logdet + (rv * alpha).sum(dim=-1)).sum().item())
                Minv = torch.cholesky_inverse(L_chol)
                G = 0.5 * (Minv - alpha.unsqueeze(-1) * alpha.unsqueeze(-2))
                Gp = G[:, 0::2, 0::2] + G[:, 1::2, 1::2]
                if with_corr:
                    gs = 2.0 * (Gp * Sp).sum(dim=-1)  # (c, m)
                    outer_sv = sv.unsqueeze(2) * sv.unsqueeze(1)
                    Gp_sv = Gp * outer_sv
                    g_rho += float((Gp_sv * K_minus_I.unsqueeze(0)).sum().item()) * rho * (1.0 - rho)
                    g_ell += float((Gp_sv * (rho * dK_dl).unsqueeze(0)).sum().item())
                else:
                    gs = 2.0 * torch.diagonal(Gp, dim1=-2, dim2=-1) * (sv * sv)
                if per_region:
                    grad_s.index_add_(0, reg_t, gs.sum(dim=0))
                else:
                    grad_s[0] += gs.sum()
            grad = np.zeros_like(th)
            grad[:n_s] = grad_s.cpu().numpy() + 2e-2 * log_s
            if with_corr:
                grad[n_s] = g_rho
                grad[n_s + 1] = g_ell
            return total + 1e-2 * float(np.sum(log_s ** 2)), grad

        res = optimize.minimize(pack_torch, x0, method="L-BFGS-B", jac=True, bounds=bounds,
                                options=dict(maxiter=maxiter, ftol=1e-5))
        del APAt_all, rlin_all, sig_all, D_t, D2_t, eye_m, reg_t
        if device.type == "cuda":
            torch.cuda.empty_cache()
    else:
        def pack_cpu(th):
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
                M[0::2, 0::2] += Sp; M[1::2, 1::2] += Sp
                M[np.diag_indices_from(M)] += 1e-6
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
                    outer_sv = sv[:, None] * sv[None, :]
                    grad[n_s] += float(np.sum(Gp * outer_sv * (Kmat - np.eye(m)))) * rho * (1 - rho)
                    grad[n_s + 1] += float(np.sum(Gp * outer_sv * (rho * dK_dl)))
                else:
                    gs = 2.0 * np.diag(Gp) * (sv ** 2)
                    if per_region:
                        np.add.at(grad[:n_s], reg_of, gs)
                    else:
                        grad[0] += float(gs.sum())
            grad[:n_s] += 2e-2 * log_s
            return total + 1e-2 * float(np.sum(log_s ** 2)), grad

        res = optimize.minimize(pack_cpu, x0, method="L-BFGS-B", jac=True, bounds=bounds,
                                options=dict(maxiter=maxiter, ftol=1e-5))

    th = res.x
    s_reg = np.exp(th[:n_s]) if per_region else np.repeat(np.exp(th[0]), len(REGION_NAMES))
    rho = float(1.0 / (1.0 + np.exp(-th[n_s]))) if with_corr else 0.0
    ell = float(np.exp(th[n_s + 1])) if with_corr else 0.0
    bound_hits = []
    for i, (lo, hi) in enumerate(bounds):
        if th[i] <= lo + 1e-3:
            bound_hits.append(f"p{i}_lo")
        elif th[i] >= hi - 1e-3:
            bound_hits.append(f"p{i}_hi")
    return dict(s_reg=s_reg, rho=rho, ell=ell, nfev=int(res.nfev),
                success=bool(res.success), bound_hits=bound_hits)


def cov_sp_np(sig, Dist, reg_of7, par):
    s = sig * np.asarray(par["s_reg"])[reg_of7]
    if par["rho"] <= 1e-8:
        return np.diag(s ** 2)
    return s[:, None] * ((1.0 - par["rho"]) * np.eye(len(sig)) + par["rho"] * se_kernel(Dist, par["ell"])) * s[None, :]


def build_weight_spec_params(name: str, eb_temp: dict, eb_reg_diag: dict,
                             eb_global: dict, eb_reg: dict) -> dict:
    if name == "naive":
        return dict(kind="diag_naive", n_gn=0)
    if name == "gnm_style":
        return dict(kind="diag_gnm", n_gn=3)
    if name == "temp_ml":
        return dict(kind="diag_scaled", s_reg=np.repeat(eb_temp["s_reg"][0], len(REGION_NAMES)), n_gn=3)
    if name == "reg_diag_eb":
        return dict(kind="diag_scaled", s_reg=np.asarray(eb_reg_diag["s_reg"]), n_gn=3)
    if name == "gls_eb_global":
        return dict(kind="gls", par=eb_global, n_gn=3)
    if name == "gls_eb_reg":
        return dict(kind="gls", par=eb_reg, n_gn=3)
    if name == "sandwich_eb":
        return dict(kind="sandwich", par=eb_reg, n_gn=0)
    raise ValueError(name)


def _weights_for_image_np(sig, reg_of7, spec):
    """Returns (w_diag_or_None, Sinv_or_None, sand_or_None) exploiting x/y separability."""
    kind = spec["kind"]
    if kind == "diag_naive":
        return 1.0 / np.maximum(sig, 0.15) ** 2, None, None
    if kind == "diag_gnm":
        raw = 1.0 / np.maximum(sig, 0.25) ** 2
        med_r = np.median(raw)
        rel = (raw / med_r) ** 0.25
        return rel * (med_r / np.median(rel)), None, None
    if kind == "diag_scaled":
        s = np.maximum(np.asarray(spec["s_reg"])[reg_of7] * sig, 0.1)
        return 1.0 / (s * s), None, None
    if kind == "gls":
        Sp = cov_sp_np(sig, spec["Dist"], reg_of7, spec["par"])
        cf, _ = lapack.dpotrf(Sp + 1e-8 * np.eye(len(Sp)), lower=1, overwrite_a=0)
        il, _ = lapack.dpotri(cf, lower=1, overwrite_c=1)
        Sinv = np.tril(il) + np.tril(il, -1).T
        return None, Sinv, None
    if kind == "sandwich":
        w_d = 1.0 / np.maximum(sig, 0.15) ** 2
        sand = cov_sp_np(sig, spec["Dist"], reg_of7, spec["par"])
        return w_d, None, sand
    raise ValueError(kind)


def solve_batch_torch(P, warm_lins: list[dict], spec: dict, *,
                      batch_size: int = 16, device=None) -> tuple[np.ndarray, np.ndarray]:
    """Block-separable GLS / Diagonal / Sandwich Gauss-Newton solver (returns alpha_id, Cov_id)."""
    spec = dict(spec, Dist=P["Dist"])
    N, L, K_id = len(warm_lins), P["L"], P["K_id"]
    n_gn = int(spec["n_gn"])
    alpha_out = np.zeros((N, K_id), dtype=np.float64)
    cov_out = np.zeros((N, K_id, K_id), dtype=np.float64)

    if device is None:
        prior = P["prior_map"]
        for ii, lin in enumerate(warm_lins):
            w_d, Sinv, sand = _weights_for_image_np(lin["sig"], P["reg_of7"], spec)
            R, t, lf, c = lin["R"].copy(), lin["t"].copy(), float(lin["lf"]), lin["c"].copy()
            yv = lin["y"].reshape(-1)
            for _ in range(n_gn):
                pred, J = fwd_and_jac(P, R, t, lf, c)
                rv = yv - pred.reshape(-1)
                if w_d is not None:
                    wv = np.repeat(w_d, 2)
                    JW = J * wv[:, None]
                    cur_d = float(np.sum(wv * rv * rv))
                else:
                    JW = np.empty_like(J)
                    JW[0::2] = Sinv @ J[0::2]
                    JW[1::2] = Sinv @ J[1::2]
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
                    if w_d is not None:
                        vd = float(np.sum(wv * rnv * rnv))
                    else:
                        vd = float(rnv[0::2] @ (Sinv @ rnv[0::2]) + rnv[1::2] @ (Sinv @ rnv[1::2]))
                    val = 0.5 * (vd + float(prior[6] * (lfn - LOGF_MEAN) ** 2 + np.sum(prior[7:] * cn * cn)))
                    if val <= cur + 1e-6:
                        R, t, lf, c = Rn, tn, lfn, cn; acc = True; break
                if not acc or np.linalg.norm(step) < 1e-3:
                    break
            _, J = fwd_and_jac(P, R, t, lf, c)
            if w_d is not None:
                wv = np.repeat(w_d, 2)
                JW = J * wv[:, None]
            else:
                JW = np.empty_like(J)
                JW[0::2] = Sinv @ J[0::2]
                JW[1::2] = Sinv @ J[1::2]
            H_inv = np.linalg.inv(J.T @ JW + np.diag(prior))
            if sand is not None:
                JTW_e = J[0::2].T * w_d[None, :]
                JTW_o = J[1::2].T * w_d[None, :]
                meat = JTW_e @ (sand @ JTW_e.T) + JTW_o @ (sand @ JTW_o.T) + np.diag(prior)
                Cov = H_inv @ meat @ H_inv
            else:
                Cov = H_inv
            alpha_out[ii] = c[:K_id]
            cov_out[ii] = Cov[7:7 + K_id, 7:7 + K_id]
        return alpha_out, cov_out

    Pt = _stage_problem_torch(P, device)
    prior = Pt["prior_map"]
    diag_prior = torch.diag(prior).unsqueeze(0)
    d_idx = torch.arange(7 + P["K"], device=device)
    eye_m = torch.eye(L, dtype=torch.float64, device=device)
    lf_min, lf_max = float(np.log(250.0)), float(np.log(3500.0))
    kind = spec["kind"]
    Kmat_t = None
    if kind in ("gls", "sandwich"):
        par = spec["par"]
        rho = float(par["rho"])
        s_reg_t = torch.as_tensor(np.asarray(par["s_reg"]), dtype=torch.float64, device=device)
        if rho > 1e-8:
            Cmat_t = (1.0 - rho) * eye_m + rho * torch.exp(-0.5 * (Pt["Dist"] / float(par["ell"])) ** 2)
        else:
            Cmat_t = eye_m
        Kmat_t = (s_reg_t, Cmat_t)

    for s in range(0, N, batch_size):
        e = min(s + batch_size, N)
        B = e - s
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
            raw = 1.0 / torch.clamp(sig_t, min=0.25) ** 2
            med_r = torch.median(raw, dim=1, keepdim=True).values
            rel = (raw / med_r) ** 0.25
            w_d = rel * (med_r / torch.median(rel, dim=1, keepdim=True).values)
        elif kind == "diag_scaled":
            sr = torch.as_tensor(np.asarray(spec["s_reg"]), dtype=torch.float64, device=device)
            sc = torch.clamp(sig_t * sr[Pt["reg_of7"]].unsqueeze(0), min=0.1)
            w_d = 1.0 / (sc * sc)
        elif kind == "gls":
            sr, Cmat = Kmat_t
            sv = sig_t * sr[Pt["reg_of7"]].unsqueeze(0)
            Sp = sv.unsqueeze(2) * Cmat.unsqueeze(0) * sv.unsqueeze(1) + 1e-8 * eye_m.unsqueeze(0)
            L_chol, _ = torch.linalg.cholesky_ex(Sp)
            Sinv = torch.cholesky_inverse(L_chol)
        elif kind == "sandwich":
            w_d = 1.0 / torch.clamp(sig_t, min=0.15) ** 2
            sr, Cmat = Kmat_t
            sv = sig_t * sr[Pt["reg_of7"]].unsqueeze(0)
            sand = sv.unsqueeze(2) * Cmat.unsqueeze(0) * sv.unsqueeze(1)

        wv = w_d.repeat_interleave(2, dim=1) if w_d is not None else None
        active = torch.ones(B, dtype=torch.bool, device=device)
        for _ in range(n_gn):
            if not active.any():
                break
            ai = torch.where(active)[0]
            Ba = int(ai.numel())
            pred, J = _fwd_and_jac_batch_torch(Pt, R[ai], t[ai], lf[ai], c[ai])
            rv = yv[ai] - pred.reshape(Ba, 2 * L)
            if w_d is not None:
                JW = J * wv[ai].unsqueeze(-1)
                cur_d = (wv[ai] * rv * rv).sum(dim=-1)
            else:
                Si = Sinv[ai]
                JW = torch.empty_like(J)
                JW[:, 0::2, :] = torch.bmm(Si, J[:, 0::2, :])
                JW[:, 1::2, :] = torch.bmm(Si, J[:, 1::2, :])
                re, ro = rv[:, 0::2], rv[:, 1::2]
                cur_d = (re * torch.bmm(Si, re.unsqueeze(-1)).squeeze(-1)).sum(-1) + \
                        (ro * torch.bmm(Si, ro.unsqueeze(-1)).squeeze(-1)).sum(-1)
            H = torch.bmm(J.transpose(1, 2), JW) + diag_prior
            dH = torch.clamp(torch.diagonal(H, dim1=-2, dim2=-1), min=1.0)
            H[:, d_idx, d_idx] += 1e-6 * dH
            dlf = lf[ai] - LOGF_MEAN
            gp = torch.cat([
                torch.zeros((Ba, 6), dtype=torch.float64, device=device),
                dlf.unsqueeze(-1), c[ai],
            ], dim=-1) * prior.unsqueeze(0)
            rhs = torch.bmm(JW.transpose(1, 2), rv.unsqueeze(-1)).squeeze(-1) - gp
            step = torch.linalg.solve(H, rhs.unsqueeze(-1)).squeeze(-1)
            cur = 0.5 * (cur_d + prior[6] * dlf * dlf + (prior[7:].unsqueeze(0) * c[ai] * c[ai]).sum(-1))

            acc = torch.zeros(Ba, dtype=torch.bool, device=device)
            for a_s in (1.0, 0.5, 0.25):
                pend = torch.where(~acc)[0]
                if pend.numel() == 0:
                    break
                gi = ai[pend]
                st = a_s * step[pend]
                Rn = torch.bmm(_rotvec_to_mat_torch(st[:, :3]), R[gi])
                tn = t[gi] + st[:, 3:6]
                lfn = torch.clamp(lf[gi] + st[:, 6], lf_min, lf_max)
                cn = c[gi] + st[:, 7:]
                Xn = Pt["Tc"].unsqueeze(0) + torch.matmul(cn, Pt["B_flat"].T).view(len(pend), L, 3)
                pn, Xcn, _, _, _ = _project_batch_torch(Xn, Rn, tn, torch.exp(lfn))
                rnv = yv[gi] - pn.reshape(len(pend), 2 * L)
                if w_d is not None:
                    vd = (wv[gi] * rnv * rnv).sum(dim=-1)
                else:
                    Sip = Sinv[gi]
                    rne, rno = rnv[:, 0::2], rnv[:, 1::2]
                    vd = (rne * torch.bmm(Sip, rne.unsqueeze(-1)).squeeze(-1)).sum(-1) + \
                         (rno * torch.bmm(Sip, rno.unsqueeze(-1)).squeeze(-1)).sum(-1)
                dlfn = lfn - LOGF_MEAN
                val = 0.5 * (vd + prior[6] * dlfn * dlfn + (prior[7:].unsqueeze(0) * cn * cn).sum(-1))
                ok = (Xcn[:, :, 2].min(dim=1).values >= 0.05) & (val <= cur[pend] + 1e-6)
                if ok.any():
                    ok_l = torch.where(ok)[0]
                    ok_p = pend[ok_l]
                    ok_g = ai[ok_p]
                    R[ok_g], t[ok_g], lf[ok_g], c[ok_g] = Rn[ok_l], tn[ok_l], lfn[ok_l], cn[ok_l]
                    acc[ok_p] = True
            active[ai] = acc & (torch.linalg.norm(step, dim=-1) >= 1e-3)

        _, J = _fwd_and_jac_batch_torch(Pt, R, t, lf, c)
        if w_d is not None:
            JW = J * wv.unsqueeze(-1)
        else:
            JW = torch.empty_like(J)
            JW[:, 0::2, :] = torch.bmm(Sinv, J[:, 0::2, :])
            JW[:, 1::2, :] = torch.bmm(Sinv, J[:, 1::2, :])
        H_inv = torch.linalg.inv(torch.bmm(J.transpose(1, 2), JW) + diag_prior)
        if sand is not None:
            JTW_e = J[:, 0::2, :].transpose(1, 2) * w_d.unsqueeze(1)
            JTW_o = J[:, 1::2, :].transpose(1, 2) * w_d.unsqueeze(1)
            meat = (torch.bmm(JTW_e, torch.bmm(sand, JTW_e.transpose(1, 2)))
                    + torch.bmm(JTW_o, torch.bmm(sand, JTW_o.transpose(1, 2)))
                    + diag_prior)
            Cov = torch.bmm(H_inv, torch.bmm(meat, H_inv))
        else:
            Cov = H_inv
        alpha_out[s:e] = c[:, :K_id].cpu().numpy()
        cov_out[s:e] = Cov[:, 7:7 + K_id, 7:7 + K_id].cpu().numpy()
        if device.type == "cuda":
            del J, JW, H_inv, Cov
            torch.cuda.empty_cache()

    return alpha_out, cov_out


# ----------------------------------------------------------------------------- LFW E2 & side-by-side summary
def icc_oneway(vals, groups):
    uniq = np.unique(groups); G = len(uniq); N, D = vals.shape
    grand = vals.mean(0); ssb = np.zeros(D); ssw = np.zeros(D); ns = []
    for g in uniq:
        sub = vals[groups == g]; ng = len(sub); ns.append(ng); mg = sub.mean(0)
        ssb += ng * (mg - grand) ** 2; ssw += np.sum((sub - mg) ** 2, 0)
    k0 = (N - np.sum(np.array(ns) ** 2) / N) / max(G - 1, 1)
    msb, msw = ssb / max(G - 1, 1), ssw / max(N - G, 1)
    den = msb + (k0 - 1.0) * msw
    out = np.zeros(D, dtype=np.float64)
    np.divide(msb - msw, den, out=out, where=den > 1e-12)
    return out


def run_lfw_e2_staged(P, glr_lfw, eb_temp, eb_reg_diag, eb_global, eb_reg,
                      ckpt_dir: Path, device=None, batch_size=16):
    act = P["active_mask"]
    n_lfw = glr_lfw["coords_roi"].shape[0]
    pids = glr_lfw["person_ids"]
    coords_act = glr_lfw["coords_roi"][:, act]
    sigmas_act = glr_lfw["sigmas_roi"][:, act]

    warm_npz = ckpt_dir / "lfw_warm_lins.npz"
    if warm_npz.exists():
        w = np.load(warm_npz, allow_pickle=False)
        warm_lins = [
            dict(R=w["R"][i], t=w["t"][i], lf=float(w["lf"][i]), c=w["c"][i],
                 sig=w["sig"][i], y=w["y"][i], hm_rmse=float(w["hm_rmse"][i]))
            for i in range(len(w["lf"]))
        ]
        print(f"[cache] {warm_npz.name} ({len(warm_lins)} fits)", flush=True)
    else:
        t0 = time.perf_counter()
        raw_lins = fit_batch_torch(P, coords_act, sigmas_act, mode="bayes",
                                   batch_size=max(batch_size, 24), device=device)
        atomic_savez(
            warm_npz,
            R=np.stack([x["R"] for x in raw_lins]),
            t=np.stack([x["t"] for x in raw_lins]),
            lf=np.array([x["lf"] for x in raw_lins]),
            c=np.stack([x["c"] for x in raw_lins]),
            sig=np.stack([x["sig"] for x in raw_lins]),
            y=np.stack([x["y"] for x in raw_lins]),
            hm_rmse=np.array([x["hm_rmse"] for x in raw_lins]),
        )
        warm_lins = raw_lins
        print(f"[LFW warm] fitted {n_lfw} images in {time.perf_counter() - t0:.1f}s "
              f"(p50={np.median([x['hm_rmse'] for x in warm_lins]):.2f} px)", flush=True)

    rmses = np.array([x["hm_rmse"] for x in warm_lins])
    ok = rmses <= 2.5
    cnt = collections.Counter(int(p) for p, m in zip(pids, ok) if m)
    vp = {p for p, c_ in cnt.items() if c_ >= 2}
    idx = [i for i in range(n_lfw) if ok[i] and int(pids[i]) in vp]
    kept_lins, kept_pids = [warm_lins[i] for i in idx], pids[idx]

    by_pid = collections.defaultdict(list)
    for ii, p in enumerate(kept_pids):
        by_pid[int(p)].append(ii)

    stage_json = ckpt_dir / "lfw_e2_stage.json"
    saved = load_json_if_exists(stage_json, {"n_kept_images": len(kept_lins), "n_total_images": n_lfw,
                                             "n_kept_identities": len(vp), "methods": {}})
    methods = saved.setdefault("methods", {})
    names = ["naive", "gnm_style", "temp_ml", "reg_diag_eb", "gls_eb_global", "gls_eb_reg", "sandwich_eb"]
    for name in names:
        if name in methods:
            m0 = methods[name]
            print(f"  [cache LFW {name:14s}] hit90={m0['hit90_outer_mean']:.3f} "
                  f"repRMSE={m0['rep_rmse_outer_mm']:.2f}mm ICC_out={m0['icc_outer_mean']:.3f}", flush=True)
            continue
        t0 = time.perf_counter()
        spec = build_weight_spec_params(name, eb_temp, eb_reg_diag, eb_global, eb_reg)
        al, Covs = solve_batch_torch(P, kept_lins, spec, batch_size=batch_size, device=device)
        cd = np.diagonal(Covs, axis1=-2, axis2=-1)
        v = P["mc"][None] + np.einsum("qdk,nk->nqd", P["mG"], al)
        mh = np.linalg.norm(v, axis=-1)
        u = v / np.linalg.norm(v, axis=-1, keepdims=True)
        g = np.einsum("nqd,qdk->nqk", u, P["mG"])
        ms = np.sqrt(np.maximum(np.einsum("nqk,nkl,nql->nq", g, Covs, g), 1e-12))

        diffs, zds = [], []
        for idxs in by_pid.values():
            for a_i in range(len(idxs)):
                for b_i in range(a_i + 1, len(idxs)):
                    a, b = idxs[a_i], idxs[b_i]
                    diffs.append(mh[a] - mh[b])
                    zds.append((mh[a] - mh[b]) / np.sqrt(ms[a] ** 2 + ms[b] ** 2))
        diffs, zds = np.array(diffs), np.array(zds)
        icc_id = icc_oneway(al, kept_pids)
        rel = 1.0 - cd.mean(0) / (ID_SD ** 2)
        icc_m = icc_oneway(mh, kept_pids)
        methods[name] = dict(
            n_pairs=int(len(diffs)),
            hit90_outer_mean=float((np.abs(zds[:, :4]) <= Z90).mean()),
            joint_hit90_outer=float((np.abs(zds[:, :4]) <= Z90_JOINT4).all(axis=1).mean()),
            rms_z_outer_mean=float(np.sqrt(np.mean(zds[:, :4] ** 2))),
            mad_z_outer_mean=float(np.median(np.abs(zds[:, :4]))),
            rep_rmse_outer_mm=float(1e3 * np.sqrt(np.mean(diffs[:, :4] ** 2) / 2.0)),
            pred_sd_outer_mm=float(1e3 * np.sqrt(np.mean(ms[:, :4] ** 2))),
            icc_outer_mean=float(icc_m[:4].mean()),
            dental_icc=float(icc_m[4]),
            icc_ge_050=int((icc_id >= 0.50).sum()),
            icc_ge_075=int((icc_id >= 0.75).sum()),
            icc_lt_020=int((icc_id < 0.20).sum()),
            spearman_with_1_minus_pdi=float(stats.spearmanr(icc_id, rel).statistic),
            runtime_s=float(time.perf_counter() - t0),
        )
        saved["n_kept_images"] = len(kept_lins)
        saved["n_total_images"] = n_lfw
        saved["n_kept_identities"] = len(vp)
        atomic_write_json(stage_json, saved)
        m0 = methods[name]
        print(f"  [LFW {name:14s}] {m0['runtime_s']:.1f}s | hit90={m0['hit90_outer_mean']:.3f} "
              f"jhit={m0['joint_hit90_outer']:.3f} repRMSE={m0['rep_rmse_outer_mm']:.2f}mm "
              f"ICC_out={m0['icc_outer_mean']:.3f} ID>=0.5/0.75={m0['icc_ge_050']}/{m0['icc_ge_075']} "
              f"rho_PDI={m0['spearman_with_1_minus_pdi']:+.3f}", flush=True)
    return saved


def print_side_by_side(vit_res: dict):
    print("\n================ side-by-side: edge_xxs vs vit_large ================", flush=True)
    for key_ref, key_v in (("bayes_full", "bayes_full"),
                           ("bayes_ho50", "bayes_holdout_50pct_hm"),
                           ("bayes_ho_nose", "bayes_holdout_nose")):
        if key_v not in vit_res["v3_ffhq"]:
            continue
        e = EDGE_XXS_REF["v3_ffhq"][key_ref]
        v = vit_res["v3_ffhq"][key_v]
        print(f"{key_v:24s} | rmse {e['rmse_px']:.2f}->{v['rmse_px']:.2f} | "
              f"sig50 {e['sig50_px']:.2f}->{v['sig50_px']:.2f} | "
              f"ratio {e['ratio_vs_null']:.2f}x->{v['ratio_vs_null']:.2f}x | "
              f"SE rho {e['rho']:.2f}->{v['se_p']['rho']:.2f} ell {e['ell_cm']:.2f}->{v['se_p']['ell_cm']:.2f}cm",
              flush=True)
    ev = EDGE_XXS_REF["v3_ffhq"]["bayes_full"]
    vv = vit_res["v3_ffhq"]["bayes_full"]["per_region"]
    vt = vit_res["v3_ffhq"]["gnm_tempered_full"]["per_region"]["eyes"]
    print(f"eyes (bayes / pwr=0.25)  | edge_xxs {ev['eyes_ratio']:.2f}x / 8.08x -> "
          f"vit_large {vv['eyes']['ratio']:.2f}x / {vt['ratio']:.2f}x", flush=True)
    er = vit_res["ffhq_eb"]["eb_reg"]
    print(f"FFHQ EB vit_large        | rho={er['rho']:.3f} ell={er['ell_cm']:.2f}cm | "
          + " ".join(f"{n}:{v:.2f}" for n, v in zip(REGION_NAMES, er["s_reg"])), flush=True)
    e0 = EDGE_XXS_REF["ffhq_eb"]["eb_reg"]
    print(f"FFHQ EB edge_xxs (713)   | rho={e0['rho']:.3f} ell={e0['ell_cm']:.2f}cm | "
          + " ".join(f"{n}:{v:.2f}" for n, v in zip(REGION_NAMES, e0["s_reg"])), flush=True)
    if vit_res.get("lfw_e2"):
        for m in ("naive", "gnm_style", "gls_eb_global", "gls_eb_reg", "sandwich_eb"):
            e1 = EDGE_XXS_REF["lfw_e2"][m]
            v1 = vit_res["lfw_e2"]["methods"][m]
            print(f"LFW {m:14s}       | hit90 {e1['hit90']:.3f}->{v1['hit90_outer_mean']:.3f} | "
                  f"repRMSE {e1['rep_rmse_mm']:.2f}->{v1['rep_rmse_outer_mm']:.2f}mm | "
                  f"ICC {e1.get('icc_out', float('nan')):.3f}->{v1['icc_outer_mean']:.3f}", flush=True)
    print("=====================================================================", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workdir", default="/content/work_vit_large")
    ap.add_argument("--ckpt-dir", default="/content/drive/MyDrive/gnm-uq/checkpoints/vit_large_audit")
    ap.add_argument("--model-dir", default="/content/models")
    ap.add_argument("--cache-models-to-drive", action="store_true")
    ap.add_argument("--n-ffhq", type=int, default=200)
    ap.add_argument("--n-eb", type=int, default=35)
    ap.add_argument("--skip-lfw", action="store_true")
    ap.add_argument("--accelerator", choices=["auto", "gpu", "cpu"], default="auto")
    ap.add_argument("--device", choices=["auto", "cuda", "cpu"], default="auto")
    ap.add_argument("--num-threads", type=int, default=None)
    ap.add_argument("--save-every", type=int, default=10)
    ap.add_argument("--batch-size", type=int, default=24)
    ap.add_argument("--allow-slow-cpu", action="store_true")
    args = ap.parse_args()

    wd = Path(args.workdir)
    ckpt_dir = Path(args.ckpt_dir)
    model_dir = (ckpt_dir / "models") if args.cache_models_to_drive else Path(args.model_dir)
    wd.mkdir(parents=True, exist_ok=True)
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    model_dir.mkdir(parents=True, exist_ok=True)

    gnm_path = download_file(URLS["gnm_head"], model_dir / "gnm_head_v4.npz", "GNM Head v4")
    sp_path = download_file(URLS["sparse_68"], model_dir / "head_sparse_68.txt", "sparse_68")
    meta_path = download_file(URLS["glr_large_meta"], model_dir / "glr_large_metadata.json", "GLR vit_large metadata")
    model_path = download_file(URLS["glr_large_model"], model_dir / "glr_large.tflite", "GLR vit_large (1.59 GB)")

    # Lazy single LiteRT runner shared across Stage 1 & 2, closed before PyTorch CUDA!
    runner_box = []

    def get_runner():
        if not runner_box:
            runner_box.append(GLRRunner(model_path, meta_path, accelerator=args.accelerator,
                                        num_threads=args.num_threads,
                                        allow_slow_cpu=args.allow_slow_cpu))
        return runner_box[0]

    # Stage 1: FFHQ GLR
    ffhq_items = fetch_ffhq_200(wd / "ffhq_sample", count=args.n_ffhq, size=512)
    glr_ffhq = run_glr_batch(get_runner, wd / "ffhq_sample", ffhq_items, "file",
                             ckpt_dir / "ffhq_glr_vit_large.npz", save_every=args.save_every)

    # Stage 2: LFW GLR (do before closing LiteRT runner so model compiles only once!)
    glr_lfw = None
    if not args.skip_lfw:
        lfw_items = fetch_lfw_cohort(wd / "lfw_multi", n_identities=50, per_identity=4)
        glr_lfw = run_glr_batch(get_runner, wd / "lfw_multi", lfw_items, "local_name",
                                ckpt_dir / "lfw_glr_vit_large.npz", save_every=args.save_every)

    if runner_box:
        runner_box[0].close()
        runner_box.clear()
        gc.collect()
        print("[GLRRunner] closed cleanly before PyTorch CUDA stages", flush=True)

    device = select_torch_device(args.device)
    print(f"[Compute] fitting device = {device if device is not None else 'NumPy/LAPACK CPU'}", flush=True)

    # Stage 3: v3 Marquardt audit (per sub-experiment checkpointing)
    P = load_problem(gnm_path, sp_path, glr_ffhq["landmark_indices"])
    rng = np.random.default_rng(7)
    hm = P["gmasks"]["hockey_mask"]
    hm_idx = np.where(hm)[0]
    ho_hm = np.zeros(P["L"], dtype=bool); ho_hm[rng.permutation(hm_idx)[:len(hm_idx) // 2]] = True
    nose = P["gmasks"]["nose_region"]

    v3_path = ckpt_dir / "v3_ffhq_stage.json"
    v3 = load_json_if_exists(v3_path, {})
    for key, tag, mode, om, em in (
        ("bayes_full", "bayes_full", "bayes", None, hm),
        ("gnm_tempered_full", "gnm_tempered_full", "gnm", None, hm),
        ("bayes_holdout_50pct_hm", "bayes_ho50", "bayes", ~ho_hm, ho_hm),
        ("bayes_holdout_nose", "bayes_ho_nose", "bayes", ~nose, nose),
    ):
        if key in v3:
            print(f"[cache v3] {key}", flush=True)
            continue
        v3[key] = run_v3_exp(P, glr_ffhq, tag, mode, om, em, rng,
                             device=device, batch_size=args.batch_size)
        atomic_write_json(v3_path, v3)

    # Stage 4: FFHQ 713-lm label-free EB (cached linearizations + per-model checkpointing)
    P_ne = load_problem_no_eye(gnm_path, sp_path, glr_ffhq["landmark_indices"])
    act = P_ne["active_mask"]
    n_eb = min(args.n_eb, len(ffhq_items))
    eb_path = ckpt_dir / "ffhq_eb_stage.json"
    eb_summary = load_json_if_exists(eb_path, {})
    needed = {"eb_temp", "eb_reg_diag", "eb_global", "eb_reg"}
    if not needed.issubset(eb_summary.keys()):
        print(f"Running label-free FFHQ EB on L={P_ne['L']} non-eyeball lm (n_eb={n_eb})", flush=True)
        eb_lins_npz = ckpt_dir / "ffhq_eb_lins.npz"
        if eb_lins_npz.exists():
            wl = np.load(eb_lins_npz, allow_pickle=False)
            if len(wl["lf"]) == n_eb:
                # Recompute r_lin, APAt quickly from saved converged states
                ffhq_lins = []
                for i in range(n_eb):
                    R_i, t_i, lf_i, c_i = wl["R"][i], wl["t"][i], float(wl["lf"][i]), wl["c"][i]
                    pred_i, J_i = fwd_and_jac(P_ne, R_i, t_i, lf_i, c_i)
                    res_i = wl["y"][i] - pred_i
                    dth = np.concatenate([np.zeros(6), [lf_i - LOGF_MEAN], c_i])
                    ffhq_lins.append(dict(
                        R=R_i, t=t_i, lf=lf_i, c=c_i, sig=wl["sig"][i], y=wl["y"][i],
                        hm_rmse=float(wl["hm_rmse"][i]),
                        r_lin=res_i.reshape(-1) + J_i @ dth,
                        APAt=(J_i * P_ne["inv_prior_ml"][None, :]) @ J_i.T,
                    ))
                print(f"[cache] {eb_lins_npz.name} (relinearized {n_eb} fits)", flush=True)
            else:
                ffhq_lins = None
        else:
            ffhq_lins = None

        if ffhq_lins is None:
            ffhq_lins = fit_batch_torch(
                P_ne, glr_ffhq["coords_roi"][:n_eb, act], glr_ffhq["sigmas_roi"][:n_eb, act],
                mode="bayes", batch_size=args.batch_size, device=device, return_lin_mats=True,
            )
            atomic_savez(
                eb_lins_npz,
                R=np.stack([x["R"] for x in ffhq_lins]),
                t=np.stack([x["t"] for x in ffhq_lins]),
                lf=np.array([x["lf"] for x in ffhq_lins]),
                c=np.stack([x["c"] for x in ffhq_lins]),
                sig=np.stack([x["sig"] for x in ffhq_lins]),
                y=np.stack([x["y"] for x in ffhq_lins]),
                hm_rmse=np.array([x["hm_rmse"] for x in ffhq_lins]),
            )

        conv_ffhq = [x for x in ffhq_lins if x["hm_rmse"] < 2.0]
        eb_summary["n_landmarks"] = P_ne["L"]
        eb_summary["n_excluded_eye"] = P_ne["n_excluded_eye"]
        eb_summary["n_eb"] = len(ffhq_lins)
        eb_summary["n_converged"] = len(conv_ffhq)
        eb_summary["region_names"] = list(REGION_NAMES)

        if "eb_temp" not in eb_summary:
            r = fit_eb(P_ne, conv_ffhq, per_region=False, with_corr=False, maxiter=30, device=device)
            eb_summary["eb_temp"] = dict(tau_ml=float(r["s_reg"][0]), s_reg=[float(x) for x in r["s_reg"]],
                                         rho=0.0, ell=0.0, nfev=r["nfev"], success=r["success"], bound_hits=r["bound_hits"])
            atomic_write_json(eb_path, eb_summary)
            print(f"[EB temp] tau_ML={r['s_reg'][0]:.3f} ok={r['success']}", flush=True)

        if "eb_reg_diag" not in eb_summary:
            r = fit_eb(P_ne, conv_ffhq, per_region=True, with_corr=False,
                       init_s=eb_summary["eb_temp"]["s_reg"], maxiter=40, device=device)
            eb_summary["eb_reg_diag"] = dict(s_reg=[float(x) for x in r["s_reg"]], rho=0.0, ell=0.0,
                                             nfev=r["nfev"], success=r["success"], bound_hits=r["bound_hits"])
            atomic_write_json(eb_path, eb_summary)
            print(f"[EB reg_diag] ok={r['success']} s_r={[round(x, 2) for x in r['s_reg']]}", flush=True)

        if "eb_global" not in eb_summary:
            r = fit_eb(P_ne, conv_ffhq, per_region=False, with_corr=True,
                       init_s=eb_summary["eb_temp"]["s_reg"], maxiter=50, device=device)
            eb_summary["eb_global"] = dict(s=float(r["s_reg"][0]), s_reg=[float(x) for x in r["s_reg"]],
                                           rho=r["rho"], ell=r["ell"], ell_cm=r["ell"] * 100.0,
                                           nfev=r["nfev"], success=r["success"], bound_hits=r["bound_hits"])
            atomic_write_json(eb_path, eb_summary)
            print(f"[EB global] s={r['s_reg'][0]:.3f} rho={r['rho']:.3f} ell={r['ell']*100:.2f}cm ok={r['success']}", flush=True)

        if "eb_reg" not in eb_summary:
            r = fit_eb(P_ne, conv_ffhq, per_region=True, with_corr=True,
                       init_s=eb_summary["eb_reg_diag"]["s_reg"],
                       init_corr=(eb_summary["eb_global"]["rho"], eb_summary["eb_global"]["ell"]),
                       maxiter=100, device=device)
            eb_summary["eb_reg"] = dict(s_reg=[float(x) for x in r["s_reg"]],
                                        rho=r["rho"], ell=r["ell"], ell_cm=r["ell"] * 100.0,
                                        nfev=r["nfev"], success=r["success"], bound_hits=r["bound_hits"])
            atomic_write_json(eb_path, eb_summary)
            print(f"[EB reg] rho={r['rho']:.3f} ell={r['ell']*100:.2f}cm ok={r['success']} "
                  f"s_r={[round(x, 2) for x in r['s_reg']]}", flush=True)
    else:
        print(f"[cache] {eb_path.name} (all 4 EB models complete)", flush=True)

    # Stage 5: LFW E2
    lfw_res = None
    if not args.skip_lfw and glr_lfw is not None:
        lfw_res = run_lfw_e2_staged(
            P_ne, glr_lfw,
            eb_summary["eb_temp"], eb_summary["eb_reg_diag"],
            eb_summary["eb_global"], eb_summary["eb_reg"],
            ckpt_dir=ckpt_dir, device=device, batch_size=min(args.batch_size, 16),
        )

    # Stage 6: Final summary
    out = dict(gnm_commit=GNM_COMMIT, glr_preset="vit_large", v3_ffhq=v3,
               ffhq_eb=eb_summary, lfw_e2=lfw_res, edge_xxs_ref=EDGE_XXS_REF)
    atomic_write_json(wd / "real_audit_vit_large.json", out)
    atomic_write_json(ckpt_dir / "real_audit_vit_large.json", out)
    print(f"wrote {ckpt_dir / 'real_audit_vit_large.json'}", flush=True)
    print_side_by_side(out)


if __name__ == "__main__":
    main()
