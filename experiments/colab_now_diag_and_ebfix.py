"""Diagnostics for NoW 3D bias decomposition (Task 1A) and multi-start 7-region EB (Task 1B).

Imports shared loaders, fitting, and evaluation utilities from colab_now_3d_audit.py
without modifying results/now_3d_audit_summary.json.

Part A — 3-way decomposition of 6-distance bias (especially outer_eye_dist / nose_height):
  1. Pure 3D-to-3D GNM oracle fit onto the 20 GT scans (reg_lam=1.0 and 25.0) + template scale
     + per-landmark 3D offset between GNM head_sparse_68.txt and NoW .pp annotations.
  2. Similarity ICP scale s_icp (pred_v -> scan_v) across 5 methods on all 352 images and exact
     additive identity: total_bias = scale_bias + shape_glr_bias + convention_gap.
  3. 2D GLR reprojection residual check at the 7 active landmarks nearest to lm7_T.

Part B — Multi-start 7-region NoW EB & in-domain re-evaluation:
  - Evaluates exact marginal NLL (with L2 log_s prior) for eb_temp, eb_reg_diag, eb_global,
    and 3 starts of eb_reg (from_global, balanced, from_reg_diag) on the same 35 unlabeled NoW
    images (linearizations reconstructed directly from now_warm_fits.npz).
  - Evaluates gls_eb_now_global, gls_eb_now_reg_ms, and sandwich_eb_now_ms on all 352 images.

Usage on Colab (after Drive is mounted):
  python3 -u /content/colab_now_diag_and_ebfix.py --device cpu
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import sys
import time

import numpy as np
from scipy import optimize, stats
from scipy.linalg import lapack
from scipy.spatial import cKDTree

sys.path.insert(0, str(Path(__file__).resolve().parent))
import colab_now_3d_audit as mod

DIAG_METHODS = ("naive", "gnm_style", "reg_diag_eb", "gls_eb_global", "gls_eb_reg")
LM7_LABELS = (
    "R_outer_eye(sp36)", "R_inner_eye(sp39)", "L_inner_eye(sp42)", "L_outer_eye(sp45)",
    "nose_bottom(sp33)", "R_mouth(sp48)", "L_mouth(sp54)",
)
LM7_PAIR_DEFS = (
    (0, 3), (1, 2), (5, 6), ("mid_eye", 4), (0, 5), (3, 6),
)


# ----------------------------------------------------------------------------- Part A helpers
def icp_align_return_srt(
    scan_v: np.ndarray,
    pred_v: np.ndarray,
    scan_lm7: np.ndarray,
    pred_lm7: np.ndarray,
    *,
    with_scale: bool = True,
    n_icp: int = 15,
    pred_tree: cKDTree | None = None,
    init_srt: tuple[float, np.ndarray, np.ndarray] | None = None,
) -> tuple[float, np.ndarray, np.ndarray, float]:
    """Single-KDTree inverse-transform ICP mapping pred_v -> scan_v; returns (s, R, t, lm7_init_rmse)."""
    if init_srt is None:
        s, R, t = mod.umeyama_align(pred_lm7, scan_lm7, with_scale=with_scale)
    else:
        s, R, t = float(init_srt[0]), init_srt[1].copy(), init_srt[2].copy()
        if not with_scale:
            s = 1.0
    lm_err = float(np.sqrt(np.mean(np.sum((s * (pred_lm7 @ R.T) + t - scan_lm7) ** 2, axis=1))))

    stride = max(1, len(scan_v) // 4000)
    sv_sub = scan_v[::stride]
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
        s_new, R_new, t_new = mod.umeyama_align(pred_v[nn_i[keep]], sv_sub[keep], with_scale=with_scale)
        converged = (
            abs(s_new - s) < 1e-4
            and float(np.linalg.norm(t_new - t)) < 0.02
            and float(np.linalg.norm(R_new - R)) < 5e-4
        )
        s, R, t = s_new, R_new, t_new
        if converged:
            break
    return float(s), R, t, lm_err


def compute_6_meas_from_lm7(lm7_mm: np.ndarray) -> np.ndarray:
    """Compute the 6 NoW Euclidean distances (mm) from (7, 3) landmarks."""
    out = np.empty(len(mod.NOW_MEAS_NAMES), dtype=np.float64)
    for qi, (a, b) in enumerate(LM7_PAIR_DEFS):
        pa = 0.5 * (lm7_mm[1] + lm7_mm[2]) if a == "mid_eye" else lm7_mm[a]
        out[qi] = float(np.linalg.norm(pa - lm7_mm[b]))
    return out


def fit_3d_oracle_to_scan(
    se_T_mm: np.ndarray,
    se_B_mm: np.ndarray,
    se_tris: np.ndarray,
    se_inc: np.ndarray,
    lm7_T_mm: np.ndarray,
    lm7_G_mm: np.ndarray,
    scan_v_mm: np.ndarray,
    scan_lm7_mm: np.ndarray,
    *,
    reg_lam: float,
    n_outer: int = 8,
) -> dict:
    """Fit GNM identity alpha directly onto a cropped 3D GT scan in metric mm."""
    K_id = se_B_mm.shape[2]
    alpha = np.zeros(K_id, dtype=np.float64)
    stride = max(1, len(scan_v_mm) // 4000)
    sv_sub = scan_v_mm[::stride]
    eye_k = np.eye(K_id, dtype=np.float64)
    init_srt = None

    for _ in range(n_outer):
        pred_v = se_T_mm + np.einsum("vdk,k->vd", se_B_mm, alpha)
        pred_lm7 = lm7_T_mm + np.einsum("qdk,k->qd", lm7_G_mm, alpha)
        pred_tree = cKDTree(pred_v)
        _, R, t, _ = icp_align_return_srt(
            scan_v_mm, pred_v, scan_lm7_mm, pred_lm7,
            with_scale=False, n_icp=10, pred_tree=pred_tree, init_srt=init_srt,
        )
        init_srt = (1.0, R, t)
        q_sub = (sv_sub - t) @ R
        nn_d, nn_i = pred_tree.query(q_sub, k=1, workers=-1)
        thr = float(np.clip(2.5 * np.median(nn_d), 3.0, 20.0))
        keep = nn_d <= thr
        if int(keep.sum()) < 50:
            break
        vi = nn_i[keep]
        res = (q_sub[keep] - se_T_mm[vi]).reshape(-1)
        A = se_B_mm[vi].reshape(-1, K_id)
        H = A.T @ A + reg_lam * eye_k
        rhs = A.T @ res
        alpha = np.linalg.solve(H, rhs)

    pred_v = se_T_mm + np.einsum("vdk,k->vd", se_B_mm, alpha)
    pred_lm7 = lm7_T_mm + np.einsum("qdk,k->qd", lm7_G_mm, alpha)
    pred_tree = cKDTree(pred_v)
    tri_v_f32 = pred_v[se_tris].astype(np.float32)
    s2m_d, pv_aligned, lm_init_err = mod.icp_align_and_s2m(
        scan_v_mm, pred_v, se_tris, se_inc, scan_lm7_mm, pred_lm7,
        with_scale=False, n_icp=15, k_nn=2, pred_tree=pred_tree, tri_v_f32=tri_v_f32,
    )
    _, R_f, t_f, _ = icp_align_return_srt(
        scan_v_mm, pred_v, scan_lm7_mm, pred_lm7,
        with_scale=False, n_icp=15, pred_tree=pred_tree, init_srt=init_srt,
    )
    gt_lm7_canon = (scan_lm7_mm - t_f) @ R_f
    lm7_offset = pred_lm7 - gt_lm7_canon  # oracle_GNM - GT_pp in canonical GNM head frame (mm)

    vn = mod.compute_vertex_normals(pred_v, se_tris)
    _, nn_lm = pred_tree.query(pred_lm7, k=1)
    n_lm = vn[nn_lm]
    normal_comp = np.sum(lm7_offset * n_lm, axis=1)
    tang_vec = lm7_offset - normal_comp[:, None] * n_lm
    tang_norm = np.linalg.norm(tang_vec, axis=1)

    return dict(
        alpha=alpha,
        alpha_rms=float(np.sqrt(np.mean(alpha ** 2))),
        s2m_median_mm=float(np.median(s2m_d)),
        s2m_mean_mm=float(np.mean(s2m_d)),
        lm7_init_rmse_mm=lm_init_err,
        meas_mm=compute_6_meas_from_lm7(pred_lm7),
        lm7_offset_mm=lm7_offset,
        lm7_normal_mm=normal_comp,
        lm7_tang_mm=tang_norm,
    )


def summarize_track_a_compact(ta: dict) -> dict:
    ov = ta["overall"]
    bv = ta["bias_variance"]
    return dict(
        overall=dict(
            signed_bias_mm=ov["signed_bias_mm"],
            rmse_mm=ov["rmse_mm"],
            mae_mm=ov["mae_mm"],
            raw_cov90=ov["raw_cov90"],
            loso_cov90=ov["loso_cov90"],
            loso_width90_mm=ov["loso_width90_mm"],
            loso_joint6_cov90=ov["loso_joint6_cov90"],
            loso_joint6_width_mm=ov["loso_joint6_width_mm"],
        ),
        bias_variance=bv,
        per_measurement=ta["per_measurement"],
    )


def run_part_a(
    P: dict,
    glr: dict,
    warm_lins: list[dict],
    scans_dict: dict,
    subj_ids: np.ndarray,
    subj_names: np.ndarray,
    challenges: np.ndarray,
    gt_meas: np.ndarray,
    ckpt_dir: Path,
) -> dict:
    print("\n================ PART A: NoW Bias Decomposition ================", flush=True)
    se_T_mm = P["se_T"] * 1000.0
    se_B_mm = P["se_B_id"] * 1000.0
    lm7_T_mm = P["lm7_T"] * 1000.0
    lm7_G_mm = P["lm7_G"] * 1000.0
    se_tris = P["se_tris"]
    se_inc = P["se_inc_tris"]
    n_subj = len(subj_names)
    n_imgs = len(subj_ids)

    # Test 1: Template scale & pure 3D-to-3D GNM oracle fits (zero 2D images used)
    tpl_tree = cKDTree(se_T_mm)
    tpl_tri_f32 = se_T_mm[se_tris].astype(np.float32)
    s_tpl_list, tpl_rig_med_list = [], []
    oracle_res = {}
    for lam, tag in ((1.0, "oracle_3d_light"), (25.0, "oracle_3d_reg")):
        meas_arr = np.zeros((n_subj, len(mod.NOW_MEAS_NAMES)), dtype=np.float64)
        s2m_meds, s2m_means, alpha_rms, lm_errs = [], [], [], []
        offs = np.zeros((n_subj, 7, 3), dtype=np.float64)
        norms = np.zeros((n_subj, 7), dtype=np.float64)
        tangs = np.zeros((n_subj, 7), dtype=np.float64)
        t0 = time.perf_counter()
        for si, sname in enumerate(subj_names):
            sd = scans_dict[str(sname)]
            if lam == 1.0:
                s_t, _, _, _ = icp_align_return_srt(
                    sd["v"], se_T_mm, sd["lm7"], lm7_T_mm,
                    with_scale=True, n_icp=15, pred_tree=tpl_tree,
                )
                d_tr, _, _ = mod.icp_align_and_s2m(
                    sd["v"], se_T_mm, se_tris, se_inc, sd["lm7"], lm7_T_mm,
                    with_scale=False, n_icp=15, k_nn=2, pred_tree=tpl_tree, tri_v_f32=tpl_tri_f32,
                )
                s_tpl_list.append(s_t)
                tpl_rig_med_list.append(float(np.median(d_tr)))
            r = fit_3d_oracle_to_scan(
                se_T_mm, se_B_mm, se_tris, se_inc, lm7_T_mm, lm7_G_mm,
                sd["v"], sd["lm7"], reg_lam=lam, n_outer=12,
            )
            meas_arr[si] = r["meas_mm"]
            s2m_meds.append(r["s2m_median_mm"])
            s2m_means.append(r["s2m_mean_mm"])
            alpha_rms.append(r["alpha_rms"])
            lm_errs.append(r["lm7_init_rmse_mm"])
            offs[si] = r["lm7_offset_mm"]
            norms[si] = r["lm7_normal_mm"]
            tangs[si] = r["lm7_tang_mm"]
        gt_s = np.stack([scans_dict[str(sn)]["meas_mm"] for sn in subj_names])
        gap = meas_arr - gt_s
        per_lm7 = {}
        for qi, lbl in enumerate(LM7_LABELS):
            mu = offs[:, qi].mean(axis=0)
            per_lm7[lbl] = dict(
                mean_oracle_minus_gt_xyz_mm=[float(x) for x in mu],
                mean_norm_mm=float(np.linalg.norm(offs[:, qi], axis=1).mean()),
                norm_of_mean_mm=float(np.linalg.norm(mu)),
                mean_signed_normal_mm=float(norms[:, qi].mean()),
                mean_tang_mm=float(tangs[:, qi].mean()),
            )
        oracle_res[tag] = dict(
            reg_lam=lam,
            runtime_s=float(time.perf_counter() - t0),
            s2m_median_across_subj_mm=float(np.median(s2m_meds)),
            s2m_median_mean_mm=float(np.mean(s2m_meds)),
            s2m_median_max_mm=float(np.max(s2m_meds)),
            s2m_mean_avg_mm=float(np.mean(s2m_means)),
            alpha_rms_mean=float(np.mean(alpha_rms)),
            alpha_rms_max=float(np.max(alpha_rms)),
            lm7_init_rmse_p50_mm=float(np.median(lm_errs)),
            convention_gap_mean_mm={nm: float(gap[:, qi].mean()) for qi, nm in enumerate(mod.NOW_MEAS_NAMES)},
            convention_gap_sd_mm={nm: float(gap[:, qi].std()) for qi, nm in enumerate(mod.NOW_MEAS_NAMES)},
            convention_gap_overall_mean_mm=float(gap.mean()),
            convention_gap_overall_rmse_mm=float(np.sqrt(np.mean(gap ** 2))),
            per_lm7_oracle_minus_gt=per_lm7,
            _meas_arr=meas_arr,
        )
        print(
            f"  [{tag}] S2M_med={np.median(s2m_meds):.3f}mm (max {np.max(s2m_meds):.3f}) | "
            f"alpha_rms={np.mean(alpha_rms):.3f} (max {np.max(alpha_rms):.3f}) | "
            f"gap outer_eye={gap[:, 0].mean():+.2f}±{gap[:, 0].std():.2f}mm, "
            f"nose_h={gap[:, 3].mean():+.2f}±{gap[:, 3].std():.2f}mm",
            flush=True,
        )

    s_tpl_arr = np.asarray(s_tpl_list, dtype=np.float64)
    template_info = dict(
        s_template_icp_mean=float(s_tpl_arr.mean()),
        s_template_icp_median=float(np.median(s_tpl_arr)),
        s_template_icp_std=float(s_tpl_arr.std()),
        s_template_icp_p10=float(np.quantile(s_tpl_arr, 0.10)),
        s_template_icp_p90=float(np.quantile(s_tpl_arr, 0.90)),
        rigid_s2m_median_mm=float(np.median(tpl_rig_med_list)),
        template_6meas_mm={nm: float(v) for nm, v in zip(mod.NOW_MEAS_NAMES, compute_6_meas_from_lm7(lm7_T_mm))},
        gt_6meas_mean_mm={nm: float(v) for nm, v in zip(mod.NOW_MEAS_NAMES, np.stack([scans_dict[str(sn)]["meas_mm"] for sn in subj_names]).mean(axis=0))},
    )
    print(
        f"  [template vs GT] s_tpl_icp mean={s_tpl_arr.mean():.4f} med={np.median(s_tpl_arr):.4f} "
        f"std={s_tpl_arr.std():.4f} (p10={template_info['s_template_icp_p10']:.4f}, p90={template_info['s_template_icp_p90']:.4f}) | "
        f"rigid S2M_med={template_info['rigid_s2m_median_mm']:.2f}mm",
        flush=True,
    )
    for lbl, d in oracle_res["oracle_3d_reg"]["per_lm7_oracle_minus_gt"].items():
        xyz = d["mean_oracle_minus_gt_xyz_mm"]
        print(
            f"    lm7[reg25] {lbl:18s}: oracle-gt=({xyz[0]:+5.2f},{xyz[1]:+5.2f},{xyz[2]:+5.2f})mm "
            f"|mean|={d['norm_of_mean_mm']:.2f} mean|.|={d['mean_norm_mm']:.2f} "
            f"nrm={d['mean_signed_normal_mm']:+5.2f} tan={d['mean_tang_mm']:.2f}",
            flush=True,
        )

    # Test 2: Monocular s_icp & exact additive bias decomposition
    meas_oracle_light = oracle_res["oracle_3d_light"]["_meas_arr"][subj_ids]
    meas_oracle_reg = oracle_res["oracle_3d_reg"]["_meas_arr"][subj_ids]
    decomp_methods = {}
    max_identity_err = 0.0
    for mname in DIAG_METHODS:
        m_npz = ckpt_dir / f"now_method_{mname}.npz"
        md = np.load(m_npz, allow_pickle=False)
        al = md["alpha_id"].astype(np.float64)
        meas_pred = md["meas_pred_mm"].astype(np.float64)
        meas_sd = md["meas_sd_mm"].astype(np.float64)

        s_icp = np.empty(n_imgs, dtype=np.float64)
        t0 = time.perf_counter()
        for i in range(n_imgs):
            sd = scans_dict[str(subj_names[subj_ids[i]])]
            pv = se_T_mm + np.einsum("vdk,k->vd", se_B_mm, al[i])
            plm = lm7_T_mm + np.einsum("qdk,k->qd", lm7_G_mm, al[i])
            si_val, _, _, _ = icp_align_return_srt(
                sd["v"], pv, sd["lm7"], plm, with_scale=True, n_icp=15,
            )
            s_icp[i] = si_val

        subj_s_mean = np.array([s_icp[subj_ids == s].mean() for s in range(n_subj)])
        subj_s_std = np.array([s_icp[subj_ids == s].std() for s in range(n_subj)])

        def _decomp(meas_orc):
            total_b = meas_pred - gt_meas
            scale_b = meas_pred - s_icp[:, None] * meas_pred
            shape_b = s_icp[:, None] * meas_pred - meas_orc
            conv_b = meas_orc - gt_meas
            id_err = float(np.max(np.abs((scale_b + shape_b + conv_b) - total_b)))
            nonlocal max_identity_err
            max_identity_err = max(max_identity_err, id_err)
            per_m = {}
            for qi, nm in enumerate(mod.NOW_MEAS_NAMES):
                per_m[nm] = dict(
                    total_bias_mm=float(total_b[:, qi].mean()),
                    scale_bias_mm=float(scale_b[:, qi].mean()),
                    shape_glr_bias_mm=float(shape_b[:, qi].mean()),
                    convention_gap_mm=float(conv_b[:, qi].mean()),
                )
            return dict(
                identity_max_err_mm=id_err,
                overall=dict(
                    total_bias_mm=float(total_b.mean()),
                    scale_bias_mm=float(scale_b.mean()),
                    shape_glr_bias_mm=float(shape_b.mean()),
                    convention_gap_mm=float(conv_b.mean()),
                ),
                per_measurement=per_m,
            )

        d_light = _decomp(meas_oracle_light)
        d_reg = _decomp(meas_oracle_reg)
        ta_vs_orc_reg = mod.eval_track_a(meas_pred, meas_sd, meas_oracle_reg, subj_ids, challenges)
        ta_vs_orc_light = mod.eval_track_a(meas_pred, meas_sd, meas_oracle_light, subj_ids, challenges)
        ta_scaled_vs_gt = mod.eval_track_a(
            s_icp[:, None] * meas_pred, s_icp[:, None] * meas_sd, gt_meas, subj_ids, challenges
        )
        ta_scaled_vs_orc_reg = mod.eval_track_a(
            s_icp[:, None] * meas_pred, s_icp[:, None] * meas_sd, meas_oracle_reg, subj_ids, challenges
        )
        decomp_methods[mname] = dict(
            runtime_s=float(time.perf_counter() - t0),
            s_icp=dict(
                mean=float(s_icp.mean()),
                median=float(np.median(s_icp)),
                std=float(s_icp.std()),
                p10=float(np.quantile(s_icp, 0.10)),
                p90=float(np.quantile(s_icp, 0.90)),
                subj_mean_min=float(subj_s_mean.min()),
                subj_mean_max=float(subj_s_mean.max()),
                subj_mean_std=float(subj_s_mean.std()),
                within_subj_std_mean=float(subj_s_std.mean()),
            ),
            decomp_vs_oracle_reg=d_reg,
            decomp_vs_oracle_light=d_light,
            eval_vs_oracle_reg=summarize_track_a_compact(ta_vs_orc_reg),
            eval_vs_oracle_light=summarize_track_a_compact(ta_vs_orc_light),
            eval_scaled_vs_gt=summarize_track_a_compact(ta_scaled_vs_gt),
            eval_scaled_vs_oracle_reg=summarize_track_a_compact(ta_scaled_vs_orc_reg),
        )
        oe = d_reg["per_measurement"]["outer_eye_dist"]
        nh = d_reg["per_measurement"]["nose_height"]
        print(
            f"  [decomp/reg25 {mname:13s}] s_icp={s_icp.mean():.4f}±{s_icp.std():.4f} "
            f"| outer_eye: tot={oe['total_bias_mm']:+.2f} = scale({oe['scale_bias_mm']:+.2f}) + shape({oe['shape_glr_bias_mm']:+.2f}) + conv({oe['convention_gap_mm']:+.2f}) "
            f"| nose_h: tot={nh['total_bias_mm']:+.2f} = scale({nh['scale_bias_mm']:+.2f}) + shape({nh['shape_glr_bias_mm']:+.2f}) + conv({nh['convention_gap_mm']:+.2f})",
            flush=True,
        )
        print(
            f"    vs oracle_reg25: RMSE={ta_vs_orc_reg['overall']['rmse_mm']:.2f} raw90={ta_vs_orc_reg['overall']['raw_cov90']:.3f} bias%={100*ta_vs_orc_reg['bias_variance']['bias_share']:.1f}% | "
            f"scaled vs GT: RMSE={ta_scaled_vs_gt['overall']['rmse_mm']:.2f} raw90={ta_scaled_vs_gt['overall']['raw_cov90']:.3f} bias%={100*ta_scaled_vs_gt['bias_variance']['bias_share']:.1f}% | "
            f"scaled vs orc25: RMSE={ta_scaled_vs_orc_reg['overall']['rmse_mm']:.2f} raw90={ta_scaled_vs_orc_reg['overall']['raw_cov90']:.3f} bias%={100*ta_scaled_vs_orc_reg['bias_variance']['bias_share']:.1f}%",
            flush=True,
        )

    # Test 3: 2D GLR reprojection residual check near the 7 NoW landmarks
    T_act = P["T"] * 1000.0
    nn_idx = np.empty(7, dtype=np.int64)
    nn_dist_mm = np.empty(7, dtype=np.float64)
    for q in range(7):
        ds = np.linalg.norm(T_act - lm7_T_mm[q], axis=1)
        j = int(np.argmin(ds))
        nn_idx[q] = j
        nn_dist_mm[q] = float(ds[j])

    preds_7 = np.zeros((n_imgs, 7, 2), dtype=np.float64)
    obs_7 = np.zeros((n_imgs, 7, 2), dtype=np.float64)
    for i, lin in enumerate(warm_lins):
        X = P["Tc"] + (P["B_flat"] @ lin["c"]).reshape(P["L"], 3)
        pr, _, _ = mod.project_pts(X, lin["R"], lin["t"], float(np.exp(lin["lf"])))
        preds_7[i] = pr[nn_idx]
        obs_7[i] = lin["y"][nn_idx]
    res7 = preds_7 - obs_7  # (N, 7, 2), pred - observed GLR (px in 448x448 ROI)
    per_lm_2d = {}
    for q, lbl in enumerate(LM7_LABELS):
        rq = res7[:, q]
        per_lm_2d[lbl] = dict(
            active_idx=int(nn_idx[q]),
            dist_to_lm7_mm=float(nn_dist_mm[q]),
            mean_pred_minus_y_px=[float(rq[:, 0].mean()), float(rq[:, 1].mean())],
            rmse_px=float(np.sqrt(np.mean(rq ** 2))),
            median_norm_px=float(np.median(np.linalg.norm(rq, axis=1))),
        )
    per_pair_2d = {}
    for qi, ((a, b), nm) in enumerate(zip(LM7_PAIR_DEFS, mod.NOW_MEAS_NAMES)):
        pa_pr = 0.5 * (preds_7[:, 1] + preds_7[:, 2]) if a == "mid_eye" else preds_7[:, a]
        pa_ob = 0.5 * (obs_7[:, 1] + obs_7[:, 2]) if a == "mid_eye" else obs_7[:, a]
        d_pr = np.linalg.norm(pa_pr - preds_7[:, b], axis=1)
        d_ob = np.linalg.norm(pa_ob - obs_7[:, b], axis=1)
        diff = d_pr - d_ob
        pct = diff / np.maximum(d_ob, 1.0) * 100.0
        per_pair_2d[nm] = dict(
            obs_dist_mean_px=float(d_ob.mean()),
            mean_pred_minus_obs_px=float(diff.mean()),
            rmse_px=float(np.sqrt(np.mean(diff ** 2))),
            mean_pct_diff=float(pct.mean()),
        )
    print("  [2D reproj check at nearest active 713 lm to lm7_T (448x448 ROI)]:", flush=True)
    for nm, pv in per_pair_2d.items():
        print(
            f"    {nm:15s}: obs_mean={pv['obs_dist_mean_px']:6.1f}px  pred-obs={pv['mean_pred_minus_obs_px']:+5.2f}px "
            f"({pv['mean_pct_diff']:+5.2f}%)  rmse={pv['rmse_px']:.2f}px",
            flush=True,
        )

    # Strip internal numpy arrays before JSON output
    for tag in list(oracle_res.keys()):
        oracle_res[tag].pop("_meas_arr", None)

    return dict(
        template_vs_gt=template_info,
        oracle_fits=oracle_res,
        max_identity_err_mm=max_identity_err,
        methods=decomp_methods,
        reproj_2d_check=dict(per_landmark=per_lm_2d, per_pair=per_pair_2d),
    )


# ----------------------------------------------------------------------------- Part B: Multi-start 7-region EB
def build_eb_lins_from_warm(P: dict, warm_lins: list[dict], pick_indices: list[int], f_init: float = 1300.0) -> list[dict]:
    """Reconstruct exact MAP linearizations (r_lin, APAt) directly from now_warm_fits.npz."""
    lf0 = float(np.log(f_init))
    out = []
    for idx in pick_indices:
        lin = warm_lins[idx]
        R, t, lf, c = lin["R"], lin["t"], float(lin["lf"]), lin["c"]
        y, sig = lin["y"], lin["sig"]
        pred, J = mod.fwd_and_jac(P, R, t, lf, c)
        resid = y - pred
        dth = np.concatenate([np.zeros(6), [lf - lf0], c])
        out.append(dict(
            idx=int(idx),
            hm_rmse=float(lin["hm_rmse"]),
            sig=sig,
            r_lin=resid.reshape(-1) + J @ dth,
            APAt=(J * P["inv_prior_ml"][None, :]) @ J.T,
        ))
    return out


def fit_eb_with_fun(
    P: dict,
    lins: list[dict],
    *,
    per_region: bool,
    with_corr: bool,
    init_s=None,
    init_corr=None,
    maxiter: int = 100,
    label: str = "eb",
) -> dict:
    """Exact same CPU LAPACK regularized marginal NLL objective & gradient as colab_now_3d_audit.py, returning fun."""
    n_s = len(mod.REGION_NAMES) if per_region else 1
    D, m = P["Dist"], P["L"]
    reg_of = P["reg_of7"] if per_region else np.zeros(m, dtype=np.int32)
    x0 = np.zeros(n_s + (2 if with_corr else 0))
    if init_s is not None:
        arr_s = np.asarray(init_s, dtype=np.float64)
        x0[:n_s] = np.log(np.clip(arr_s[:n_s] if per_region else np.array([arr_s[0]]), 0.12, 9.0))
    bounds = [(np.log(0.1), np.log(10.0))] * n_s
    if with_corr:
        r0, e0 = init_corr if init_corr is not None else (0.45, 0.009)
        r0 = float(np.clip(r0, 0.02, 0.98))
        x0[n_s] = np.log(r0 / (1.0 - r0))
        x0[n_s + 1] = np.log(np.clip(e0, 0.0025, 0.07))
        bounds += [(-6.0, 6.0), (np.log(0.002), np.log(0.08))]

    eval_count = 0
    t0 = time.perf_counter()

    def eval_obj(th):
        nonlocal eval_count
        log_s = th[:n_s]
        s_reg = np.exp(log_s)
        if with_corr:
            rho = float(1.0 / (1.0 + np.exp(-np.clip(th[n_s], -12.0, 12.0))))
            ell = float(np.exp(th[n_s + 1]))
            Kmat = mod.se_kernel(D, ell)
            Cmat = (1.0 - rho) * np.eye(m) + rho * Kmat
            dK_dl = Kmat * (D / ell) ** 2
        else:
            rho, ell = 0.0, 0.01
        total, grad = 0.0, np.zeros_like(th)
        for lin in lins:
            sv = lin["sig"] * s_reg[reg_of]
            Sp = (sv[:, None] * Cmat * sv[None, :]) if with_corr else np.diag(sv ** 2)
            M = lin["APAt"].copy()
            M[0::2, 0::2] += Sp
            M[1::2, 1::2] += Sp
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
                osv = sv[:, None] * sv[None, :]
                grad[n_s] += float(np.sum(Gp * osv * (Kmat - np.eye(m)))) * rho * (1.0 - rho)
                grad[n_s + 1] += float(np.sum(Gp * osv * (rho * dK_dl)))
            else:
                gs = 2.0 * np.diag(Gp) * (sv ** 2)
                if per_region:
                    np.add.at(grad[:n_s], reg_of, gs)
                else:
                    grad[0] += float(gs.sum())
        grad[:n_s] += 2e-2 * log_s
        fval = total + 1e-2 * float(np.sum(log_s ** 2))
        eval_count += 1
        if eval_count == 1 or eval_count % 10 == 0:
            print(
                f"    [{label}] nfev={eval_count:3d} fun={fval:10.2f} "
                f"rho={rho:.3f} ell={ell*100:.2f}cm ({time.perf_counter()-t0:.1f}s)",
                flush=True,
            )
        return fval, grad

    res = optimize.minimize(
        eval_obj, x0, method="L-BFGS-B", jac=True, bounds=bounds,
        options=dict(maxiter=maxiter, ftol=1e-5),
    )
    th = res.x
    s_reg = np.exp(th[:n_s]) if per_region else np.repeat(np.exp(th[0]), len(mod.REGION_NAMES))
    rho = float(1.0 / (1.0 + np.exp(-th[n_s]))) if with_corr else 0.0
    ell = float(np.exp(th[n_s + 1])) if with_corr else 0.0
    bound_hits = []
    for k, (lo, hi) in enumerate(bounds):
        if abs(th[k] - lo) < 1e-3:
            bound_hits.append(f"p{k}_lo")
        elif abs(th[k] - hi) < 1e-3:
            bound_hits.append(f"p{k}_hi")
    return dict(
        label=label,
        fun=float(res.fun),
        s_reg=[float(x) for x in s_reg],
        rho=rho,
        ell=ell,
        ell_cm=ell * 100.0,
        nfev=int(res.nfev),
        success=bool(res.success),
        message=str(res.message),
        bound_hits=bound_hits,
        runtime_s=float(time.perf_counter() - t0),
    )


def eval_point_fun_only(P: dict, lins: list[dict], par: dict) -> float:
    """Evaluate exact marginal NLL (with L2 log_s prior) at a given parameter dict."""
    s_reg = np.asarray(par["s_reg"], dtype=np.float64)
    log_s = np.log(s_reg)
    rho = float(par["rho"])
    ell = float(par["ell"])
    m, D = P["L"], P["Dist"]
    reg_of = P["reg_of7"]
    Cmat = ((1.0 - rho) * np.eye(m) + rho * mod.se_kernel(D, ell)) if rho > 1e-8 else None
    total = 0.0
    for lin in lins:
        sv = lin["sig"] * s_reg[reg_of]
        Sp = (sv[:, None] * Cmat * sv[None, :]) if Cmat is not None else np.diag(sv ** 2)
        M = lin["APAt"].copy()
        M[0::2, 0::2] += Sp
        M[1::2, 1::2] += Sp
        M[np.diag_indices_from(M)] += 1e-6
        cf, info = lapack.dpotrf(M, lower=1, overwrite_a=0)
        if info != 0:
            return 1e18
        rv = lin["r_lin"]
        alpha, info = lapack.dpotrs(cf, rv, lower=1)
        if info != 0:
            return 1e18
        total += 0.5 * (2.0 * float(np.log(np.diag(cf)).sum()) + float(rv @ alpha))
    return float(total + 1e-2 * float(np.sum(log_s ** 2)))


def run_part_b(
    P: dict,
    warm_lins: list[dict],
    scans_dict: dict,
    subj_ids: np.ndarray,
    subj_names: np.ndarray,
    challenges: np.ndarray,
    gt_meas: np.ndarray,
    now_eb_cached: dict,
    ffhq_eb: dict | None,
    ckpt_dir: Path,
    n_eb: int = 35,
) -> dict:
    print("\n================ PART B: Multi-Start 7-Region NoW EB ================", flush=True)
    n_imgs = len(warm_lins)
    step_eb = max(1, n_imgs // n_eb)
    pick_eb = list(range(0, n_imgs, step_eb))[:n_eb]
    ms_path = ckpt_dir / "now_eb_multistart.json"
    saved = mod.load_json_if_exists(ms_path, {})

    t0 = time.perf_counter()
    lins_all = build_eb_lins_from_warm(P, warm_lins, pick_eb)
    conv = [x for x in lins_all if x["hm_rmse"] < 2.5]
    if len(conv) < 8:
        conv = sorted(lins_all, key=lambda x: x["hm_rmse"])[:min(len(lins_all), 20)]
    print(f"  [EB lins] reconstructed {len(conv)}/{len(lins_all)} converged linearizations in {time.perf_counter()-t0:.1f}s", flush=True)

    if "cached_eval_funs" not in saved:
        cached_funs = {}
        for k in ("eb_temp", "eb_reg_diag", "eb_global", "eb_reg"):
            if k in now_eb_cached:
                cached_funs[k] = eval_point_fun_only(P, conv, now_eb_cached[k])
        saved["cached_eval_funs"] = cached_funs
        saved["pick_eb"] = pick_eb
        saved["n_converged"] = len(conv)
        mod.atomic_write_json(ms_path, saved)
        print(f"  [cached exact NLL] { {k: round(v, 2) for k, v in cached_funs.items()} }", flush=True)

    if "eb_global_refit" not in saved:
        r_g = fit_eb_with_fun(
            P, conv, per_region=False, with_corr=True,
            init_s=now_eb_cached["eb_temp"]["s_reg"], maxiter=50, label="eb_global_refit",
        )
        r_g["s"] = r_g["s_reg"][0]
        saved["eb_global_refit"] = r_g
        mod.atomic_write_json(ms_path, saved)
        print(
            f"  [eb_global_refit] fun={r_g['fun']:.2f} s={r_g['s']:.3f} rho={r_g['rho']:.3f} "
            f"ell={r_g['ell_cm']:.2f}cm ok={r_g['success']}",
            flush=True,
        )

    eb_g = saved["eb_global_refit"]
    starts = [
        ("from_global", [eb_g["s"]] * len(mod.REGION_NAMES), (eb_g["rho"], eb_g["ell"])),
        ("balanced", [1.0] * len(mod.REGION_NAMES), (0.80, 0.03)),
        ("from_reg_diag", now_eb_cached["eb_reg_diag"]["s_reg"], (eb_g["rho"], eb_g["ell"])),
    ]
    saved.setdefault("eb_reg_starts", {})
    for sname, s0, c0 in starts:
        if sname not in saved["eb_reg_starts"]:
            r = fit_eb_with_fun(
                P, conv, per_region=True, with_corr=True,
                init_s=s0, init_corr=c0, maxiter=100, label=f"eb_reg:{sname}",
            )
            saved["eb_reg_starts"][sname] = r
            mod.atomic_write_json(ms_path, saved)
            print(
                f"  [eb_reg:{sname:13s}] fun={r['fun']:.2f} rho={r['rho']:.3f} ell={r['ell_cm']:.2f}cm "
                f"ok={r['success']} nfev={r['nfev']} s_r={[round(x, 2) for x in r['s_reg']]}",
                flush=True,
            )

    best_name, best_reg = min(saved["eb_reg_starts"].items(), key=lambda kv: kv[1]["fun"])
    saved["best_eb_reg_start"] = best_name
    saved["best_eb_reg"] = best_reg
    mod.atomic_write_json(ms_path, saved)
    print(
        f"  [best eb_reg] {best_name}: fun={best_reg['fun']:.2f} (vs eb_global {eb_g['fun']:.2f}, "
        f"cached eb_reg {saved['cached_eval_funs'].get('eb_reg', float('nan')):.2f})",
        flush=True,
    )

    # Note: eb_global uses 1 shared s (regularization 1e-2 * (log s)^2), while eb_reg uses 7 (sum_r 1e-2 * (log s_r)^2).
    # For fair comparison of the pure data term, note that difference explicitly.
    eval_specs = [
        ("gls_eb_now_global", dict(kind="gls", par=eb_g, n_gn=3)),
        ("gls_eb_now_reg_ms", dict(kind="gls", par=best_reg, n_gn=3)),
        ("sandwich_eb_now_ms", dict(kind="sandwich", par=best_reg, n_gn=0)),
    ]
    eval_results = {}
    naive_ev_path = ckpt_dir / "now_naive_hm_ev.npz"
    naive_eval_json = ckpt_dir / "now_3d_eval_naive.json"
    naive_npz = ckpt_dir / "now_method_naive.npz"
    for mname, spec in eval_specs:
        ej = ckpt_dir / f"now_3d_eval_{mname}.json"
        if ej.exists():
            m_res = json.loads(ej.read_text(encoding="utf-8"))
            eval_results[mname] = m_res
            print(f"  [cache eval] {mname}", flush=True)
            continue

        m_npz = ckpt_dir / f"now_method_{mname}.npz"
        if m_npz.exists():
            md = np.load(m_npz, allow_pickle=False)
            al = md["alpha_id"].astype(np.float64)
            meas_pred = md["meas_pred_mm"].astype(np.float64)
            meas_sd = md["meas_sd_mm"].astype(np.float64)
            sd_iso = md["vtx_sd_iso_mm"]
            sd_norm = md["vtx_sd_norm_mm"]
            print(f"  [cache fit] {mname}", flush=True)
        else:
            t0 = time.perf_counter()
            al, Covs = mod.solve_batch_torch(P, warm_lins, spec, batch_size=16, device=None)
            v = P["mc"][None] + np.einsum("qdk,nk->nqd", P["mG"], al)
            meas_pred = np.linalg.norm(v, axis=-1) * 1000.0
            u = v / np.linalg.norm(v, axis=-1, keepdims=True)
            g = np.einsum("nqd,qdk->nqk", u, P["mG"])
            meas_sd = np.sqrt(np.maximum(np.einsum("nqk,nkl,nql->nq", g, Covs, g), 1e-12)) * 1000.0
            sd_iso, sd_norm = mod.compute_hm_vertex_sds(P, al, Covs, device=None)
            mod.atomic_savez(
                m_npz,
                alpha_id=al.astype(np.float32),
                diag_cov_id=np.diagonal(Covs, axis1=-2, axis2=-1).astype(np.float32),
                meas_pred_mm=meas_pred.astype(np.float32),
                meas_sd_mm=meas_sd.astype(np.float32),
                vtx_sd_iso_mm=sd_iso,
                vtx_sd_norm_mm=sd_norm,
            )
            print(f"  [fit] {mname:20s} done in {time.perf_counter()-t0:.1f}s", flush=True)

        track_a = mod.eval_track_a(meas_pred, meas_sd, gt_meas, subj_ids, challenges)
        reuse_geom = None
        if mname == "sandwich_eb_now_ms" and naive_eval_json.exists() and naive_npz.exists():
            naive_al = np.load(naive_npz, allow_pickle=False)["alpha_id"]
            if np.allclose(al, naive_al, atol=1e-4):
                naive_tb = json.loads(naive_eval_json.read_text(encoding="utf-8"))["track_b"]
                if naive_ev_path.exists():
                    ev_mat = np.load(naive_ev_path, allow_pickle=False)["ev_mat"]
                else:
                    ev_mat = mod.compute_naive_hm_ev(P, naive_al, scans_dict, subj_ids, subj_names, device=None)
                    mod.atomic_savez(naive_ev_path, ev_mat=ev_mat)
                reuse_geom = (naive_tb, ev_mat)
                print(f"    [reuse geom] {mname} reusing naive Track B & hm_ev (<1s)", flush=True)
        track_b, track_c = mod.eval_3d_tracks_bc(
            P, al, sd_iso, sd_norm, scans_dict, subj_ids, subj_names, challenges,
            device=None, reuse_geom=reuse_geom,
        )
        m_res = dict(track_a=track_a, track_b=track_b, track_c=track_c)
        mod.atomic_write_json(ej, m_res)
        eval_results[mname] = m_res
        a0 = track_a["overall"]
        print(
            f"  [Eval {mname:20s}] bias={a0['signed_bias_mm']:+.2f} RMSE={a0['rmse_mm']:.2f} "
            f"raw90={a0['raw_cov90']:.3f} LOSO={a0['loso_cov90']:.3f} w={a0['loso_width90_mm']:.2f} "
            f"S2M_m={track_b['metrical']['median_mm']:.2f}mm Sp_n={track_c['spearman_norm_med']:+.2f}",
            flush=True,
        )

    # Also compute exact NLL of FFHQ eb_global / eb_reg on the 35 NoW linearizations for reference
    if ffhq_eb is not None:
        saved["ffhq_transfer_eval_funs_on_now35"] = {
            k: eval_point_fun_only(P, conv, ffhq_eb[k])
            for k in ("eb_global", "eb_reg") if k in ffhq_eb
        }
        mod.atomic_write_json(ms_path, saved)

    return dict(multistart=saved, methods=eval_results)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw-dir", default="/content/drive/MyDrive/gnm-uq/raw_now")
    ap.add_argument("--cache-dir", default="/content/drive/MyDrive/gnm-uq/cache")
    ap.add_argument("--ckpt-dir", default="/content/drive/MyDrive/gnm-uq/checkpoints/now_3d_audit")
    ap.add_argument("--workdir", default="/content/work_now")
    ap.add_argument("--model-dir", default="/content/models")
    ap.add_argument("--device", choices=["cpu"], default="cpu")
    ap.add_argument("--n-eb", type=int, default=35)
    ap.add_argument("--skip-part-b", action="store_true")
    args = ap.parse_args()

    raw_dir, cache_dir = Path(args.raw_dir), Path(args.cache_dir)
    ckpt_dir, workdir, model_dir = Path(args.ckpt_dir), Path(args.workdir), Path(args.model_dir)
    for p in (cache_dir, ckpt_dir, workdir, model_dir):
        p.mkdir(parents=True, exist_ok=True)

    _, rels, ver = mod.prepare_now_val_data(raw_dir, cache_dir, workdir)
    gnm_path = mod.download_file(mod.URLS["gnm_head"], model_dir / "gnm_head_v4.npz", "GNM Head v4")
    sp_path = mod.download_file(mod.URLS["sparse_68"], model_dir / "head_sparse_68.txt", "sparse_68")

    glr = dict(np.load(ckpt_dir / "now_glr_vit_large.npz", allow_pickle=False))
    w = np.load(ckpt_dir / "now_warm_fits.npz", allow_pickle=False)
    warm_lins = [
        dict(R=w["R"][i], t=w["t"][i], lf=float(w["lf"][i]), c=w["c"][i],
             sig=w["sig"][i], y=w["y"][i], hm_rmse=float(w["hm_rmse"][i]))
        for i in range(len(w["lf"]))
    ]
    summary0 = json.loads((ckpt_dir / "now_3d_audit_summary.json").read_text(encoding="utf-8"))

    P = mod.load_problem_no_eye(gnm_path, sp_path, glr["landmark_indices"])
    subj_ids = glr["subject_ids"]
    subj_names = glr["subjects"]
    challenges = glr["challenges"]
    n_imgs = len(rels)

    scans_dict = {}
    eye_dists = []
    for sname in subj_names:
        s = str(sname)
        lm7 = mod.load_pp_landmarks(Path(ver["lmk_by_subj"][s]))
        v, f = mod.load_obj_mesh(Path(ver["scan_by_subj"][s]))
        eye_dists.append(float(np.linalg.norm(lm7[0] - lm7[3])))
        scans_dict[s] = dict(v_raw=v, f_raw=f, lm7=lm7)
    scale_scan = 1000.0 if float(np.median(eye_dists)) < 1.0 else 1.0
    gt_meas = np.zeros((n_imgs, len(mod.NOW_MEAS_NAMES)), dtype=np.float64)
    for s, sd in scans_dict.items():
        sd["lm7"] = sd["lm7"] * scale_scan
        sd["v"], sd["f"] = mod.crop_now_scan(sd["v_raw"] * scale_scan, sd["f_raw"], sd["lm7"])
        del sd["v_raw"], sd["f_raw"]
        sd["meas_mm"] = compute_6_meas_from_lm7(sd["lm7"])
    for i in range(n_imgs):
        gt_meas[i] = scans_dict[str(subj_names[subj_ids[i]])]["meas_mm"]

    part_a = run_part_a(P, glr, warm_lins, scans_dict, subj_ids, subj_names, challenges, gt_meas, ckpt_dir)
    part_b = None
    if not args.skip_part_b:
        part_b = run_part_b(
            P, warm_lins, scans_dict, subj_ids, subj_names, challenges, gt_meas,
            summary0["now_in_domain_eb"], summary0.get("ffhq_eb"), ckpt_dir, n_eb=args.n_eb,
        )

    out = dict(
        gnm_commit=mod.GNM_COMMIT,
        glr_preset="vit_large",
        n_images=n_imgs,
        n_subjects=len(subj_names),
        n_landmarks=P["L"],
        part_a=part_a,
        part_b=part_b,
    )
    out_path = ckpt_dir / "now_diag_and_ebfix.json"
    mod.atomic_write_json(out_path, out)
    print(f"\nwrote {out_path} ({out_path.stat().st_size} bytes)", flush=True)


if __name__ == "__main__":
    main()
