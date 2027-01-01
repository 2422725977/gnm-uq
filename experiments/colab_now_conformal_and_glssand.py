"""Zero-leakage LOSO conformal ablations & GLS-Sandwich covariance ablations on NoW (Batch 1).

Uses existing Colab Drive checkpoints (no GLR rerun, no new packages, does not modify
results/now_3d_audit_summary.json or results/now_diag_and_ebfix.json):

Part 1 — Strictly zero-leakage LOSO conformal ablations (gt_meas & oracle_reg25):
  Evaluates all 12 saved NoW methods across 8 LOSO conformal variants (nominal 0.90):
    1. sym_norm               : |y - yhat| / sd, pooled image quantile ceil(0.90*(n_tr+1))/n_tr
    2. sym_abs                : |y - yhat|, pooled image quantile
    3. shift_sym_norm_loo     : LOO-in-fold subject-equal-weighted shift b_hat, symmetric |e - b|/sd
    4. shift_sym_abs_loo      : LOO-in-fold subject-equal-weighted shift b_hat, symmetric |e - b|
    5. asym_norm              : two-sided z = (y - yhat)/sd at tail level ceil(0.95*(n_tr+1))/n_tr
    6. asym_abs               : two-sided e = (y - yhat) at tail level ceil(0.95*(n_tr+1))/n_tr
    7. sym_norm_subj_wt       : subject-equal-weighted |y - yhat|/sd at clustered level ceil(0.90*20)/19=18/19
    8. shift_sym_norm_subj_wt : LOO-in-fold debiased + subject-equal-weighted at level 18/19
  (Note: with S_tr=19 training subjects, clustered two-sided tail ceil(0.95*20)/19 = 19/19 = 1.0,
   so subject-weighted two-sided conformal collapses to max/min; only symmetric 18/19 is reported.)

Part 2 — Quasi-GLS & GLS-Sandwich covariance ablations at the gls_eb_global point estimate:
  Re-runs exact 3 Gauss-Newton steps for gls_eb_global (FFHQ eb_global) from now_warm_fits.npz,
  checks parity vs cached now_method_gls_eb_global.npz and runtime sandwich identity, then evaluates:
    1. gls_eb_global          : working inverse Hessian H_inv (reference)
    2. gls_global_qdisp       : phi_median * H_inv (generalized dispersion from 35 unlabeled imgs)
    3. gls_global_sand_ffhq_reg: cross-model sandwich (working FFHQ eb_global, meat FFHQ eb_reg)
    4. gls_global_sand_emp_lw : unlabeled empirical-residual Ledoit-Wolf sandwich (35 imgs = 70 vecs)
    5. gls_global_sand_diag_s : diagonal meat diag((s_global * sig)^2) nugget sensitivity check

Usage on Colab (after Drive is mounted):
  python3 -u /content/colab_now_conformal_and_glssand.py --device cpu
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import sys
import time

import numpy as np
from scipy import stats
from scipy.linalg import lapack
from scipy.spatial import cKDTree

sys.path.insert(0, str(Path(__file__).resolve().parent))
import colab_now_3d_audit as mod
import colab_now_diag_and_ebfix as diag

ALL_SAVED_METHODS = (
    "naive", "gnm_style", "temp_ml", "reg_diag_eb",
    "gls_eb_global", "gls_eb_reg", "sandwich_eb",
    "gls_eb_now_reg", "sandwich_eb_now",
    "gls_eb_now_global", "gls_eb_now_reg_ms", "sandwich_eb_now_ms",
)
KEY_COMPACT_METHODS = (
    "naive", "gnm_style", "reg_diag_eb", "gls_eb_global", "gls_eb_reg",
    "sandwich_eb", "gls_eb_now_global", "gls_eb_now_reg_ms", "sandwich_eb_now_ms",
)
CONFORMAL_VARIANTS = (
    "sym_norm", "sym_abs",
    "shift_sym_norm_loo", "shift_sym_abs_loo",
    "asym_norm", "asym_abs",
    "sym_norm_subj_wt", "shift_sym_norm_subj_wt",
)
GLS_SAND_METHODS = (
    "gls_eb_global",
    "gls_global_qdisp",
    "gls_global_sand_ffhq_reg",
    "gls_global_sand_emp_lw",
    "gls_global_sand_diag_s",
)


# ----------------------------------------------------------------------------- helpers
def weighted_quantile_1d(vals: np.ndarray, weights: np.ndarray, q: float) -> float:
    """Right-continuous weighted quantile matching conformal ceiling convention."""
    order = np.argsort(vals, kind="mergesort")
    v = vals[order]
    w = weights[order]
    w_sum = float(w.sum())
    if w_sum <= 0.0:
        return float(np.max(v))
    cdf = np.cumsum(w) / w_sum
    idx = int(np.searchsorted(cdf, q, side="left"))
    idx = min(max(idx, 0), len(v) - 1)
    return float(v[idx])


def weighted_quantile_2d(vals: np.ndarray, weights: np.ndarray, q: float) -> np.ndarray:
    return np.array([weighted_quantile_1d(vals[:, j], weights, q) for j in range(vals.shape[1])], dtype=np.float64)


def subject_equal_weights(subj_ids_sub: np.ndarray) -> np.ndarray:
    uniq, inv, cnt = np.unique(subj_ids_sub, return_inverse=True, return_counts=True)
    return 1.0 / (len(uniq) * cnt[inv].astype(np.float64))


def ledoit_wolf_corr_from_rows(Z: np.ndarray) -> dict:
    """Closed-form Ledoit-Wolf shrinkage of sample covariance toward (tr(S)/p) * I_p.

    Z has shape (n_samples, p_features), treated as mean-zero standardized residuals.
    Returns dict containing PSD covariance matrix C_lw and diagnostic scalars.
    """
    n, p = Z.shape
    Z = np.asarray(Z, dtype=np.float64)
    S = (Z.T @ Z) / float(n)
    mu = float(np.trace(S) / p)
    delta2 = float(np.sum((S - mu * np.eye(p)) ** 2) / p)
    if delta2 <= 1e-18:
        shrink = 1.0
    else:
        row_n2 = np.sum(Z * Z, axis=1)
        # sum_i ||z_i z_i^T - S||_F^2 / (n^2 * p) = (sum_i ||z_i||^4 - n ||S||_F^2) / (n^2 * p)
        s_f2 = float(np.sum(S * S))
        b2_bar = float(np.sum(row_n2 * row_n2) - n * s_f2) / (float(n * n) * p)
        b2 = min(max(b2_bar, 0.0), delta2)
        shrink = b2 / delta2
    C_lw = (1.0 - shrink) * S + shrink * mu * np.eye(p)
    C_lw = 0.5 * (C_lw + C_lw.T)
    eigs = np.linalg.eigvalsh(C_lw)
    offdiag_mask = ~np.eye(p, dtype=bool)
    return dict(
        C_lw=C_lw,
        n_samples=int(n),
        p_features=int(p),
        shrinkage=float(shrink),
        mu_target=mu,
        diag_mean=float(np.mean(np.diag(C_lw))),
        offdiag_abs_mean=float(np.mean(np.abs(C_lw[offdiag_mask]))),
        eig_min=float(eigs[0]),
        eig_max=float(eigs[-1]),
    )


def verify_sandwich_identity(J: np.ndarray, Sinv: np.ndarray, prior: np.ndarray) -> float:
    """Verify H_inv @ (J^T S_W^{-1} S_W S_W^{-1} J + P) @ H_inv == H_inv."""
    JW = np.empty_like(J)
    JW[0::2] = Sinv @ J[0::2]
    JW[1::2] = Sinv @ J[1::2]
    H = J.T @ JW + np.diag(prior)
    H_inv = np.linalg.inv(H)
    # Using exact S_W^{-1} S_W S_W^{-1} = S_W^{-1}: check algebraic sandwich via S_W explicitly
    cf, info = lapack.dpotrf(Sinv, lower=1, overwrite_a=0)
    if info != 0:
        raise RuntimeError("Sinv not SPD")
    inv_l, _ = lapack.dpotri(cf, lower=1, overwrite_c=1)
    S_W = np.tril(inv_l) + np.tril(inv_l, -1).T
    Je = JW[0::2].T
    Jo = JW[1::2].T
    meat = Je @ (S_W @ Je.T) + Jo @ (S_W @ Jo.T) + np.diag(prior)
    sand = H_inv @ meat @ H_inv
    return float(np.max(np.abs(sand - H_inv)))


# ----------------------------------------------------------------------------- Part 1: Conformal suite
def run_conformal_variant(
    meas_pred: np.ndarray,
    meas_sd: np.ndarray,
    target: np.ndarray,
    subj_ids: np.ndarray,
    challenges: np.ndarray,
    variant: str,
    *,
    alpha: float = 0.10,
) -> dict:
    """Strictly zero-leakage 20-fold LOSO conformal evaluation."""
    N, Q = meas_pred.shape
    err = target - meas_pred  # y - yhat (positive => target larger than pred)
    sd = np.maximum(meas_sd, 1e-6)
    uniq_s = np.unique(subj_ids)

    lo = np.zeros((N, Q), dtype=np.float64)
    hi = np.zeros((N, Q), dtype=np.float64)
    j6_cov = np.zeros(N, dtype=bool)
    j6_w = np.zeros((N, Q), dtype=np.float64)
    shifts_log = []

    for s in uniq_s:
        tr = subj_ids != s
        te = subj_ids == s
        s_tr_ids = subj_ids[tr]
        uniq_tr = np.unique(s_tr_ids)
        n_tr = int(tr.sum())
        n_str = len(uniq_tr)

        lvl_sym = min(1.0, math.ceil((1.0 - alpha) * (n_tr + 1)) / max(n_tr, 1))
        lvl_tail = min(1.0, math.ceil((1.0 - 0.5 * alpha) * (n_tr + 1)) / max(n_tr, 1))
        lvl_subj = min(1.0, math.ceil((1.0 - alpha) * (n_str + 1)) / max(n_str, 1))

        e_tr = err[tr]
        sd_tr = sd[tr]
        sd_te = sd[te]
        p_te = meas_pred[te]
        wt_tr = subject_equal_weights(s_tr_ids)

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
            # Strictly LOO-in-fold debiased residual scoring (zero test leakage)
            e_loo = np.empty_like(e_tr)
            for k in uniq_tr:
                mk_in = s_tr_ids != k
                mk_out = s_tr_ids == k
                wt_in = subject_equal_weights(s_tr_ids[mk_in])
                b_k = (wt_in[:, None] * e_tr[mk_in]).sum(axis=0)
                e_loo[mk_out] = e_tr[mk_out] - b_k[None, :]
            b_full = (wt_tr[:, None] * e_tr).sum(axis=0)
            shifts_log.append(b_full)

            use_norm = variant != "shift_sym_abs_loo"
            sc = (np.abs(e_loo) / sd_tr) if use_norm else np.abs(e_loo)
            if variant == "shift_sym_norm_subj_wt":
                q = weighted_quantile_2d(sc, wt_tr, lvl_subj)
                qj = weighted_quantile_1d(sc.max(axis=1), wt_tr, lvl_subj)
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
            # Joint-6 asymmetric: symmetric-tail union level over 6 coords (Bonferroni 1 - alpha/12)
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
            q = weighted_quantile_2d(sc, wt_tr, lvl_subj)
            hw = q[None, :] * sd_te
            lo[te], hi[te] = p_te - hw, p_te + hw
            qj = weighted_quantile_1d(sc.max(axis=1), wt_tr, lvl_subj)
            hwj = qj * sd_te
            j6_cov[te] = (np.abs(err[te]) <= hwj).all(axis=1)
            j6_w[te] = 2.0 * hwj

        else:
            raise ValueError(f"Unknown conformal variant: {variant}")

    hit = (target >= lo) & (target <= hi)
    width = hi - lo
    subj_covs = np.array([float(hit[subj_ids == s].mean()) for s in uniq_s], dtype=np.float64)

    per_chal = {}
    for ch in mod.CHALLENGE_ORDER:
        m = challenges == ch
        if m.any():
            per_chal[ch] = dict(
                n=int(m.sum()),
                cov90=float(hit[m].mean()),
                width90_mm=float(width[m].mean()),
                joint6_cov90=float(j6_cov[m].mean()),
            )
    per_meas = {}
    mean_shift = np.mean(shifts_log, axis=0) if shifts_log else None
    for qi, nm in enumerate(mod.NOW_MEAS_NAMES):
        item = dict(
            cov90=float(hit[:, qi].mean()),
            width90_mm=float(width[:, qi].mean()),
        )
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
        per_challenge=per_chal,
        per_measurement=per_meas,
    )


def get_or_compute_oracle_reg25(P: dict, scans_dict: dict, subj_names: np.ndarray, ckpt_dir: Path) -> np.ndarray:
    cache_p = ckpt_dir / "now_oracle_reg25_20subj.npz"
    if cache_p.exists():
        arr = np.load(cache_p, allow_pickle=False)["meas_oracle_reg25_mm"].astype(np.float64)
        print(f"[cache] {cache_p.name} shape={arr.shape}", flush=True)
        return arr
    se_T_mm = P["se_T"] * 1000.0
    se_B_mm = P["se_B_id"] * 1000.0
    lm7_T_mm = P["lm7_T"] * 1000.0
    lm7_G_mm = P["lm7_G"] * 1000.0
    meas_arr = np.zeros((len(subj_names), len(mod.NOW_MEAS_NAMES)), dtype=np.float64)
    t0 = time.perf_counter()
    for si, sname in enumerate(subj_names):
        sd = scans_dict[str(sname)]
        r = diag.fit_3d_oracle_to_scan(
            se_T_mm, se_B_mm, P["se_tris"], P["se_inc_tris"], lm7_T_mm, lm7_G_mm,
            sd["v"], sd["lm7"], reg_lam=25.0, n_outer=12,
        )
        meas_arr[si] = r["meas_mm"]
    mod.atomic_savez(cache_p, meas_oracle_reg25_mm=meas_arr)
    print(f"[oracle_reg25] computed 20 subjects in {time.perf_counter()-t0:.1f}s -> {cache_p.name}", flush=True)
    return meas_arr


# ----------------------------------------------------------------------------- Part 2: GLS-Sandwich
def _make_cov_mat_np(P: dict, sig: np.ndarray, par: dict) -> np.ndarray:
    s = sig * np.asarray(par["s_reg"], dtype=np.float64)[P["reg_of7"]]
    rho = float(par["rho"])
    if rho <= 1e-8:
        return np.diag(s * s)
    C = (1.0 - rho) * np.eye(P["L"]) + rho * mod.se_kernel(P["Dist"], float(par["ell"]))
    return s[:, None] * C * s[None, :]


def _fit_gls_one(P: dict, lin: dict, C_w: np.ndarray, s_w: np.ndarray, n_gn: int = 3):
    """Exact same 3 Gauss-Newton GLS steps as mod.solve_batch_torch(device=None)."""
    from scipy.spatial.transform import Rotation

    L = P["L"]
    prior = P["prior_map"]
    sig = lin["sig"]
    sv = sig * s_w[P["reg_of7"]]
    Sp = sv[:, None] * C_w * sv[None, :]
    cf, info = lapack.dpotrf(Sp + 1e-8 * np.eye(L), lower=1, overwrite_a=0)
    if info != 0:
        raise RuntimeError("Working GLS covariance not SPD")
    il, _ = lapack.dpotri(cf, lower=1, overwrite_c=1)
    Sinv = np.tril(il) + np.tril(il, -1).T

    R, t, lf, c = lin["R"].copy(), lin["t"].copy(), float(lin["lf"]), lin["c"].copy()
    yv = lin["y"].reshape(-1)
    for _ in range(n_gn):
        pred, J = mod.fwd_and_jac(P, R, t, lf, c)
        rv = yv - pred.reshape(-1)
        JW = np.empty_like(J)
        JW[0::2] = Sinv @ J[0::2]
        JW[1::2] = Sinv @ J[1::2]
        cur_d = float(rv[0::2] @ (Sinv @ rv[0::2]) + rv[1::2] @ (Sinv @ rv[1::2]))
        H = J.T @ JW + np.diag(prior)
        gp = prior * np.concatenate([np.zeros(6), [lf - mod.LOGF_MEAN], c])
        step = np.linalg.solve(H + 1e-6 * np.diag(np.maximum(np.diag(H), 1.0)), JW.T @ rv - gp)
        cur = 0.5 * (cur_d + float(prior[6] * (lf - mod.LOGF_MEAN) ** 2 + np.sum(prior[7:] * c * c)))
        acc = False
        for a_s in (1.0, 0.5, 0.25):
            st = a_s * step
            Rn = Rotation.from_rotvec(st[:3]).as_matrix() @ R
            tn = t + st[3:6]
            lfn = float(np.clip(lf + st[6], np.log(250.0), np.log(3500.0)))
            cn = c + st[7:]
            pn, Xcn, _ = mod.project_pts(P["Tc"] + (P["B_flat"] @ cn).reshape(L, 3), Rn, tn, np.exp(lfn))
            if np.any(Xcn[:, 2] < 0.05):
                continue
            rnv = yv - pn.reshape(-1)
            vd = float(rnv[0::2] @ (Sinv @ rnv[0::2]) + rnv[1::2] @ (Sinv @ rnv[1::2]))
            if 0.5 * (vd + float(prior[6] * (lfn - mod.LOGF_MEAN) ** 2 + np.sum(prior[7:] * cn * cn))) <= cur + 1e-6:
                R, t, lf, c = Rn, tn, lfn, cn
                acc = True
                break
        if not acc or np.linalg.norm(step) < 1e-3:
            break

    pred, J = mod.fwd_and_jac(P, R, t, lf, c)
    resid = lin["y"] - pred
    JW = np.empty_like(J)
    JW[0::2] = Sinv @ J[0::2]
    JW[1::2] = Sinv @ J[1::2]
    H_data = J.T @ JW
    H = H_data + np.diag(prior)
    H_inv = np.linalg.inv(H)
    eff_df = float(np.sum(H_inv * H_data))
    rv = resid.reshape(-1)
    quad = float(rv[0::2] @ (Sinv @ rv[0::2]) + rv[1::2] @ (Sinv @ rv[1::2]))
    phi_i = quad / max(2.0 * L - eff_df, 1.0)
    return dict(R=R, t=t, lf=lf, c=c, resid=resid, sig=sig, J=J, JW=JW, Sinv=Sinv, H_inv=H_inv, eff_df=eff_df, phi=phi_i)


def _meas_stats_from_cov(P: dict, alpha_id: np.ndarray, cov_id: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    v = P["mc"] + np.einsum("qdk,k->qd", P["mG"], alpha_id)
    meas_pred = np.linalg.norm(v, axis=-1) * 1000.0
    u = v / np.linalg.norm(v, axis=-1, keepdims=True)
    g = np.einsum("qd,qdk->qk", u, P["mG"])
    meas_sd = np.sqrt(np.maximum(np.einsum("qk,kl,ql->q", g, cov_id, g), 1e-12)) * 1000.0
    return meas_pred, meas_sd


def _psd_check_and_clip(Cov: np.ndarray, name: str) -> tuple[np.ndarray, float]:
    Cov = 0.5 * (Cov + Cov.T)
    eigs = np.linalg.eigvalsh(Cov)
    min_eig = float(eigs[0])
    if min_eig < -1e-6:
        raise RuntimeError(f"Non-PSD covariance in {name}: min_eig={min_eig:.3e}")
    return Cov, min_eig


def run_part2_gls_sandwich(
    P: dict,
    warm_lins: list[dict],
    ffhq_eb: dict,
    scans_dict: dict,
    subj_ids: np.ndarray,
    subj_names: np.ndarray,
    challenges: np.ndarray,
    gt_meas: np.ndarray,
    oracle_reg25_imgs: np.ndarray,
    ckpt_dir: Path,
    n_eb: int = 35,
) -> dict:
    print("\n================ PART 2: Quasi-GLS & GLS-Sandwich Ablations ================", flush=True)
    N, L, K_id = len(warm_lins), P["L"], P["K_id"]
    prior = P["prior_map"]
    diag_prior = np.diag(prior)

    par_w = ffhq_eb["eb_global"]
    par_reg = ffhq_eb["eb_reg"]
    s_w = np.asarray(par_w["s_reg"], dtype=np.float64)
    rho_w = float(par_w["rho"])
    C_w = (1.0 - rho_w) * np.eye(L) + rho_w * mod.se_kernel(P["Dist"], float(par_w["ell"]))

    s_reg_meat = np.asarray(par_reg["s_reg"], dtype=np.float64)
    rho_reg = float(par_reg["rho"])
    C_reg_meat = (1.0 - rho_reg) * np.eye(L) + rho_reg * mod.se_kernel(P["Dist"], float(par_reg["ell"]))

    step_eb = max(1, N // n_eb)
    pick_eb = list(range(0, N, step_eb))[:n_eb]
    pick_set = set(pick_eb)

    # Pass 1: 35 unlabeled NoW EB images -> generalized dispersion + Ledoit-Wolf residual covariance
    t0 = time.perf_counter()
    cached_35 = {}
    phis, dfs = [], []
    Z_rows = []
    for idx in pick_eb:
        fit = _fit_gls_one(P, warm_lins[idx], C_w, s_w, n_gn=3)
        phis.append(fit["phi"])
        dfs.append(fit["eff_df"])
        z_i = fit["resid"] / np.maximum(fit["sig"][:, None], 1e-6)
        Z_rows.append(z_i[:, 0])
        Z_rows.append(z_i[:, 1])
        cached_35[idx] = fit

    phis_arr = np.asarray(phis, dtype=np.float64)
    dfs_arr = np.asarray(dfs, dtype=np.float64)
    phi_med = float(np.median(phis_arr))
    phi_mean = float(np.mean(phis_arr))
    df_mean = float(np.mean(dfs_arr))
    lev_factor = float((2.0 * L) / max(2.0 * L - df_mean, 1.0))

    Z_mat = np.asarray(Z_rows, dtype=np.float64)  # (70, 713)
    lw = ledoit_wolf_corr_from_rows(Z_mat)
    C_lw = lw["C_lw"] * lev_factor
    print(
        f"  [Pass 1: 35 unlabeled] {time.perf_counter()-t0:.1f}s | "
        f"df_mean={df_mean:.2f} lev_factor={lev_factor:.4f} | "
        f"phi med={phi_med:.4f} mean={phi_mean:.4f} p10={np.quantile(phis_arr,0.1):.4f} p90={np.quantile(phis_arr,0.9):.4f} | "
        f"LW shrink={lw['shrinkage']:.4f} diag={lw['diag_mean']:.4f} offdiag_abs={lw['offdiag_abs_mean']:.4f} "
        f"eigs=[{lw['eig_min']:.4f},{lw['eig_max']:.2f}]",
        flush=True,
    )

    # Runtime sandwich algebra sanity check on image 0
    sand_id_err = verify_sandwich_identity(cached_35[0]["J"], cached_35[0]["Sinv"], prior)
    print(f"  [sandwich identity check img 0] max_abs_err = {sand_id_err:.3e}", flush=True)
    if sand_id_err > 1e-8:
        raise RuntimeError(f"Sandwich algebra sanity check failed: {sand_id_err}")

    # Pass 2: All 352 images, computing all 5 covariance estimators at the exact gls_eb_global point estimate
    al_all = np.zeros((N, K_id), dtype=np.float64)
    meas_pred = np.zeros((N, len(mod.NOW_MEAS_NAMES)), dtype=np.float64)
    meas_sd = {m: np.zeros((N, len(mod.NOW_MEAS_NAMES)), dtype=np.float64) for m in GLS_SAND_METHODS}
    V_hm = len(P["hm_in_se"])
    sd_iso = {m: np.zeros((N, V_hm), dtype=np.float32) for m in GLS_SAND_METHODS}
    sd_norm = {m: np.zeros((N, V_hm), dtype=np.float32) for m in GLS_SAND_METHODS}
    min_eig_worst = {m: 1e18 for m in GLS_SAND_METHODS}

    B_hm = P["se_B_id"][P["hm_in_se"]]
    B_hm_flat = B_hm.reshape(V_hm * 3, K_id)
    se_T, se_B, se_tris, hm_idx = P["se_T"], P["se_B_id"], P["se_tris"], P["hm_in_se"]
    reg_of = P["reg_of7"]

    t1 = time.perf_counter()
    for i in range(N):
        fit = cached_35.pop(i) if i in pick_set else _fit_gls_one(P, warm_lins[i], C_w, s_w, n_gn=3)
        al_i = fit["c"][:K_id]
        al_all[i] = al_i
        sig = fit["sig"]
        JW = fit["JW"]
        Je = JW[0::2].T
        Jo = JW[1::2].T
        H_inv = fit["H_inv"]

        # 1. Working GLS inverse Hessian
        C0 = H_inv[7:7 + K_id, 7:7 + K_id]
        # 2. Quasi-GLS dispersion scaled
        C1 = phi_med * C0
        # 3. Cross-model sandwich (FFHQ eb_reg meat)
        sv_r = sig * s_reg_meat[reg_of]
        Sm_r = sv_r[:, None] * C_reg_meat * sv_r[None, :]
        M_r = Je @ (Sm_r @ Je.T) + Jo @ (Sm_r @ Jo.T) + diag_prior
        C2 = (H_inv @ M_r @ H_inv)[7:7 + K_id, 7:7 + K_id]
        # 4. Empirical Ledoit-Wolf residual sandwich
        Sm_lw = sig[:, None] * C_lw * sig[None, :]
        M_lw = Je @ (Sm_lw @ Je.T) + Jo @ (Sm_lw @ Jo.T) + diag_prior
        C3 = (H_inv @ M_lw @ H_inv)[7:7 + K_id, 7:7 + K_id]
        # 5. Diagonal nugget-sensitivity meat diag((s_global * sig)^2)
        d_s = (sig * s_w[reg_of]) ** 2
        M_d = (Je * d_s[None, :]) @ Je.T + (Jo * d_s[None, :]) @ Jo.T + diag_prior
        C4 = (H_inv @ M_d @ H_inv)[7:7 + K_id, 7:7 + K_id]

        cov_map = {
            "gls_eb_global": C0,
            "gls_global_qdisp": C1,
            "gls_global_sand_ffhq_reg": C2,
            "gls_global_sand_emp_lw": C3,
            "gls_global_sand_diag_s": C4,
        }

        V_i = se_T + np.einsum("vdk,k->vd", se_B, al_i)
        n_v = mod.compute_vertex_normals(V_i, se_tris)[hm_idx]
        g_v = (n_v[:, :, None] * B_hm).sum(axis=1)

        for mname, C_id in cov_map.items():
            C_chk, me = _psd_check_and_clip(C_id, mname)
            min_eig_worst[mname] = min(min_eig_worst[mname], me)
            mp, ms = _meas_stats_from_cov(P, al_i, C_chk)
            if mname == "gls_eb_global":
                meas_pred[i] = mp
            meas_sd[mname][i] = ms
            U = B_hm_flat @ C_chk
            var_3d = (U * B_hm_flat).sum(axis=-1).reshape(V_hm, 3).sum(axis=-1)
            sd_iso[mname][i] = np.sqrt(np.maximum(var_3d / 3.0, 1e-12)) * 1000.0
            var_n = ((g_v @ C_chk) * g_v).sum(axis=-1)
            sd_norm[mname][i] = np.sqrt(np.maximum(var_n, 1e-12)) * 1000.0

        if (i + 1) % 100 == 0 or i + 1 == N:
            print(f"  [Pass 2: GLS-Sand] {i+1}/{N} ({time.perf_counter()-t1:.1f}s)", flush=True)

    # Verify parity against cached now_method_gls_eb_global.npz
    ref = np.load(ckpt_dir / "now_method_gls_eb_global.npz", allow_pickle=False)
    alpha_diff = float(np.max(np.abs(al_all - ref["alpha_id"].astype(np.float64))))
    meas_diff = float(np.max(np.abs(meas_pred - ref["meas_pred_mm"].astype(np.float64))))
    sd_diff = float(np.max(np.abs(meas_sd["gls_eb_global"] - ref["meas_sd_mm"].astype(np.float64))))
    print(f"  [parity vs cached gls_eb_global] max|dalpha|={alpha_diff:.3e} max|dmeas|={meas_diff:.3e} max|dsd|={sd_diff:.3e}", flush=True)
    if alpha_diff > 1e-2:
        raise RuntimeError(f"gls_eb_global parity failed: max|dalpha|={alpha_diff}")

    # Compute/cache gls_eb_global Track B & hm_ev once for fast Track C reuse
    gls_ev_path = ckpt_dir / "now_gls_global_hm_ev.npz"
    gls_tb = json.loads((ckpt_dir / "now_3d_eval_gls_eb_global.json").read_text(encoding="utf-8"))["track_b"]
    if gls_ev_path.exists():
        ev_mat = np.load(gls_ev_path, allow_pickle=False)["ev_mat"]
    else:
        ev_mat = mod.compute_naive_hm_ev(P, al_all, scans_dict, subj_ids, subj_names, device=None)
        mod.atomic_savez(gls_ev_path, ev_mat=ev_mat)

    out_methods = {}
    for mname in GLS_SAND_METHODS:
        ta_gt = mod.eval_track_a(meas_pred, meas_sd[mname], gt_meas, subj_ids, challenges)
        ta_orc = mod.eval_track_a(meas_pred, meas_sd[mname], oracle_reg25_imgs, subj_ids, challenges)
        _, tc = mod.eval_3d_tracks_bc(
            P, al_all, sd_iso[mname], sd_norm[mname], scans_dict, subj_ids, subj_names,
            challenges, device=None, reuse_geom=(gls_tb, ev_mat),
        )
        conf_gt = {
            v: run_conformal_variant(meas_pred, meas_sd[mname], gt_meas, subj_ids, challenges, v)
            for v in ("sym_norm", "shift_sym_norm_loo", "asym_norm")
        }
        conf_orc = {
            v: run_conformal_variant(meas_pred, meas_sd[mname], oracle_reg25_imgs, subj_ids, challenges, v)
            for v in ("sym_norm", "shift_sym_norm_loo", "asym_norm")
        }
        out_methods[mname] = dict(
            min_eig_worst=float(min_eig_worst[mname]),
            raw_gt=dict(
                overall=ta_gt["overall"],
                bias_variance=ta_gt["bias_variance"],
                per_measurement=ta_gt["per_measurement"],
            ),
            raw_oracle_reg25=dict(
                overall=ta_orc["overall"],
                bias_variance=ta_orc["bias_variance"],
            ),
            track_c=tc,
            conformal_gt=conf_gt,
            conformal_oracle_reg25=conf_orc,
        )
        a = ta_gt["overall"]
        ao = ta_orc["overall"]
        print(
            f"  [GLS-Sand {mname:25s}] raw90={a['raw_cov90']:.3f} rawW={a['raw_width90_mm']:5.2f} "
            f"NLL={a['nll']:6.2f} ECE={a['ece']:.3f} | orc_raw90={ao['raw_cov90']:.3f} "
            f"| Sp_n={tc['spearman_norm_med']:+.3f} AUSE={tc['ause_norm_med']:.3f} "
            f"c_iso={tc['cov90_iso_3d']:.3f} c_n={tc['cov90_norm_1d']:.3f} "
            f"| symW={conf_gt['sym_norm']['width90_mm']:.2f} shfW={conf_gt['shift_sym_norm_loo']['width90_mm']:.2f}",
            flush=True,
        )

    return dict(
        working_eb_source="ffhq_eb_global",
        sandwich_identity_max_err=sand_id_err,
        parity_vs_cached=dict(max_dalpha=alpha_diff, max_dmeas_mm=meas_diff, max_dsd_mm=sd_diff),
        unlabeled_diagnostics=dict(
            n_eb=len(pick_eb),
            pick_eb=pick_eb,
            eff_df_mean=df_mean,
            leverage_factor=lev_factor,
            phi_mean=phi_mean,
            phi_median=phi_med,
            phi_p10=float(np.quantile(phis_arr, 0.10)),
            phi_p90=float(np.quantile(phis_arr, 0.90)),
            lw_n_samples=lw["n_samples"],
            lw_p_features=lw["p_features"],
            lw_shrinkage=lw["shrinkage"],
            lw_mu_target=lw["mu_target"],
            lw_diag_mean=lw["diag_mean"],
            lw_offdiag_abs_mean=lw["offdiag_abs_mean"],
            lw_eig_min=lw["eig_min"],
            lw_eig_max=lw["eig_max"],
        ),
        methods=out_methods,
    )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw-dir", default="/content/drive/MyDrive/gnm-uq/raw_now")
    ap.add_argument("--cache-dir", default="/content/drive/MyDrive/gnm-uq/cache")
    ap.add_argument("--ckpt-dir", default="/content/drive/MyDrive/gnm-uq/checkpoints/now_3d_audit")
    ap.add_argument("--workdir", default="/content/work_now")
    ap.add_argument("--model-dir", default="/content/models")
    ap.add_argument("--device", choices=["cpu"], default="cpu")
    ap.add_argument("--n-eb", type=int, default=35)
    ap.add_argument("--skip-part-2", action="store_true")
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
        sd["meas_mm"] = diag.compute_6_meas_from_lm7(sd["lm7"])
    for i in range(n_imgs):
        gt_meas[i] = scans_dict[str(subj_names[subj_ids[i]])]["meas_mm"]

    oracle_20 = get_or_compute_oracle_reg25(P, scans_dict, subj_names, ckpt_dir)
    oracle_reg25_imgs = oracle_20[subj_ids]

    print("\n================ PART 1: LOSO Conformal Ablations ================", flush=True)
    part1 = dict(variants=list(CONFORMAL_VARIANTS), targets={})
    for tname, tgt in (("gt_meas", gt_meas), ("oracle_reg25", oracle_reg25_imgs)):
        part1["targets"][tname] = {}
        print(f"\n--- Target: {tname} ---", flush=True)
        for mname in ALL_SAVED_METHODS:
            npz_p = ckpt_dir / f"now_method_{mname}.npz"
            if not npz_p.exists():
                raise FileNotFoundError(f"Missing saved method checkpoint: {npz_p}")
            md = np.load(npz_p, allow_pickle=False)
            mp = md["meas_pred_mm"].astype(np.float64)
            ms = md["meas_sd_mm"].astype(np.float64)
            res_m = {
                v: run_conformal_variant(mp, ms, tgt, subj_ids, challenges, v)
                for v in CONFORMAL_VARIANTS
            }
            part1["targets"][tname][mname] = res_m
            if mname in KEY_COMPACT_METHODS:
                print(
                    f"  {mname:19s} | "
                    f"symN={res_m['sym_norm']['cov90']:.3f}/{res_m['sym_norm']['width90_mm']:5.2f} "
                    f"symA={res_m['sym_abs']['cov90']:.3f}/{res_m['sym_abs']['width90_mm']:5.2f} "
                    f"shfN={res_m['shift_sym_norm_loo']['cov90']:.3f}/{res_m['shift_sym_norm_loo']['width90_mm']:5.2f} "
                    f"shfA={res_m['shift_sym_abs_loo']['cov90']:.3f}/{res_m['shift_sym_abs_loo']['width90_mm']:5.2f} "
                    f"asyN={res_m['asym_norm']['cov90']:.3f}/{res_m['asym_norm']['width90_mm']:5.2f} "
                    f"asyA={res_m['asym_abs']['cov90']:.3f}/{res_m['asym_abs']['width90_mm']:5.2f} "
                    f"subW={res_m['sym_norm_subj_wt']['cov90']:.3f}/{res_m['sym_norm_subj_wt']['width90_mm']:5.2f} "
                    f"sShf={res_m['shift_sym_norm_subj_wt']['cov90']:.3f}/{res_m['shift_sym_norm_subj_wt']['width90_mm']:5.2f}",
                    flush=True,
                )

    part2 = None
    if not args.skip_part_2:
        part2 = run_part2_gls_sandwich(
            P, warm_lins, summary0["ffhq_eb"], scans_dict, subj_ids, subj_names,
            challenges, gt_meas, oracle_reg25_imgs, ckpt_dir, n_eb=args.n_eb,
        )

    out = dict(
        gnm_commit=mod.GNM_COMMIT,
        glr_preset="vit_large",
        n_images=n_imgs,
        n_subjects=len(subj_names),
        n_landmarks=P["L"],
        conformal_note="With S_tr=19 subjects, subject-weighted two-sided tail ceil(0.95*20)/19=1.0; only symmetric 18/19 (0.9474) is reported.",
        part_1_conformal=part1,
        part_2_gls_sandwich=part2,
    )
    out_path = ckpt_dir / "now_conformal_and_glssand.json"
    mod.atomic_write_json(out_path, out)
    print(f"\nwrote {out_path} ({out_path.stat().st_size} bytes)", flush=True)


if __name__ == "__main__":
    main()
