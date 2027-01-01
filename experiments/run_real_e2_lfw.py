# /// script
# requires-python = ">=3.12"
# dependencies = ["numpy", "scipy", "pillow", "matplotlib"]
# ///
"""Real-data label-free EB (on FFHQ) + Real-data multi-photo E2 & 253-component ICC (on LFW).

Uses the 713 non-eyeball landmarks (excluding the 16 sclera landmarks 100% bound
to the left_eye/right_eye gaze joints omitted by our simplified NumPy fitter).

Part A: Fit label-free per-image marginal likelihood (eb_temp, eb_reg_diag,
        eb_global, eb_reg) on n_eb=35 real FFHQ images (GLR edge_xxs, 713
        non-eyeball landmarks, Marquardt multi-start perspective MAP warm-start).
Part B: Transfer those frozen FFHQ parameters (zero 3D labels, zero LFW leakage)
        to the 50-identity x 4-photo LFW cohort and evaluate 7 label-free methods
        on:
          1. Cross-photo variance calibration z_diff = (m_a - m_b)/sqrt(sd_a^2+sd_b^2)
          2. Cross-photo repeatability RMSE & mean predicted sd (mm)
          3. One-way random-effects ANOVA ICC(1,1) for measurements and all 253
             GNM identity components vs theoretical Bayesian reliability (1 - PDI).

Note (R2-M2): Repeated-measures E2 validates variance calibration and
repeatability/identifiability, NOT shared prior-shrinkage bias.
"""
from __future__ import annotations

import argparse
import collections
import json
from pathlib import Path
import time

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image, ImageDraw
from scipy import optimize, stats
from scipy.linalg import lapack
from scipy.spatial.transform import Rotation

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
LFW_DIR = ROOT / "data" / "lfw_multi"
PX_CX, PX_CY = 224.0, 224.0
Z90 = 1.6448536269514722
Z90_JOINT4 = float(stats.norm.ppf(1.0 - (1.0 - 0.90 ** 0.25) / 2.0))  # 2.237 (Sidak ref)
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


def load_problem():
    d = np.load(ROOT / "data" / "gnm_head_v4.npz")
    glr_ffhq = np.load(RESULTS / "ffhq_glr_edge_xxs.npz")
    sp = np.loadtxt(ROOT / "data" / "head_sparse_68.txt")
    lm_full = glr_ffhq["landmark_indices"]
    sw = d["skinning_weights"][:, lm_full]  # (4, 729): [neck, head, left_eye, right_eye]
    active_mask = sw[2:, :].max(axis=0) <= 0.01  # exclude 16 eyeball gaze-joint landmarks -> 713
    lm = lm_full[active_mask]
    T_all = d["template_vertex_positions"].astype(np.float64)
    B_id_all = d["vertex_identity_basis"].astype(np.float64)
    B_ex_all = d["expression_basis"].astype(np.float64)
    names = [str(n) for n in d["vertex_group_names"]]
    G_all = d["vertex_groups"]

    T = T_all[lm]
    Tc = T - T.mean(0)
    B_id = B_id_all[:, lm, :]
    B_ex = B_ex_all[:, lm, :]
    B_full = np.concatenate([B_id, B_ex], axis=0)
    G_lm = G_all[:, lm]

    reg_of = np.full(len(lm), len(REGION_NAMES) - 1, dtype=np.int32)
    assigned = np.zeros(len(lm), dtype=bool)
    for r, nm in enumerate(REGION_NAMES[:-1]):
        m = (G_lm[names.index(nm)] > 0.5) & (~assigned)
        reg_of[m] = r
        assigned |= m
    hm_mask = G_lm[names.index("hockey_mask")] > 0.5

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
    ul_v, ur_v = lm[ut[np.argmin(T[ut, 0])]], lm[ut[np.argmax(T[ut, 0])]]
    mc.append(T_all[ul_v] - T_all[ur_v])
    mG.append(B_id_all[:, ul_v].T - B_id_all[:, ur_v].T)
    mc, mG = np.array(mc), np.array(mG)

    K_id, K_ex = B_id.shape[0], B_ex.shape[0]
    K = K_id + K_ex
    prior_map = np.empty(7 + K, dtype=np.float64)
    prior_map[:6] = 1e-4
    prior_map[6] = 1.0 / (0.5 ** 2)
    prior_map[7:7 + K_id] = 1.0 / (ID_SD ** 2)
    prior_map[7 + K_id:] = 1.0 / (EX_SD ** 2)

    prior_ml = prior_map.copy()
    prior_ml[:3] = 4.0
    prior_ml[3:6] = 25.0

    return dict(
        T=T, Tc=Tc, B_full=B_full, B_flat=B_full.reshape(K, -1).T,
        K_id=K_id, K_ex=K_ex, K=K, L=len(lm),
        active_mask=active_mask, n_excluded_eye=int((~active_mask).sum()),
        reg_of=reg_of, hm_mask=hm_mask,
        Dist=np.linalg.norm(T[:, None] - T[None], axis=-1),
        mc=mc, mG=mG,
        prior_map=prior_map, prior_ml=prior_ml, inv_prior_ml=1.0 / prior_ml,
    )


def project_pts(X: np.ndarray, R: np.ndarray, t: np.ndarray, f: float):
    Xc = X @ R.T + t
    z = np.clip(Xc[:, 2], 0.05, None)
    return np.stack([f * Xc[:, 0] / z + PX_CX, f * Xc[:, 1] / z + PX_CY], axis=-1), Xc, z


def fwd_and_jac(P: dict, R: np.ndarray, t: np.ndarray, log_f: float, coef: np.ndarray):
    L, K = P["L"], P["K"]
    f = float(np.exp(log_f))
    X = P["Tc"] + (P["B_flat"] @ coef).reshape(L, 3)
    pred, Xc, z = project_pts(X, R, t, f)
    invz = 1.0 / z
    invz2 = invz * invz
    du_dx, du_dz = f * invz, -f * Xc[:, 0] * invz2
    dv_dy, dv_dz = f * invz, -f * Xc[:, 1] * invz2
    XR = X @ R.T
    J = np.zeros((2 * L, 7 + K))
    for j in range(3):
        ej = np.zeros(3); ej[j] = 1.0
        dXc = np.cross(ej, XR)
        J[0::2, j] = du_dx * dXc[:, 0] + du_dz * dXc[:, 2]
        J[1::2, j] = dv_dy * dXc[:, 1] + dv_dz * dXc[:, 2]
    J[0::2, 3] = du_dx; J[0::2, 5] = du_dz
    J[1::2, 4] = dv_dy; J[1::2, 5] = dv_dz
    J[0::2, 6] = f * Xc[:, 0] * invz
    J[1::2, 6] = f * Xc[:, 1] * invz
    pu = np.stack([du_dx, np.zeros(L), du_dz], axis=-1) @ R
    pv = np.stack([np.zeros(L), dv_dy, dv_dz], axis=-1) @ R
    J[0::2, 7:] = np.einsum("ld,kld->lk", pu, P["B_full"])
    J[1::2, 7:] = np.einsum("ld,kld->lk", pv, P["B_full"])
    return pred, J


def init_t_for_R(X0: np.ndarray, y: np.ndarray, w: np.ndarray, keep: np.ndarray, f: float):
    wk = w[keep]; wk = wk / wk.sum()
    mu_x = (wk[:, None] * X0[keep, :2]).sum(0)
    mu_y = (wk[:, None] * y[keep]).sum(0)
    sx = np.sqrt((wk * ((X0[keep, :2] - mu_x) ** 2).sum(1)).sum())
    sy = np.sqrt((wk * ((y[keep] - mu_y) ** 2).sum(1)).sum())
    z0 = float(f * sx / max(sy, 1.0))
    return np.array([(mu_y[0] - PX_CX) * z0 / f - mu_x[0],
                     (mu_y[1] - PX_CY) * z0 / f - mu_x[1],
                     z0 - float(X0[keep, 2].mean())])


def solve_rigid(Tc: np.ndarray, y: np.ndarray, w_lm: np.ndarray, f: float,
                R_init: np.ndarray, t_init: np.ndarray, n_iters: int = 15):
    L = len(Tc)
    w_vec = np.repeat(w_lm, 2)
    R, t = R_init.copy(), t_init.copy()
    damp = 1e-3
    for _ in range(n_iters):
        pred, Xc, z = project_pts(Tc, R, t, f)
        r = (y - pred).reshape(-1)
        invz = 1.0 / z; invz2 = invz * invz
        du_dx, du_dz = f * invz, -f * Xc[:, 0] * invz2
        dv_dy, dv_dz = f * invz, -f * Xc[:, 1] * invz2
        XR = Tc @ R.T
        J = np.zeros((2 * L, 6))
        for j in range(3):
            ej = np.zeros(3); ej[j] = 1.0
            dXc = np.cross(ej, XR)
            J[0::2, j] = du_dx * dXc[:, 0] + du_dz * dXc[:, 2]
            J[1::2, j] = dv_dy * dXc[:, 1] + dv_dz * dXc[:, 2]
        J[0::2, 3] = du_dx; J[0::2, 5] = du_dz
        J[1::2, 4] = dv_dy; J[1::2, 5] = dv_dz
        Jw = J * w_vec[:, None]
        H = J.T @ Jw
        diagH = np.maximum(np.diag(H), 1e-6)
        rhs = Jw.T @ r
        cur = float(np.sum(w_vec * r * r))
        ok = False
        for _ in range(8):
            try:
                step = np.linalg.solve(H + damp * np.diag(diagH), rhs)
            except np.linalg.LinAlgError:
                damp *= 10.0; continue
            R_n = Rotation.from_rotvec(step[:3]).as_matrix() @ R
            t_n = t + step[3:6]
            p_n, Xc_n, _ = project_pts(Tc, R_n, t_n, f)
            if np.any(Xc_n[:, 2] < 0.05):
                damp *= 10.0; continue
            rn = (y - p_n).reshape(-1)
            if float(np.sum(w_vec * rn * rn)) <= cur:
                R, t = R_n, t_n
                damp = max(damp * 0.3, 1e-6)
                ok = True
                break
            damp *= 5.0
        if not ok or np.linalg.norm(step) < 1e-4:
            break
    pred, _, _ = project_pts(Tc, R, t, f)
    return R, t, float(np.sum(w_vec * (y - pred).reshape(-1) ** 2))


def multi_start_rigid(Tc: np.ndarray, y: np.ndarray, w_lm: np.ndarray, hm: np.ndarray, f: float = 1300.0):
    R_base = np.diag([1.0, -1.0, -1.0])
    keep = hm & (w_lm > 0)
    cands = []
    for yaw in (-45, 0, 45):
        for pitch in (-25, 0, 25):
            for roll in (-25, 0, 25):
                R0 = Rotation.from_euler("ZYX", [roll, yaw, pitch], degrees=True).as_matrix() @ R_base
                t0 = init_t_for_R(Tc @ R0.T, y, w_lm, keep, f)
                pred, _, _ = project_pts(Tc, R0, t0, f)
                err = float(np.sum(w_lm[keep] * ((y[keep] - pred[keep]) ** 2).sum(1)))
                cands.append((err, R0, t0))
    cands.sort(key=lambda x: x[0])
    w_rigid = w_lm * hm.astype(np.float64)
    best = None
    for _, R0, t0 in cands[:3]:
        R, t, err = solve_rigid(Tc, y, w_rigid, f, R0, t0, n_iters=15)
        if best is None or err < best[0]:
            best = (err, R, t)
    return best[1], best[2]


def fit_bayes_marquardt(P: dict, y: np.ndarray, sig: np.ndarray, n_iters: int = 25) -> dict:
    L, K = P["L"], P["K"]
    sig_safe = np.maximum(sig, 0.25)
    w_lm = 1.0 / (sig_safe ** 2)
    w_vec = np.repeat(w_lm, 2)
    prior = P["prior_map"]

    R, t = multi_start_rigid(P["Tc"], y, w_lm, P["hm_mask"], f=float(np.exp(LOGF_MEAN)))
    lf = LOGF_MEAN
    c = np.zeros(K, dtype=np.float64)
    damp = 1e-2
    for _ in range(n_iters):
        pred, J = fwd_and_jac(P, R, t, lf, c)
        r = (y - pred).reshape(-1)
        Jw = J * w_vec[:, None]
        H = J.T @ Jw + np.diag(prior)
        diagH = np.maximum(np.diag(H), 1e-6)
        gp = prior * np.concatenate([np.zeros(6), [lf - LOGF_MEAN], c])
        rhs = Jw.T @ r - gp
        cur = 0.5 * float(np.sum(w_vec * r * r) + prior[6] * (lf - LOGF_MEAN) ** 2 + np.sum(prior[7:] * c * c))
        ok = False
        rel = 0.0
        for _ in range(10):
            try:
                step = np.linalg.solve(H + damp * np.diag(diagH), rhs)
            except np.linalg.LinAlgError:
                damp *= 10.0; continue
            Rn = Rotation.from_rotvec(step[:3]).as_matrix() @ R
            tn = t + step[3:6]
            lfn = float(np.clip(lf + step[6], np.log(250.0), np.log(3500.0)))
            cn = c + step[7:]
            pn, Xc, _ = project_pts(P["Tc"] + (P["B_flat"] @ cn).reshape(L, 3), Rn, tn, np.exp(lfn))
            if np.any(Xc[:, 2] < 0.05):
                damp *= 10.0; continue
            rn = (y - pn).reshape(-1)
            val = 0.5 * float(np.sum(w_vec * rn * rn) + prior[6] * (lfn - LOGF_MEAN) ** 2 + np.sum(prior[7:] * cn * cn))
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
    hm_rmse = float(np.sqrt(np.mean(resid[P["hm_mask"]] ** 2)))
    dth = np.concatenate([np.zeros(6), [lf - LOGF_MEAN], c])
    r_lin = resid.reshape(-1) + J @ dth
    return dict(
        R=R, t=t, lf=lf, c=c, pred=pred, J=J, sig=sig_safe, y=y,
        hm_rmse=hm_rmse, r_lin=r_lin,
        APAt=(J * P["inv_prior_ml"][None, :]) @ J.T,
    )


def se_kernel(D: np.ndarray, ell: float) -> np.ndarray:
    return np.exp(-0.5 * (D / ell) ** 2)


def interleave(Sp: np.ndarray) -> np.ndarray:
    n = Sp.shape[0]
    S = np.zeros((2 * n, 2 * n))
    S[0::2, 0::2] = Sp
    S[1::2, 1::2] = Sp
    return S


def inv_sp_to_W(Sp: np.ndarray) -> np.ndarray:
    cf, info = lapack.dpotrf(Sp + 1e-8 * np.eye(len(Sp)), lower=1, overwrite_a=0)
    if info != 0:
        raise np.linalg.LinAlgError("dpotrf failed")
    inv_l, info = lapack.dpotri(cf, lower=1, overwrite_c=1)
    if info != 0:
        raise np.linalg.LinAlgError("dpotri failed")
    Sinv = np.tril(inv_l) + np.tril(inv_l, -1).T
    return interleave(Sinv)


def build_cov_from_params(sig: np.ndarray, reg_of: np.ndarray, D: np.ndarray,
                          s_reg: np.ndarray, rho: float, ell: float) -> np.ndarray:
    s = sig * s_reg[reg_of]
    if rho <= 1e-8:
        return np.diag(s ** 2)
    C = (1.0 - rho) * np.eye(len(sig)) + rho * se_kernel(D, ell)
    return s[:, None] * C * s[None, :]


def fit_eb(P: dict, lins: list[dict], *, per_region: bool, with_corr: bool,
           init_s: np.ndarray | None = None, init_corr: tuple[float, float] | None = None,
           maxiter: int = 30) -> dict:
    n_s = len(REGION_NAMES) if per_region else 1
    D = P["Dist"]
    reg_of = P["reg_of"] if per_region else np.zeros(P["L"], dtype=np.int32)
    m = P["L"]

    def pack_loss_grad(th: np.ndarray):
        log_s = th[:n_s]
        s_reg = np.exp(log_s)
        if with_corr:
            u_rho, log_ell = th[n_s], th[n_s + 1]
            rho = 1.0 / (1.0 + np.exp(-np.clip(u_rho, -12, 12)))
            ell = float(np.exp(log_ell))
            Kmat = se_kernel(D, ell)
            Cmat = (1.0 - rho) * np.eye(m) + rho * Kmat
            dK_dl = Kmat * (D / ell) ** 2
        else:
            rho, ell = 0.0, 0.01

        total = 0.0
        grad = np.zeros_like(th)
        for lin in lins:
            sv = lin["sig"] * s_reg[reg_of]
            if with_corr:
                Sp = sv[:, None] * Cmat * sv[None, :]
            else:
                Sp = np.diag(sv ** 2)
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
            logdet = 2.0 * float(np.log(np.diag(cf)).sum())
            total += 0.5 * (logdet + float(rv @ alpha))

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
                dSp_drho = sv[:, None] * (Kmat - np.eye(m)) * sv[None, :]
                grad[n_s] += float(np.sum(Gp * dSp_drho)) * rho * (1.0 - rho)
                dSp_dl = rho * sv[:, None] * dK_dl * sv[None, :]
                grad[n_s + 1] += float(np.sum(Gp * dSp_dl))
            else:
                gs = 2.0 * np.diag(Gp) * (sv ** 2)
                if per_region:
                    np.add.at(grad[:n_s], reg_of, gs)
                else:
                    grad[0] += float(gs.sum())
        reg_pen = 1e-2 * float(np.sum(log_s ** 2))
        grad[:n_s] += 2e-2 * log_s
        return total + reg_pen, grad

    x0 = np.zeros(n_s + (2 if with_corr else 0))
    if init_s is not None:
        x0[:n_s] = np.log(np.clip(init_s[:n_s] if per_region else np.array([init_s[0]]), 0.12, 9.0))
    bounds = [(np.log(0.1), np.log(10.0))] * n_s
    if with_corr:
        r0, e0 = init_corr if init_corr is not None else (0.45, 0.009)
        r0 = float(np.clip(r0, 0.02, 0.98))
        x0[n_s] = np.log(r0 / (1.0 - r0))
        x0[n_s + 1] = np.log(np.clip(e0, 0.0025, 0.07))
        bounds += [(-6.0, 6.0), (np.log(0.002), np.log(0.08))]
    res = optimize.minimize(pack_loss_grad, x0, method="L-BFGS-B", jac=True,
                            bounds=bounds, options=dict(maxiter=maxiter, ftol=1e-5))
    th = res.x
    s_reg = np.exp(th[:n_s]) if per_region else np.repeat(np.exp(th[0]), len(REGION_NAMES))
    rho = float(1.0 / (1.0 + np.exp(-th[n_s]))) if with_corr else 0.0
    ell = float(np.exp(th[n_s + 1])) if with_corr else 0.0
    hits = []
    for j in range(n_s):
        if th[j] <= bounds[j][0] + 1e-3 or th[j] >= bounds[j][1] - 1e-3:
            hits.append(REGION_NAMES[j] if per_region else "s")
    if with_corr:
        if th[n_s] <= bounds[n_s][0] + 1e-3 or th[n_s] >= bounds[n_s][1] - 1e-3:
            hits.append("rho")
        if th[n_s + 1] <= bounds[n_s + 1][0] + 1e-3 or th[n_s + 1] >= bounds[n_s + 1][1] - 1e-3:
            hits.append("ell")
    return dict(s_reg=s_reg, rho=rho, ell=ell, nfev=int(res.nfev),
                nit=int(res.nit), success=bool(res.success), nll=float(res.fun),
                bound_hits=hits)


def solve_with_precision(P: dict, lin: dict, W: np.ndarray, *,
                         sandwich_Sp: np.ndarray | None = None, n_gn: int = 3) -> dict:
    K_id = P["K_id"]
    R, t, lf, c = lin["R"].copy(), lin["t"].copy(), lin["lf"], lin["c"].copy()
    prior = P["prior_map"]
    yv = lin["y"].reshape(-1)
    is_diag = (W.ndim == 1)

    for _ in range(n_gn):
        pred, J = fwd_and_jac(P, R, t, lf, c)
        rv = yv - pred.reshape(-1)
        JW = (J * W[:, None]) if is_diag else (W @ J)
        H = J.T @ JW + np.diag(prior)
        gp = prior * np.concatenate([np.zeros(6), [lf - LOGF_MEAN], c])
        rhs = JW.T @ rv - gp
        step = np.linalg.solve(H + 1e-6 * np.diag(np.maximum(np.diag(H), 1.0)), rhs)
        cur_p = 0.5 * float(prior[6] * (lf - LOGF_MEAN) ** 2 + np.sum(prior[7:] * c * c))
        cur_d = 0.5 * float(np.sum(W * rv * rv) if is_diag else rv @ (W @ rv))
        cur = cur_d + cur_p
        accepted = False
        for alpha_s in (1.0, 0.5, 0.25):
            st = alpha_s * step
            Rn = Rotation.from_rotvec(st[:3]).as_matrix() @ R
            tn = t + st[3:6]
            lfn = float(np.clip(lf + st[6], np.log(250.0), np.log(3500.0)))
            cn = c + st[7:]
            pn, Xc, _ = project_pts(P["Tc"] + (P["B_flat"] @ cn).reshape(P["L"], 3), Rn, tn, np.exp(lfn))
            if np.any(Xc[:, 2] < 0.05):
                continue
            rnv = yv - pn.reshape(-1)
            vd = 0.5 * float(np.sum(W * rnv * rnv) if is_diag else rnv @ (W @ rnv))
            vp = 0.5 * float(prior[6] * (lfn - LOGF_MEAN) ** 2 + np.sum(prior[7:] * cn * cn))
            if vd + vp <= cur + 1e-6:
                R, t, lf, c = Rn, tn, lfn, cn
                accepted = True
                break
        if not accepted or np.linalg.norm(step) < 1e-3:
            break

    _, J = fwd_and_jac(P, R, t, lf, c)
    JW = (J * W[:, None]) if is_diag else (W @ J)
    H = J.T @ JW + np.diag(prior)
    H_inv = np.linalg.inv(H)
    if sandwich_Sp is not None:
        JTW = J.T * W[None, :]
        S_JTW = np.empty_like(JTW.T)
        S_JTW[0::2] = sandwich_Sp @ JTW.T[0::2]
        S_JTW[1::2] = sandwich_Sp @ JTW.T[1::2]
        J_meat = JTW @ S_JTW + np.diag(prior)
        Cov_full = H_inv @ J_meat @ H_inv
    else:
        Cov_full = H_inv
    id_sl = slice(7, 7 + K_id)
    return dict(alpha=c[:K_id], C_id=Cov_full[id_sl, id_sl])


def meas_val(P: dict, a: np.ndarray) -> np.ndarray:
    v = P["mc"] + np.einsum("qdk,k->qd", P["mG"], a)
    return np.linalg.norm(v, axis=1)


def meas_sd(P: dict, a_hat: np.ndarray, C_id: np.ndarray) -> np.ndarray:
    v = P["mc"] + np.einsum("qdk,k->qd", P["mG"], a_hat)
    u = v / np.linalg.norm(v, axis=1, keepdims=True)
    g = np.einsum("qd,qdk->qk", u, P["mG"])
    return np.sqrt(np.maximum(np.einsum("qk,kl,ql->q", g, C_id, g), 1e-12))


def icc_oneway(values: np.ndarray, groups: np.ndarray) -> np.ndarray:
    uniq = np.unique(groups)
    G = len(uniq)
    N, D = values.shape
    grand = values.mean(axis=0)
    ss_between = np.zeros(D, dtype=np.float64)
    ss_within = np.zeros(D, dtype=np.float64)
    ns = []
    for g in uniq:
        sub = values[groups == g]
        ng = len(sub)
        ns.append(ng)
        mg = sub.mean(axis=0)
        ss_between += ng * (mg - grand) ** 2
        ss_within += np.sum((sub - mg) ** 2, axis=0)
    ns_arr = np.array(ns, dtype=np.float64)
    k0 = (N - np.sum(ns_arr ** 2) / N) / max(G - 1, 1)
    msb = ss_between / max(G - 1, 1)
    msw = ss_within / max(N - G, 1)
    denom = msb + (k0 - 1.0) * msw
    return np.where(denom > 1e-12, (msb - msw) / denom, 0.0)


def save_overlay(img_path: Path, y_roi, pred_roi, sc: float, origin: np.ndarray, dest: Path, label: str = ""):
    im = Image.open(img_path).convert("RGB")
    dr = ImageDraw.Draw(im)
    yo = y_roi / sc + origin
    yp = pred_roi / sc + origin
    for i in range(len(yo)):
        dr.line((float(yo[i, 0]), float(yo[i, 1]), float(yp[i, 0]), float(yp[i, 1])),
                fill=(255, 60, 60), width=1)
        dr.ellipse((float(yp[i, 0]) - 0.8, float(yp[i, 1]) - 0.8,
                    float(yp[i, 0]) + 0.8, float(yp[i, 1]) + 0.8), fill=(0, 255, 255))
    if label:
        dr.text((4, 4), label, fill=(255, 255, 0))
    im.save(dest)


def evaluate_lfw(P: dict, kept_lins: list[dict], kept_pids: np.ndarray, w_fn, n_gn: int) -> dict:
    n = len(kept_lins)
    Q = len(ALL_MEAS_NAMES)
    K_id = P["K_id"]
    alphas = np.zeros((n, K_id))
    c_diags = np.zeros((n, K_id))
    mhats = np.zeros((n, Q))
    msds = np.zeros((n, Q))
    for i, lin in enumerate(kept_lins):
        W, sand = w_fn(lin)
        sol = solve_with_precision(P, lin, W, sandwich_Sp=sand, n_gn=n_gn)
        alphas[i] = sol["alpha"]
        c_diags[i] = np.diag(sol["C_id"])
        mhats[i] = meas_val(P, sol["alpha"])
        msds[i] = meas_sd(P, sol["alpha"], sol["C_id"])

    diffs, z_diffs = [], []
    by_pid = collections.defaultdict(list)
    for idx, pid in enumerate(kept_pids):
        by_pid[int(pid)].append(idx)
    for _, idxs in by_pid.items():
        for i_a in range(len(idxs)):
            for i_b in range(i_a + 1, len(idxs)):
                a, b = idxs[i_a], idxs[i_b]
                dm = mhats[a] - mhats[b]
                sp = np.sqrt(msds[a] ** 2 + msds[b] ** 2)
                diffs.append(dm)
                z_diffs.append(dm / sp)
    diffs = np.array(diffs)
    z_diffs = np.array(z_diffs)

    hit90 = np.abs(z_diffs) <= Z90
    joint_hit = (np.abs(z_diffs[:, :4]) <= Z90_JOINT4).all(axis=1)
    rep_rmse_mm = 1e3 * np.sqrt(np.mean(diffs ** 2, axis=0) / 2.0)
    pred_sd_mm = 1e3 * np.sqrt(np.mean(msds ** 2, axis=0))
    rms_z = np.sqrt(np.mean(z_diffs ** 2, axis=0))
    mad_z = np.median(np.abs(z_diffs), axis=0) / 0.67448975

    icc_meas = icc_oneway(mhats, kept_pids)
    icc_id = icc_oneway(alphas, kept_pids)
    pdi_id = np.mean(c_diags, axis=0) / (ID_SD ** 2)
    rel_bayes = 1.0 - pdi_id
    rho_icc_rel = float(stats.spearmanr(icc_id, rel_bayes).statistic)

    return dict(
        n_pairs=int(len(diffs)),
        hit90={nm: float(hit90[:, j].mean()) for j, nm in enumerate(ALL_MEAS_NAMES)},
        hit90_outer_mean=float(hit90[:, :4].mean()),
        joint_hit90_outer=float(joint_hit.mean()),
        rms_z={nm: float(rms_z[j]) for j, nm in enumerate(ALL_MEAS_NAMES)},
        rms_z_outer_mean=float(rms_z[:4].mean()),
        mad_z={nm: float(mad_z[j]) for j, nm in enumerate(ALL_MEAS_NAMES)},
        mad_z_outer_mean=float(mad_z[:4].mean()),
        rep_rmse_mm={nm: float(rep_rmse_mm[j]) for j, nm in enumerate(ALL_MEAS_NAMES)},
        rep_rmse_outer_mm=float(np.sqrt(np.mean(rep_rmse_mm[:4] ** 2))),
        pred_sd_mm={nm: float(pred_sd_mm[j]) for j, nm in enumerate(ALL_MEAS_NAMES)},
        pred_sd_outer_mm=float(np.sqrt(np.mean(pred_sd_mm[:4] ** 2))),
        icc_meas={nm: float(icc_meas[j]) for j, nm in enumerate(ALL_MEAS_NAMES)},
        icc_outer_mean=float(icc_meas[:4].mean()),
        icc_id=icc_id.tolist(),
        rel_bayes_id=rel_bayes.tolist(),
        icc_id_summary=dict(
            ge_075=int(np.sum(icc_id >= 0.75)),
            ge_050=int(np.sum(icc_id >= 0.50)),
            lt_020=int(np.sum(icc_id < 0.20)),
            med_all=float(np.median(icc_id)),
            med_head=float(np.median(icc_id[:170])),
            med_eyes=float(np.median(icc_id[170:173])),
            med_teeth=float(np.median(icc_id[173:253])),
            spearman_with_1_minus_pdi=rho_icc_rel,
        ),
    )


def render_report_and_figure(report: dict):
    eb = report["ffhq_eb"]
    S = report["lfw_e2"]["methods"]
    order = ["naive", "gnm_style", "temp_ml", "reg_diag_eb",
             "gls_eb_global", "gls_eb_reg", "sandwich_eb"]
    short = {
        "naive": "Naive (1/σ̂²)",
        "gnm_style": "GNM pwr=0.25",
        "temp_ml": "Temp ML (FFHQ)",
        "reg_diag_eb": "RegDiag EB (FFHQ)",
        "gls_eb_global": "Global EB GLS (FFHQ)",
        "gls_eb_reg": "Reg+Corr EB GLS (FFHQ)",
        "sandwich_eb": "Sandwich EB (FFHQ)",
    }

    lines = [
        "# Real-Data Label-Free EB (FFHQ) & Multi-Photo E2 / ICC Audit (LFW)",
        "",
        f"GNM Head v4 (`commit 69a73d4`, `L={report['n_landmarks']}` non-eyeball landmarks, "
        f"`{report['n_excluded_eye']}` gaze-joint eyeball landmarks excluded, `K_id=253`, `K_ex=383`) · `GLR edge_xxs` · "
        f"FFHQ unlabeled EB `n_eb={eb['n_eb']}` (converged {eb['n_converged']}/{eb['n_eb']}) · "
        f"LFW E2 kept `{report['lfw_e2']['n_kept_images']}/{report['lfw_e2']['n_total_images']}` images across "
        f"`{report['lfw_e2']['n_kept_identities']}` identities (`{report['lfw_e2']['n_pairs']}` within-person pairs).",
        "",
        "> **Scope caveat (R2-M2):** Repeated-measures E2 validates cross-photo variance calibration, repeatability, and component identifiability (ICC), NOT shared prior-shrinkage bias (which requires 3D ground truth).",
        "",
        "> **Eyeball exclusion note:** `skinning_weights` in `gnm_head_v4.npz` shows the 16 `eyes` sclera landmarks are 100% bound to the `left_eye`/`right_eye` joints (`[0, 0, 0.5, 0.5]`), which our simplified NumPy fitter holds fixed at zero. Excluding them isolates unconfounded head/face/intraoral residual structure (for reference, the prior full-729 run gave `eyes: 5.97`, `rho=0.972, ell=5.98 cm`, `ok=False` at `maxiter=30`, and LFW `gls_eb_reg` `repRMSE=1.99 mm`, `sandwich_eb` `hit90=0.924` with `outer_eye_dist` over-inflated to `1.00`).",
        "",
        "## Part A: Label-Free Empirical Bayes Estimates on Real FFHQ",
        "",
        f"- `eb_temp`: `τ_ML = {eb['eb_temp']['tau_ml']:.3f}` (nfev={eb['eb_temp']['nfev']}, ok={eb['eb_temp']['success']}, bounds={eb['eb_temp']['bound_hits']})",
        f"- `eb_reg_diag`: `" + ", ".join(f"{n}:{v:.2f}" for n, v in zip(REGION_NAMES, eb["eb_reg_diag"]["s_reg"])) + f"` (ok={eb['eb_reg_diag']['success']}, bounds={eb['eb_reg_diag']['bound_hits']})",
        f"- `eb_global`: `s = {eb['eb_global']['s']:.3f}`, `ρ = {eb['eb_global']['rho']:.3f}`, `ℓ = {eb['eb_global']['ell_cm']:.2f} cm` (nfev={eb['eb_global']['nfev']}, ok={eb['eb_global']['success']}, bounds={eb['eb_global']['bound_hits']})",
        f"- `eb_reg`: `ρ = {eb['eb_reg']['rho']:.3f}`, `ℓ = {eb['eb_reg']['ell_cm']:.2f} cm` (nfev={eb['eb_reg']['nfev']}, ok={eb['eb_reg']['success']}, bounds={eb['eb_reg']['bound_hits']})",
        f"  - `s_r`: `" + ", ".join(f"{n}:{v:.2f}" for n, v in zip(REGION_NAMES, eb["eb_reg"]["s_reg"])) + "`",
        "",
        "## Part B: Zero-Label Transfer to LFW Multi-Photo E2 (Outer-4 + Dental Arch)",
        "",
        "| Method | P(\\|z_diff\\|≤1.645) | Joint-4 hit | rms(z_diff) | MAD(z_diff) | Repeat RMSE (mm) | Pred sd (mm) | Outer-4 ICC | Dental ICC | Head ICC med | Teeth ICC med | ID comps ICC≥0.50 / ≥0.75 |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|",
    ]
    for k in order:
        r = S[k]
        ic = r["icc_id_summary"]
        lines.append(
            f"| **{short[k]}** | {r['hit90_outer_mean']:.3f} | {r['joint_hit90_outer']:.3f} | "
            f"{r['rms_z_outer_mean']:.2f} | {r['mad_z_outer_mean']:.2f} | "
            f"{r['rep_rmse_outer_mm']:.2f} | {r['pred_sd_outer_mm']:.2f} | "
            f"{r['icc_outer_mean']:.3f} | {r['icc_meas']['dental_arch_width']:.3f} | "
            f"{ic['med_head']:.3f} | {ic['med_teeth']:.3f} | "
            f"{ic['ge_050']} / {ic['ge_075']} (<0.20: {ic['lt_020']}) |"
        )
    lines += ["", "### Per-Measurement Breakdown (`naive` vs `gls_eb_reg` vs `sandwich_eb`)", "",
              "| Measurement | Naive hit90 / rms_z / RMSE / ICC | Reg+Corr EB hit90 / rms_z / RMSE / ICC | Sandwich EB hit90 / rms_z / RMSE / ICC |",
              "|---|---|---|---|"]
    for nm in ALL_MEAS_NAMES:
        row_c = []
        for k in ("naive", "gls_eb_reg", "sandwich_eb"):
            r = S[k]
            row_c.append(f"{r['hit90'][nm]:.2f} / {r['rms_z'][nm]:.2f} / {r['rep_rmse_mm'][nm]:.2f} mm / {r['icc_meas'][nm]:.2f}")
        lines.append(f"| `{nm}` | " + " | ".join(row_c) + " |")

    ic_eb = S["gls_eb_reg"]["icc_id_summary"]
    ic_nv = S["naive"]["icc_id_summary"]
    lines += [
        "",
        "### 253-Component Effective Identifiability (`gls_eb_reg` vs `naive`)",
        "",
        f"- `gls_eb_reg`: `{ic_eb['ge_075']}/253` components with ICC≥0.75, `{ic_eb['ge_050']}/253` with ICC≥0.50, `{ic_eb['lt_020']}/253` with ICC<0.20; block medians: `head={ic_eb['med_head']:.3f}`, `eyes={ic_eb['med_eyes']:.3f}`, `teeth={ic_eb['med_teeth']:.3f}`; Spearman(`ICC_k`, `1 - PDI_k`) = `{ic_eb['spearman_with_1_minus_pdi']:+.3f}`.",
        f"- `naive`: `{ic_nv['ge_075']}/253` ICC≥0.75, `{ic_nv['ge_050']}/253` ICC≥0.50, `{ic_nv['lt_020']}/253` ICC<0.20; Spearman(`ICC_k`, `1 - PDI_k`) = `{ic_nv['spearman_with_1_minus_pdi']:+.3f}`.",
        "",
    ]
    md_path = RESULTS / "real_e2_lfw.md"
    md_path.write_text("\n".join(lines))

    plt.rcParams.update({"font.size": 9.5, "axes.spines.top": False, "axes.spines.right": False, "figure.dpi": 160})
    fig, axes = plt.subplots(1, 2, figsize=(12.2, 4.4), constrained_layout=True)

    ax = axes[0]
    xp = np.arange(len(order))
    short_x = ["Naive", "GNM\n0.25", "Temp\nML", "Reg\nDiag", "Glob\nEB", "Reg+\nCorr", "Sand\nEB"]
    cols = ["#7f7f7f", "#8c564b", "#bcbd22", "#17becf", "#ff7f0e", "#1f77b4", "#9467bd"]
    hits = [S[k]["hit90_outer_mean"] for k in order]
    rmses = [S[k]["rep_rmse_outer_mm"] for k in order]
    bars = ax.bar(xp, hits, width=0.58, color=cols, alpha=0.86, label="Cross-photo P(|z_diff|≤1.645)")
    ax.axhline(0.90, color="black", ls="--", lw=1.1, label="Nominal 0.90")
    for b, h in zip(bars, hits):
        ax.text(b.get_x() + b.get_width() / 2, h + 0.02, f"{h:.2f}", ha="center", va="bottom", fontsize=8)
    ax.set_ylim(0, 1.24)
    ax.set_xticks(xp)
    ax.set_xticklabels(short_x, fontsize=8.2)
    ax.set_ylabel("Empirical 90% pair-diff coverage (outer-4)")
    ax.set_title(f"A. LFW multi-photo calibration & repeatability\n(713 non-eyeball lm, zero-label FFHQ EB, edge_xxs)")
    ax2 = ax.twinx()
    ax2.spines["top"].set_visible(False)
    ax2.plot(xp, rmses, color="#d62728", marker="o", lw=1.8, ms=5.5, label="Repeatability RMSE (mm)")
    ax2.set_ylabel("Repeatability RMSE (mm)", color="#d62728")
    ax2.tick_params(axis="y", labelcolor="#d62728")
    ax2.set_ylim(0, max(rmses) * 1.48)
    h1, l1 = ax.get_legend_handles_labels()
    h2, l2 = ax2.get_legend_handles_labels()
    ax.legend(h1 + h2, l1 + l2, fontsize=7.4, frameon=False, loc="upper left", ncol=2)

    ax = axes[1]
    icc_arr = np.array(S["gls_eb_reg"]["icc_id"])
    rel_arr = np.array(S["gls_eb_reg"]["rel_bayes_id"])
    idx = np.arange(len(icc_arr))
    ax.plot(idx, rel_arr, color="#ff7f0e", lw=1.3, alpha=0.85, label="Theoretical reliability (1 − PDI)")
    ax.scatter(idx, icc_arr, s=11, color="#1f77b4", alpha=0.75, label="Empirical LFW ICC(1,1) (gls_eb_reg)")
    ax.axvline(169.5, color="#555555", ls=":", lw=1.1)
    ax.axvline(172.5, color="#555555", ls=":", lw=1.1)
    ax.axhline(0.50, color="#888888", ls="--", lw=0.9)
    ax.text(80, 0.96, "Head (0–169)", ha="center", fontsize=8, color="#333333")
    ax.text(212, 0.96, "Teeth (173–252)", ha="center", fontsize=8, color="#333333")
    ax.text(171, -0.15, "Eyes", ha="center", fontsize=7.2, color="#333333")
    ax.set_xlim(-2, 255)
    ax.set_ylim(-0.20, 1.05)
    ax.set_xlabel("GNM Head v4 identity component index (k = 0..252)")
    ax.set_ylabel("Reliability / ICC(1,1)")
    ax.set_title(f"B. Identifiability across 253 identity modes\n"
                 f"(Spearman r={ic_eb['spearman_with_1_minus_pdi']:+.2f}; ≥0.50: {ic_eb['ge_050']}/253)")
    ax.legend(fontsize=7.8, frameon=False, loc="lower left")

    fig_path = RESULTS / "real_e2_lfw.png"
    fig.savefig(fig_path, bbox_inches="tight")
    print(f"wrote {md_path} and {fig_path}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-eb", type=int, default=35)
    args = ap.parse_args()

    P = load_problem()
    act = P["active_mask"]
    glr_ffhq = np.load(RESULTS / "ffhq_glr_edge_xxs.npz")
    glr_lfw = np.load(RESULTS / "lfw_glr_edge_xxs.npz")
    manifest_lfw = json.loads((LFW_DIR / "manifest.json").read_text())["items"]

    print(f"=== Part A: Fitting {args.n_eb} real FFHQ images (L={P['L']} non-eyeball, excl {P['n_excluded_eye']} eye lm) ===", flush=True)
    t0 = time.perf_counter()
    ffhq_lins = []
    for i in range(args.n_eb):
        y = glr_ffhq["coords_roi"][i, act].astype(np.float64)
        sig = glr_ffhq["sigmas_roi"][i, act].astype(np.float64)
        ffhq_lins.append(fit_bayes_marquardt(P, y, sig))
    ffhq_rmses = np.array([x["hm_rmse"] for x in ffhq_lins])
    conv_ffhq = [x for x in ffhq_lins if x["hm_rmse"] < 2.0]
    print(f"FFHQ warm-start done in {time.perf_counter()-t0:.1f}s | converged (<2px): "
          f"{len(conv_ffhq)}/{args.n_eb} | p50={np.median(ffhq_rmses):.2f}px max={ffhq_rmses.max():.2f}px", flush=True)

    t0 = time.perf_counter()
    eb_temp = fit_eb(P, conv_ffhq, per_region=False, with_corr=False, maxiter=30)
    eb_reg_diag = fit_eb(P, conv_ffhq, per_region=True, with_corr=False,
                         init_s=eb_temp["s_reg"], maxiter=40)
    eb_global = fit_eb(P, conv_ffhq, per_region=False, with_corr=True,
                       init_s=eb_temp["s_reg"], maxiter=50)
    eb_reg = fit_eb(P, conv_ffhq, per_region=True, with_corr=True,
                    init_s=eb_reg_diag["s_reg"],
                    init_corr=(eb_global["rho"], eb_global["ell"]), maxiter=100)
    t_eb = time.perf_counter() - t0
    print(f"Real FFHQ EB done in {t_eb:.1f}s:", flush=True)
    print(f"  eb_temp    : tau_ml={eb_temp['s_reg'][0]:.3f} nfev={eb_temp['nfev']} ok={eb_temp['success']} bounds={eb_temp['bound_hits']}")
    print(f"  eb_reg_diag: " + " ".join(f"{n}:{v:.2f}" for n, v in zip(REGION_NAMES, eb_reg_diag["s_reg"])) + f" bounds={eb_reg_diag['bound_hits']}")
    print(f"  eb_global  : s={eb_global['s_reg'][0]:.3f} rho={eb_global['rho']:.3f} ell={eb_global['ell']*100:.2f}cm nfev={eb_global['nfev']} ok={eb_global['success']} bounds={eb_global['bound_hits']}")
    print(f"  eb_reg     : rho={eb_reg['rho']:.3f} ell={eb_reg['ell']*100:.2f}cm nfev={eb_reg['nfev']} ok={eb_reg['success']} bounds={eb_reg['bound_hits']}")
    print(f"    s_r      : " + " ".join(f"{n}:{v:.2f}" for n, v in zip(REGION_NAMES, eb_reg["s_reg"])), flush=True)

    n_lfw = glr_lfw["coords_roi"].shape[0]
    print(f"\n=== Part B: Fitting {n_lfw} real LFW images ===", flush=True)
    t0 = time.perf_counter()
    lfw_lins = []
    for i in range(n_lfw):
        y = glr_lfw["coords_roi"][i, act].astype(np.float64)
        sig = glr_lfw["sigmas_roi"][i, act].astype(np.float64)
        lfw_lins.append(fit_bayes_marquardt(P, y, sig))
    t_lfw_lin = time.perf_counter() - t0
    lfw_rmses = np.array([x["hm_rmse"] for x in lfw_lins])
    keep_mask = lfw_rmses <= 2.5
    pids_all = glr_lfw["person_ids"]
    cnt_by_pid = collections.Counter(int(p) for p, ok in zip(pids_all, keep_mask) if ok)
    valid_pids = {p for p, c in cnt_by_pid.items() if c >= 2}
    kept_idx = [i for i in range(n_lfw) if keep_mask[i] and int(pids_all[i]) in valid_pids]
    print(f"LFW warm-start done in {t_lfw_lin:.1f}s | RMSE p50={np.median(lfw_rmses):.2f}px "
          f"p90={np.percentile(lfw_rmses,90):.2f}px max={lfw_rmses.max():.2f}px | "
          f"kept={len(kept_idx)}/{n_lfw} images across {len(valid_pids)} identities", flush=True)

    kept_order = sorted(kept_idx, key=lambda idx: lfw_rmses[idx])
    for idx, tag in [(kept_order[len(kept_order) // 2], "median"), (kept_order[-1], "worst")]:
        y_img = glr_lfw["coords_img"][idx, act].astype(np.float64)
        y_roi = glr_lfw["coords_roi"][idx, act].astype(np.float64)
        sc = float(glr_lfw["roi_scales"][idx])
        orig = y_img[0] - y_roi[0] / sc
        save_overlay(LFW_DIR / manifest_lfw[idx]["local_name"], y_roi, lfw_lins[idx]["pred"],
                     sc, orig, RESULTS / f"lfw_fit_{tag}.png",
                     f"{tag} rmse={lfw_rmses[idx]:.2f}px")

    kept_lins = [lfw_lins[i] for i in kept_idx]
    kept_pids = pids_all[kept_idx]

    def diag_w(mult_fn):
        return lambda lin: (np.repeat(1.0 / np.maximum(mult_fn(lin), 0.1) ** 2, 2), None)

    def gnm_w(lin):
        raw = 1.0 / np.maximum(lin["sig"], 0.15) ** 2
        w = (raw / np.median(raw)) ** 0.25
        w *= np.median(raw) / np.median(w)
        return np.repeat(w, 2), None

    def eb_w(par):
        def fn(lin):
            Sp = build_cov_from_params(lin["sig"], P["reg_of"], P["Dist"],
                                       par["s_reg"], par["rho"], par["ell"])
            return inv_sp_to_W(Sp), None
        return fn

    def sandwich_w(lin):
        W = np.repeat(1.0 / np.maximum(lin["sig"], 0.15) ** 2, 2)
        Sp = build_cov_from_params(lin["sig"], P["reg_of"], P["Dist"],
                                   eb_reg["s_reg"], eb_reg["rho"], eb_reg["ell"])
        return W, Sp

    specs = [
        ("naive", diag_w(lambda lin: lin["sig"]), 0),
        ("gnm_style", gnm_w, 3),
        ("temp_ml", diag_w(lambda lin: eb_temp["s_reg"][0] * lin["sig"]), 3),
        ("reg_diag_eb", diag_w(lambda lin: eb_reg_diag["s_reg"][P["reg_of"]] * lin["sig"]), 3),
        ("gls_eb_global", eb_w(eb_global), 3),
        ("gls_eb_reg", eb_w(eb_reg), 3),
        ("sandwich_eb", sandwich_w, 0),
    ]
    t0 = time.perf_counter()
    methods_out = {}
    for name, fn, ngn in specs:
        ts = time.perf_counter()
        r = evaluate_lfw(P, kept_lins, kept_pids, fn, ngn)
        methods_out[name] = r
        ic = r["icc_id_summary"]
        print(f"  {name:14s} ({time.perf_counter()-ts:.1f}s) | hit90={r['hit90_outer_mean']:.3f} "
              f"jhit={r['joint_hit90_outer']:.3f} rms_z={r['rms_z_outer_mean']:.2f} mad_z={r['mad_z_outer_mean']:.2f} "
              f"repRMSE={r['rep_rmse_outer_mm']:.2f}mm predSD={r['pred_sd_outer_mm']:.2f}mm "
              f"ICC_out={r['icc_outer_mean']:.3f} ID(>=0.5/0.75)={ic['ge_050']}/{ic['ge_075']} "
              f"rho_PDI={ic['spearman_with_1_minus_pdi']:+.3f}", flush=True)
    t_eval = time.perf_counter() - t0

    report = dict(
        gnm_commit="69a73d4",
        glr_preset="edge_xxs",
        n_landmarks=P["L"],
        n_excluded_eye=P["n_excluded_eye"],
        region_names=list(REGION_NAMES),
        ffhq_eb=dict(
            n_eb=args.n_eb,
            n_converged=len(conv_ffhq),
            rmse_p50_px=float(np.median(ffhq_rmses)),
            rmse_max_px=float(ffhq_rmses.max()),
            eb_time_s=t_eb,
            eb_temp=dict(tau_ml=float(eb_temp["s_reg"][0]), nfev=eb_temp["nfev"],
                         success=eb_temp["success"], bound_hits=eb_temp["bound_hits"]),
            eb_reg_diag=dict(s_reg=[float(x) for x in eb_reg_diag["s_reg"]], nfev=eb_reg_diag["nfev"],
                             success=eb_reg_diag["success"], bound_hits=eb_reg_diag["bound_hits"]),
            eb_global=dict(s=float(eb_global["s_reg"][0]), rho=eb_global["rho"],
                           ell_cm=eb_global["ell"] * 100.0, nfev=eb_global["nfev"],
                           success=eb_global["success"], bound_hits=eb_global["bound_hits"]),
            eb_reg=dict(s_reg=[float(x) for x in eb_reg["s_reg"]], rho=eb_reg["rho"],
                        ell_cm=eb_reg["ell"] * 100.0, nfev=eb_reg["nfev"],
                        success=eb_reg["success"], bound_hits=eb_reg["bound_hits"]),
        ),
        lfw_e2=dict(
            n_total_images=n_lfw,
            n_kept_images=len(kept_idx),
            n_kept_identities=len(valid_pids),
            n_pairs=methods_out["naive"]["n_pairs"],
            lfw_rmse_p50_px=float(np.median(lfw_rmses)),
            lfw_rmse_p90_px=float(np.percentile(lfw_rmses, 90)),
            lfw_rmse_max_px=float(lfw_rmses.max()),
            eval_time_s=t_eval,
            methods=methods_out,
        ),
    )
    out_json = RESULTS / "real_e2_lfw.json"
    out_json.write_text(json.dumps(report, indent=1))
    print(f"wrote {out_json}", flush=True)
    render_report_and_figure(report)


if __name__ == "__main__":
    main()
