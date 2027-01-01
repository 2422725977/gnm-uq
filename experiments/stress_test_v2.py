# /// script
# requires-python = ">=3.12"
# dependencies = ["numpy", "scipy"]
# ///
"""Empirically anchored nonlinear stress-test (v2) for GNM Head UQ.

Anchored directly on results/real_residuals_ffhq_v3.json (GLR edge_xxs, 200/200
converged FFHQ images):
  - All 729 real GLR landmark vertices, partitioned into 8 disjoint regions:
      0 eyes (16), 1 upper_lip (35), 2 lower_lip (37), 3 teeth (22),
      4 tongue (66), 5 ears (30), 6 hockey_mask (329), 7 outer_skin (194)
  - Full nonlinear perspective camera with per-image pose (yaw/pitch/roll),
    focal length LogNormal(log 1300, 0.18), identity (253), expression (383).
  - Joint Hessian (643x643) Laplace posterior marginalized to identity (253)
    for delta-method facial measurement variances (addresses R1-M3).
  - Per-image heteroscedastic sigma_hat_i matching empirical region medians.
  - Mouth-open / mouth-closed visibility indicator (50/50) so intraoral
    (teeth/tongue) observations are only active when visible (R2-m2).
  - Three regimes:
      R1 short_range_t5  : ell=0.8 cm, rho=0.48, inverted regional sigma_hat,
                           multivariate Student-t (df=5).
      R2 occlusion_patch : R1 + random contiguous patch occlusion (3x noise,
                           1.5x sigma_hat, ell=2.5 cm, rho=0.62) + unmodeled
                           per-region rigid shifts (0.35 px).
      R3 prior_shift_bias: R1 + heavy-tailed identity prior (t_5, unit var) +
                           shared systematic 2D shift bias (0.4 px along +x/+y
                           on nasal/lip landmarks for 50% of faces).

Methods (label requirements explicitly marked):
  naive          1/sigma_hat^2 diagonal weights (no labels for raw)
  gnm_style      power=0.25 tempered weights, median-matched (no labels for raw)
  temp_ml        global tau by per-image marginal ML (no labels)
  temp_cov       global tau tuned on fit labeled set for 90% mean raw cov (labels)
  reg_diag_eb    8 per-region scales s_r, NO spatial corr, marginal ML (no labels)
  gls_eb_global  global (s, rho, ell), marginal ML (no labels)
  gls_eb_reg     8 per-region scales s_r + (rho, ell), marginal ML (no labels)
  sandwich_eb    naive MAP + Godambe sandwich using label-free Sigma_hat (no labels)
  oracle         GLS with true covariance matrix (upper bound)
Every method is evaluated both raw and with split conformal (marginal 90% per
measurement AND simultaneous max-score joint 90% across the 4 outer metrics).
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import time

import numpy as np
from scipy import optimize, stats
from scipy.linalg import lapack
from scipy.spatial.transform import Rotation

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
PX_CX, PX_CY = 224.0, 224.0
Z90 = 1.6448536269514722
NOMINAL_LEVELS = (0.50, 0.60, 0.70, 0.80, 0.90, 0.95)
REGION_NAMES = ("eyes", "upper_lip", "lower_lip", "teeth", "tongue",
                "ears", "hockey_mask", "outer_skin")
# Empirical v3 median sigma_hat (px, 448x448 ROI) and inverted true multipliers m_r
# so sigma_true = m_r * sigma_hat (eyes under-confident >1; skin/lips over-confident <1).
REGION_SIG50 = np.array([0.60, 1.20, 1.22, 1.46, 1.36, 3.33, 1.45, 2.20])
REGION_TRUE_MULT = np.array([1.25, 0.35, 0.35, 0.50, 0.40, 0.45, 0.50, 0.55])

OUTER_MEAS = {
    "outer_eye_dist": (36, 45),
    "nose_width": (31, 35),
    "mouth_width": (48, 54),
    "face_height": (27, 8),
}
ALL_MEAS_NAMES = list(OUTER_MEAS.keys()) + ["dental_arch_width"]
ID_SD, EX_SD, LOGF_SD, LOGF_MEAN = 1.0, 0.40, 0.18, np.log(1300.0)
TOLERANCE_HALF_MM = 2.0  # eyewear/respirator fitting tolerance threshold


# ----------------------------------------------------------------------------- geometry
def load_problem():
    d = np.load(ROOT / "data" / "gnm_head_v4.npz")
    glr = np.load(RESULTS / "ffhq_glr_edge_xxs.npz")
    sp = np.loadtxt(ROOT / "data" / "head_sparse_68.txt")
    lm = glr["landmark_indices"]
    T_all = d["template_vertex_positions"].astype(np.float64)
    B_id_all = d["vertex_identity_basis"].astype(np.float64)
    B_ex_all = d["expression_basis"].astype(np.float64)
    names = [str(n) for n in d["vertex_group_names"]]
    G_all = d["vertex_groups"]

    T = T_all[lm]
    center = T.mean(0)
    Tc = T - center
    B_id = B_id_all[:, lm, :]
    B_ex = B_ex_all[:, lm, :]
    B_full = np.concatenate([B_id, B_ex], axis=0)
    G_lm = G_all[:, lm]

    reg_of = np.full(len(lm), 7, dtype=np.int32)  # default outer_skin
    assigned = np.zeros(len(lm), dtype=bool)
    for r, nm in enumerate(REGION_NAMES[:-1]):
        m = (G_lm[names.index(nm)] > 0.5) & (~assigned)
        reg_of[m] = r
        assigned |= m

    # Patch pools for R2 contiguous occlusion
    patch_names = ("nose_region", "left_cheek_region", "right_cheek_region",
                   "chin_region", "upper_lip_region")
    patches = [np.where(G_lm[names.index(pn)] > 0.5)[0] for pn in patch_names]
    rids = [i for i, n in enumerate(names) if n.endswith("_region")]
    memb = G_lm[rids]
    fine_reg = np.where(memb.max(0) > 0.5, memb.argmax(0), -1)

    # Measurements: m(alpha) = || c + Gm @ alpha ||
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
    # 5th GNM-specific intraoral measurement: upper dental arch width
    ut = np.where(G_lm[names.index("upper_teeth_and_gums")] > 0.5)[0]
    ul_v, ur_v = lm[ut[np.argmin(T[ut, 0])]], lm[ut[np.argmax(T[ut, 0])]]
    mc.append(T_all[ul_v] - T_all[ur_v])
    mG.append(B_id_all[:, ul_v].T - B_id_all[:, ur_v].T)
    mc, mG = np.array(mc), np.array(mG)

    # Regional basis subsets for Prior Dominance Index (on all mesh vertices of each group)
    pdi_groups = {}
    for gname in ("hockey_mask", "eyes", "teeth", "tongue"):
        gm = np.where(G_all[names.index(gname)] > 0.5)[0]
        # Subsample up to 80 vertices evenly for fast trace computation
        if len(gm) > 80:
            gm = gm[np.linspace(0, len(gm) - 1, 80, dtype=int)]
        Bg = B_id_all[:, gm, :]  # (253, m, 3)
        pdi_groups[gname] = dict(B=Bg, prior_tr=float(np.sum(Bg ** 2)))

    K_id, K_ex = B_id.shape[0], B_ex.shape[0]
    K = K_id + K_ex
    # Diagonal prior precision for MAP (flat on pose, soft on log_f, matched on id/ex)
    prior_map = np.empty(7 + K)
    prior_map[:6] = 1e-4
    prior_map[6] = 1.0 / (0.5 ** 2)
    prior_map[7:7 + K_id] = 1.0 / (ID_SD ** 2)
    prior_map[7 + K_id:] = 1.0 / (EX_SD ** 2)
    # Well-conditioned prior precision for Laplace marginal likelihood (REML-like)
    prior_ml = prior_map.copy()
    prior_ml[:3] = 4.0   # ~0.5 rad
    prior_ml[3:6] = 25.0  # ~0.2 m

    return dict(
        T=T, Tc=Tc, center=center, B_full=B_full,
        B_flat=B_full.reshape(K, -1).T,
        K_id=K_id, K_ex=K_ex, K=K, L=len(lm),
        reg_of=reg_of, fine_reg=fine_reg, patches=patches,
        Dist=np.linalg.norm(T[:, None] - T[None], axis=-1),
        mc=mc, mG=mG, pdi_groups=pdi_groups,
        prior_map=prior_map, prior_ml=prior_ml,
        inv_prior_ml=1.0 / prior_ml,
        intraoral_mask=np.isin(reg_of, [3, 4]),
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


def interleave(Sp: np.ndarray) -> np.ndarray:
    n = Sp.shape[0]
    S = np.zeros((2 * n, 2 * n))
    S[0::2, 0::2] = Sp
    S[1::2, 1::2] = Sp
    return S


def se_kernel(D: np.ndarray, ell: float) -> np.ndarray:
    return np.exp(-0.5 * (D / ell) ** 2)


# ----------------------------------------------------------------------------- simulation
def sample_dataset(P: dict, n: int, regime: str, rng: np.random.Generator):
    L, K_id, K_ex = P["L"], P["K_id"], P["K_ex"]
    D = P["Dist"]
    R_base = np.diag([1.0, -1.0, -1.0])
    C_base = 0.52 * np.eye(L) + 0.48 * se_kernel(D, 0.008)
    C_occ = 0.38 * np.eye(L) + 0.62 * se_kernel(D, 0.025)
    df = 5.0
    t_scale = np.sqrt((df - 2.0) / df)

    imgs = []
    for _ in range(n):
        # Prior
        if regime == "R3_prior_shift_bias":
            a_raw = rng.standard_t(df, size=K_id) * t_scale
            if rng.random() < 0.5:
                a_raw[:5] += 0.35
            alpha = a_raw * ID_SD
        else:
            alpha = rng.standard_normal(K_id) * ID_SD
        delta = rng.standard_normal(K_ex) * EX_SD
        coef = np.concatenate([alpha, delta])
        yaw = rng.uniform(-25, 25)
        pitch = rng.uniform(-15, 15)
        roll = rng.uniform(-10, 10)
        R = Rotation.from_euler("ZYX", [roll, yaw, pitch], degrees=True).as_matrix() @ R_base
        log_f = float(LOGF_MEAN + LOGF_SD * rng.standard_normal())
        f = float(np.exp(log_f))
        z_dist = f / 1300.0 * rng.uniform(0.92, 1.08)
        t = np.array([rng.uniform(-0.02, 0.02), rng.uniform(-0.02, 0.02), z_dist])
        X = P["Tc"] + (P["B_flat"] @ coef).reshape(L, 3)
        y_clean, _, _ = project_pts(X, R, t, f)

        mouth_open = bool(rng.random() < 0.5)
        vis = np.ones(L, dtype=bool)
        if not mouth_open:
            vis[P["intraoral_mask"]] = False

        # Per-image heteroscedastic sigma_hat
        img_scale = float(np.exp(0.18 * rng.standard_normal()))
        sig_hat = REGION_SIG50[P["reg_of"]] * img_scale * np.exp(0.28 * rng.standard_normal(L))
        sig_true = sig_hat * REGION_TRUE_MULT[P["reg_of"]]

        # Noise covariance (base)
        occluded = False
        if regime == "R2_occlusion_patch" and rng.random() < 0.65:
            occluded = True
            patch = P["patches"][int(rng.integers(len(P["patches"])))]
            sig_hat = sig_hat.copy()
            sig_hat[patch] *= 1.5
            sig_true = sig_true.copy()
            sig_true[patch] *= 3.0
            # Blend correlation smoothly via block indicators
            in_p = np.zeros(L, dtype=bool)
            in_p[patch] = True
            pm = np.outer(in_p, in_p)
            C = np.where(pm, C_occ, C_base)
            # Ensure PSD via positive mixture on cross-block terms:
            # exact PSD: (1-in_p)(1-in_p)^T * C_base + in_p in_p^T * C_occ
            C = np.where(pm, C_occ, np.where(np.outer(~in_p, ~in_p), C_base, 0.0))
        else:
            C = C_base

        Sp = sig_true[:, None] * C * sig_true[None, :]
        if regime == "R2_occlusion_patch":
            fr = P["fine_reg"]
            for r_id in np.unique(fr[fr >= 0]):
                idx = np.where(fr == r_id)[0]
                Sp[np.ix_(idx, idx)] += 0.35 ** 2
        Sp += 1e-8 * np.eye(L)
        Lp = np.linalg.cholesky(Sp)
        # Multivariate Student-t (df=5) matching covariance exactly (x and y share scale g)
        g = rng.chisquare(df) / df
        err = np.stack([Lp @ rng.standard_normal(L), Lp @ rng.standard_normal(L)], axis=-1)
        err *= t_scale / np.sqrt(g)
        if regime == "R3_prior_shift_bias" and rng.random() < 0.5:
            # Shared systematic bias invisible to reprojection if detector+model shift together
            shift_mask = np.isin(P["reg_of"], [1, 2, 6])
            err[shift_mask, 0] += 0.40
            err[shift_mask, 1] += 0.25

        y_obs = y_clean + err
        imgs.append(dict(
            y=y_obs, sig_hat=sig_hat, vis=vis, mouth_open=mouth_open,
            occluded=occluded, yaw=float(yaw),
            R_true=R, t_true=t, log_f_true=log_f, coef_true=coef,
            alpha_true=alpha, Sp_true=Sp,
        ))
    return imgs


# ----------------------------------------------------------------------------- fitting
def build_cov_from_params(sig_hat: np.ndarray, reg_of: np.ndarray, D: np.ndarray,
                          s_reg: np.ndarray, rho: float, ell: float) -> np.ndarray:
    """Per-point covariance (L, L) = D_s^{1/2} [(1-rho)I + rho K_ell] D_s^{1/2}."""
    s = sig_hat * s_reg[reg_of]
    if rho <= 1e-8:
        return np.diag(s ** 2)
    C = (1.0 - rho) * np.eye(len(sig_hat)) + rho * se_kernel(D, ell)
    return s[:, None] * C * s[None, :]


def linearize_at_bayes(P: dict, imgs: list[dict], rng_init: np.random.Generator):
    """Run one clean Bayes MAP fit per image (from slightly perturbed pose) to obtain
    the nonlinear MAP point and Jacobian A_i (shared warm-start for all methods)."""
    out = []
    for im in imgs:
        # Perturbed starting pose so optimizer genuinely solves nonlinear pose+focal+shape
        dR = Rotation.from_rotvec(rng_init.normal(0, 0.06, 3)).as_matrix()
        R = dR @ im["R_true"]
        t = im["t_true"] + rng_init.normal(0, 0.008, 3)
        lf = float(LOGF_MEAN)
        c = np.zeros(P["K"])
        vis = im["vis"]
        w_lm = np.where(vis, 1.0 / np.maximum(im["sig_hat"], 0.15) ** 2, 0.0)
        w_vec = np.repeat(w_lm, 2)
        damp = 1e-2
        for _ in range(8):
            pred, J = fwd_and_jac(P, R, t, lf, c)
            r = (im["y"] - pred).reshape(-1)
            Jw = J * w_vec[:, None]
            H = J.T @ Jw + np.diag(P["prior_map"])
            gp = P["prior_map"] * np.concatenate([np.zeros(6), [lf - LOGF_MEAN], c])
            rhs = Jw.T @ r - gp
            cur = 0.5 * float(np.sum(w_vec * r * r) + P["prior_map"][6] * (lf - LOGF_MEAN) ** 2
                              + np.sum(P["prior_map"][7:] * c * c))
            ok = False
            for _ in range(6):
                step = np.linalg.solve(H + damp * np.diag(np.maximum(np.diag(H), 1e-6)), rhs)
                Rn = Rotation.from_rotvec(step[:3]).as_matrix() @ R
                tn = t + step[3:6]
                lfn = float(np.clip(lf + step[6], np.log(400), np.log(3500)))
                cn = c + step[7:]
                pn, Xc, _ = project_pts(P["Tc"] + (P["B_flat"] @ cn).reshape(P["L"], 3), Rn, tn, np.exp(lfn))
                if np.any(Xc[:, 2] < 0.05):
                    damp *= 10.0; continue
                rn = (im["y"] - pn).reshape(-1)
                val = 0.5 * float(np.sum(w_vec * rn * rn) + P["prior_map"][6] * (lfn - LOGF_MEAN) ** 2
                                  + np.sum(P["prior_map"][7:] * cn * cn))
                if val <= cur:
                    R, t, lf, c = Rn, tn, lfn, cn
                    damp = max(damp * 0.3, 1e-6)
                    ok = True
                    break
                damp *= 5.0
            if not ok or np.linalg.norm(step) < 5e-4:
                break
        pred, J = fwd_and_jac(P, R, t, lf, c)
        # Linearized residual around prior mean theta_0 = (R, t, LOGF_MEAN, 0, 0)
        dth = np.concatenate([np.zeros(6), [lf - LOGF_MEAN], c])
        r_lin = (im["y"] - pred).reshape(-1) + J @ dth
        # Precompute AP^-1A^T on visible coords only? Keep full 2L, mask in EB via slice
        vis2 = np.repeat(vis, 2)
        Jv = J[vis2]
        out.append(dict(
            R=R, t=t, lf=lf, c=c, pred=pred, J=J,
            # For fast EB marginal likelihood (visible coords only)
            vis_idx=np.where(vis)[0],
            vis2=vis2,
            rv=r_lin[vis2],
            APAt=(Jv * P["inv_prior_ml"][None, :]) @ Jv.T,
        ))
    return out


# ----------------------------------------------------------------------------- EB estimators
def fit_eb(P: dict, imgs: list[dict], lins: list[dict], *,
           per_region: bool, with_corr: bool, n_eb: int,
           init_s: np.ndarray | None = None,
           init_corr: tuple[float, float] | None = None,
           maxiter: int = 25) -> dict:
    """Per-image Gaussian marginal likelihood with analytic gradient (L-BFGS-B).

    Parameterization:
      per_region=False -> 1 log-scale (s)
      per_region=True  -> 8 log-scales (s_0 .. s_7)
      with_corr=True   -> + logit(rho) + log(ell_m)
    """
    n_s = len(REGION_NAMES) if per_region else 1
    sub_idx = np.arange(min(n_eb, len(imgs)))
    D = P["Dist"]
    reg_of = P["reg_of"]

    # Cache per-image visible sub-arrays
    cache = []
    for i in sub_idx:
        vi = lins[i]["vis_idx"]
        cache.append(dict(
            rv=lins[i]["rv"],
            APAt=lins[i]["APAt"],
            sig=imgs[i]["sig_hat"][vi],
            reg=reg_of[vi] if per_region else np.zeros(len(vi), dtype=np.int32),
            Dv=D[np.ix_(vi, vi)] if with_corr else None,
        ))

    def pack_loss_grad(th: np.ndarray):
        log_s = th[:n_s]
        s_reg = np.exp(log_s)
        if with_corr:
            u_rho, log_ell = th[n_s], th[n_s + 1]
            rho = 1.0 / (1.0 + np.exp(-np.clip(u_rho, -12, 12)))
            ell = float(np.exp(log_ell))
        else:
            rho, ell = 0.0, 0.01

        total = 0.0
        grad = np.zeros_like(th)
        for c in cache:
            m = len(c["sig"])
            sv = c["sig"] * s_reg[c["reg"]]
            if with_corr:
                K = se_kernel(c["Dv"], ell)
                C = (1.0 - rho) * np.eye(m) + rho * K
                Sp = sv[:, None] * C * sv[None, :]
            else:
                Sp = np.diag(sv ** 2)
            M = c["APAt"].copy()
            M[0::2, 0::2] += Sp
            M[1::2, 1::2] += Sp
            M[np.diag_indices_from(M)] += 1e-6
            cf, info = lapack.dpotrf(M, lower=1, overwrite_a=0)
            if info != 0:
                return 1e18, np.zeros_like(th)
            rv = c["rv"]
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
            # Contract the two diagonal blocks corresponding to Sp
            Gp = G[0::2, 0::2] + G[1::2, 1::2]
            if with_corr:
                # dSp/d(log s_k) = sum_{a,b} Gp_{ab} Sp_{ab} (1_{reg_a=k} + 1_{reg_b=k})
                #                = 2 * sum_{a: reg_a=k} (Gp * Sp).sum(axis=1)[a]
                gs = 2.0 * (Gp * Sp).sum(axis=1)
                if per_region:
                    np.add.at(grad[:n_s], c["reg"], gs)
                else:
                    grad[0] += float(gs.sum())
                # dSp/drho = sv sv^T * (K - I)
                dSp_drho = (sv[:, None] * (K - np.eye(m)) * sv[None, :])
                grad[n_s] += float(np.sum(Gp * dSp_drho)) * rho * (1.0 - rho)
                # dK/d(log ell) = K * (D/ell)^2
                dK_dl = K * (c["Dv"] / ell) ** 2
                dSp_dl = rho * sv[:, None] * dK_dl * sv[None, :]
                grad[n_s + 1] += float(np.sum(Gp * dSp_dl))
            else:
                gs = 2.0 * np.diag(Gp) * (sv ** 2)
                if per_region:
                    np.add.at(grad[:n_s], c["reg"], gs)
                else:
                    grad[0] += float(gs.sum())
        # Mild weakly-informative penalty to avoid boundary blowup
        reg_pen = 1e-2 * float(np.sum(log_s ** 2))
        grad[:n_s] += 2e-2 * log_s
        return total + reg_pen, grad

    x0 = np.zeros(n_s + (2 if with_corr else 0))
    if init_s is not None:
        x0[:n_s] = np.log(np.clip(init_s[:n_s] if per_region else np.array([init_s[0]]), 0.12, 9.0))
    bounds = [(np.log(0.1), np.log(10.0))] * n_s
    if with_corr:
        r0, e0 = init_corr if init_corr is not None else (0.5, 0.012)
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
    return dict(s_reg=s_reg, rho=rho, ell=ell, nfev=int(res.nfev),
                success=bool(res.success), nll=float(res.fun))


# ----------------------------------------------------------------------------- inference
def solve_with_precision(P: dict, im: dict, lin: dict, W_vis: np.ndarray,
                         *, sandwich_Sp: np.ndarray | None = None,
                         n_gn: int = 3) -> dict:
    """Nonlinear MAP update starting at Bayes warm-start using precision W_vis (2m, 2m)
    on visible coords, plus marginalized identity posterior covariance (253, 253)."""
    vi, vis2 = lin["vis_idx"], lin["vis2"]
    K_id = P["K_id"]
    R, t, lf, c = lin["R"].copy(), lin["t"].copy(), lin["lf"], lin["c"].copy()
    prior = P["prior_map"]
    yv = im["y"][vi].reshape(-1)
    is_diag = (W_vis.ndim == 1)

    for _ in range(n_gn):
        pred, J = fwd_and_jac(P, R, t, lf, c)
        Jv = J[vis2]
        rv = yv - pred[vi].reshape(-1)
        JW = (Jv * W_vis[:, None]) if is_diag else (W_vis @ Jv)
        H = Jv.T @ JW + np.diag(prior)
        gp = prior * np.concatenate([np.zeros(6), [lf - LOGF_MEAN], c])
        rhs = JW.T @ rv - gp
        step = np.linalg.solve(H + 1e-6 * np.diag(np.maximum(np.diag(H), 1.0)), rhs)
        # damped step acceptance
        cur_p = 0.5 * float(prior[6] * (lf - LOGF_MEAN) ** 2 + np.sum(prior[7:] * c * c))
        cur_d = 0.5 * float(np.sum(W_vis * rv * rv) if is_diag else rv @ (W_vis @ rv))
        cur = cur_d + cur_p
        accepted = False
        for alpha_s in (1.0, 0.5, 0.25):
            st = alpha_s * step
            Rn = Rotation.from_rotvec(st[:3]).as_matrix() @ R
            tn = t + st[3:6]
            lfn = float(np.clip(lf + st[6], np.log(400), np.log(3500)))
            cn = c + st[7:]
            pn, Xc, _ = project_pts(P["Tc"] + (P["B_flat"] @ cn).reshape(P["L"], 3), Rn, tn, np.exp(lfn))
            if np.any(Xc[:, 2] < 0.05):
                continue
            rnv = yv - pn[vi].reshape(-1)
            vd = 0.5 * float(np.sum(W_vis * rnv * rnv) if is_diag else rnv @ (W_vis @ rnv))
            vp = 0.5 * float(prior[6] * (lfn - LOGF_MEAN) ** 2 + np.sum(prior[7:] * cn * cn))
            if vd + vp <= cur + 1e-6:
                R, t, lf, c = Rn, tn, lfn, cn
                accepted = True
                break
        if not accepted or np.linalg.norm(step) < 1e-3:
            break

    _, J = fwd_and_jac(P, R, t, lf, c)
    Jv = J[vis2]
    JW = (Jv * W_vis[:, None]) if is_diag else (W_vis @ Jv)
    H = Jv.T @ JW + np.diag(prior)
    H_inv = np.linalg.inv(H)
    if sandwich_Sp is not None:
        # Godambe sandwich: H^-1 (J^T W Sigma_hat W J + P) H^-1
        # Here W is diagonal vector W_vis and sandwich_Sp is (m, m) per-point covariance
        JTW = Jv.T * W_vis[None, :]
        S_JTW = np.empty_like(JTW.T)
        S_JTW[0::2] = sandwich_Sp @ JTW.T[0::2]
        S_JTW[1::2] = sandwich_Sp @ JTW.T[1::2]
        J_meat = JTW @ S_JTW + np.diag(prior)
        Cov_full = H_inv @ J_meat @ H_inv
    else:
        Cov_full = H_inv
    id_sl = slice(7, 7 + K_id)
    C_id = Cov_full[id_sl, id_sl]
    return dict(alpha=c[:K_id], C_id=C_id)


def meas_val(P: dict, a: np.ndarray) -> np.ndarray:
    v = P["mc"] + np.einsum("qdk,k->qd", P["mG"], a)
    return np.linalg.norm(v, axis=1)


def meas_sd(P: dict, a_hat: np.ndarray, C_id: np.ndarray) -> np.ndarray:
    v = P["mc"] + np.einsum("qdk,k->qd", P["mG"], a_hat)
    u = v / np.linalg.norm(v, axis=1, keepdims=True)
    g = np.einsum("qd,qdk->qk", u, P["mG"])
    return np.sqrt(np.maximum(np.einsum("qk,kl,ql->q", g, C_id, g), 1e-12))


def gaussian_crps(err: np.ndarray, sd: np.ndarray) -> np.ndarray:
    z = err / sd
    return sd * (z * (2.0 * stats.norm.cdf(z) - 1.0) + 2.0 * stats.norm.pdf(z) - 1.0 / np.sqrt(np.pi))


def pdi_per_region(P: dict, C_id: np.ndarray) -> dict[str, float]:
    out = {}
    for g, info in P["pdi_groups"].items():
        B = info["B"].reshape(P["K_id"], -1)
        CB = C_id @ B
        post_tr = float(np.sum(B * CB))
        out[g] = post_tr / info["prior_tr"]
    # Also parameter-subspace PDI (separating head_000..169 from teeth_000..079!)
    d_id = np.diag(C_id) / (ID_SD ** 2)
    out["params_head_0_169"] = float(d_id[:170].mean())
    out["params_eyes_170_172"] = float(d_id[170:173].mean())
    out["params_teeth_173_252"] = float(d_id[173:253].mean())
    return out


def inv_sp_to_W(Sp_vis: np.ndarray) -> np.ndarray:
    L = np.linalg.cholesky(Sp_vis + 1e-8 * np.eye(len(Sp_vis)))
    Linv = np.linalg.solve(L, np.eye(len(Sp_vis)))
    return interleave(Linv.T @ Linv)


def evaluate_method(P: dict, name: str, imgs_fit: list[dict], lins_fit: list[dict],
                    imgs_cf: list[dict], lins_cf: list[dict],
                    imgs_te: list[dict], lins_te: list[dict],
                    w_fn, *, n_gn: int = 3) -> dict:
    def run_split(imgs, lins, need_pdi=False):
        Q = len(ALL_MEAS_NAMES)
        n = len(imgs)
        mhat = np.zeros((n, Q)); mtrue = np.zeros((n, Q)); sd = np.zeros((n, Q))
        pdi_open, pdi_closed = [], []
        for i, (im, lin) in enumerate(zip(imgs, lins)):
            W, sand = w_fn(im, lin)
            sol = solve_with_precision(P, im, lin, W, sandwich_Sp=sand, n_gn=n_gn)
            mhat[i] = meas_val(P, sol["alpha"])
            mtrue[i] = meas_val(P, im["alpha_true"])
            sd[i] = meas_sd(P, sol["alpha"], sol["C_id"])
            if need_pdi:
                p = pdi_per_region(P, sol["C_id"])
                (pdi_open if im["mouth_open"] else pdi_closed).append(p)
        return mhat, mtrue, sd, pdi_open, pdi_closed

    cf_h, cf_t, cf_s, _, _ = run_split(imgs_cf, lins_cf)
    te_h, te_t, te_s, pdi_o, pdi_c = run_split(imgs_te, lins_te, need_pdi=True)

    # Outer 4 measurements summary + dental arch width separately
    err_te = te_h - te_t
    abs_err = np.abs(err_te)
    z_te = abs_err / te_s
    hit90 = z_te <= Z90
    width90_mm = 2.0 * Z90 * 1e3 * te_s

    # NLL, CRPS, regression ECE (outer 4)
    nll = float(np.mean(0.5 * np.log(2 * np.pi * (1e3 * te_s[:, :4]) ** 2)
                        + 0.5 * ((1e3 * err_te[:, :4]) / (1e3 * te_s[:, :4])) ** 2))
    crps_mm = float(np.mean(1e3 * gaussian_crps(err_te[:, :4], te_s[:, :4])))
    ece = float(np.mean([
        abs(float(np.mean(z_te[:, :4] <= stats.norm.ppf(0.5 + 0.5 * lv))) - lv)
        for lv in NOMINAL_LEVELS
    ]))

    # Split conformal: per-measurement marginal 90% AND simultaneous joint 90% (outer 4)
    nc = len(imgs_cf)
    lev = min(1.0, np.ceil((nc + 1) * 0.90) / nc)
    scores_cf = np.abs(cf_h - cf_t) / cf_s
    q_marg = np.quantile(scores_cf, lev, axis=0, method="higher")
    hit_cf = abs_err <= q_marg[None, :] * te_s
    w_cf_mm = 2.0 * 1e3 * q_marg[None, :] * te_s
    # Joint conformal (max standardized residual across outer 4)
    q_joint = float(np.quantile(scores_cf[:, :4].max(axis=1), lev, method="higher"))
    hit_joint = bool_arr = (abs_err[:, :4] <= q_joint * te_s[:, :4]).all(axis=1)
    w_joint_mm = float(np.mean(2.0 * 1e3 * q_joint * te_s[:, :4]))

    # Conditional coverage (outer 4 mean) by pose and occlusion
    yaw = np.array([abs(im["yaw"]) for im in imgs_te])
    occ = np.array([im["occluded"] for im in imgs_te])
    cond = {}
    for lbl, m in [("frontal_lt10", yaw < 10.0), ("angled_ge15", yaw >= 15.0),
                   ("unoccluded", ~occ), ("occluded", occ)]:
        if m.sum() >= 5:
            cond[lbl] = dict(
                n=int(m.sum()),
                raw_cov=float(hit90[m, :4].mean()),
                cf_cov=float(hit_cf[m, :4].mean()),
                cf_w_mm=float(w_cf_mm[m, :4].mean()),
            )

    def avg_dict(lst):
        if not lst:
            return {}
        return {k: float(np.mean([x[k] for x in lst])) for k in lst[0]}

    return dict(
        raw=dict(
            cov90={n: float(hit90[:, j].mean()) for j, n in enumerate(ALL_MEAS_NAMES)},
            cov90_outer_mean=float(hit90[:, :4].mean()),
            joint_cov90_outer=float(hit90[:, :4].all(axis=1).mean()),
            width_mm={n: float(width90_mm[:, j].mean()) for j, n in enumerate(ALL_MEAS_NAMES)},
            width_outer_mm=float(width90_mm[:, :4].mean()),
            rmse_mm={n: float(1e3 * np.sqrt(np.mean(err_te[:, j] ** 2))) for j, n in enumerate(ALL_MEAS_NAMES)},
            rmse_outer_mm=float(1e3 * np.sqrt(np.mean(err_te[:, :4] ** 2))),
            nll=nll, crps_mm=crps_mm, ece=ece,
        ),
        conformal=dict(
            cov90={n: float(hit_cf[:, j].mean()) for j, n in enumerate(ALL_MEAS_NAMES)},
            cov90_outer_mean=float(hit_cf[:, :4].mean()),
            width_mm={n: float(w_cf_mm[:, j].mean()) for j, n in enumerate(ALL_MEAS_NAMES)},
            width_outer_mm=float(w_cf_mm[:, :4].mean()),
            joint_cov90_outer=float(hit_joint.mean()),
            joint_width_outer_mm=w_joint_mm,
            # Fraction of test images with calibrated 90% half-width <= 2.0 mm across all outer 4
            tol2mm_pass_outer=float((0.5 * w_cf_mm[:, :4] <= TOLERANCE_HALF_MM).all(axis=1).mean()),
            tol2mm_pass_mean=float((0.5 * w_cf_mm[:, :4] <= TOLERANCE_HALF_MM).mean()),
        ),
        conditional=cond,
        pdi_open=avg_dict(pdi_o),
        pdi_closed=avg_dict(pdi_c),
    )


def run_regime(P: dict, regime: str, seed: int, args) -> dict:
    rng = np.random.default_rng(10000 + seed * 100 + hash(regime) % 97)
    imgs_unl = sample_dataset(P, args.n_eb, regime, rng)
    imgs_fit = sample_dataset(P, args.n_fit, regime, rng)
    imgs_cf = sample_dataset(P, args.n_cf, regime, rng)
    imgs_te = sample_dataset(P, args.n_test, regime, rng)

    t0 = time.perf_counter()
    lins_unl = linearize_at_bayes(P, imgs_unl, rng)
    lins_fit = linearize_at_bayes(P, imgs_fit, rng)
    lins_cf = linearize_at_bayes(P, imgs_cf, rng)
    lins_te = linearize_at_bayes(P, imgs_te, rng)
    t_lin = time.perf_counter() - t0

    # Fit label-free EB models on unlabeled images
    t0 = time.perf_counter()
    eb_temp = fit_eb(P, imgs_unl, lins_unl, per_region=False, with_corr=False, n_eb=args.n_eb, maxiter=15)
    eb_reg_diag = fit_eb(P, imgs_unl, lins_unl, per_region=True, with_corr=False, n_eb=args.n_eb,
                         init_s=eb_temp["s_reg"], maxiter=20)
    eb_global = fit_eb(P, imgs_unl, lins_unl, per_region=False, with_corr=True, n_eb=args.n_eb,
                       init_s=eb_temp["s_reg"], maxiter=20)
    eb_reg = fit_eb(P, imgs_unl, lins_unl, per_region=True, with_corr=True, n_eb=args.n_eb,
                    init_s=eb_reg_diag["s_reg"],
                    init_corr=(eb_global["rho"], eb_global["ell"]), maxiter=25)
    t_eb = time.perf_counter() - t0

    # Tune global temperature tau_cov on labeled fit split (fast linearized step)
    def diag_w(tau_arr_fn):
        return lambda im, lin: (np.repeat(1.0 / np.maximum(tau_arr_fn(im, lin), 0.1) ** 2, 2), None)

    best_tau = (1e9, 1.0)
    # Precompute naive MAP cov-free? Fast 1-step solve per candidate on fit split
    for tau in np.exp(np.linspace(np.log(0.25), np.log(4.0), 17)):
        hits = []
        for im, lin in zip(imgs_fit, lins_fit):
            W = np.repeat(1.0 / np.maximum(tau * im["sig_hat"][lin["vis_idx"]], 0.1) ** 2, 2)
            sol = solve_with_precision(P, im, lin, W, n_gn=1)
            mh = meas_val(P, sol["alpha"])[:4]
            mt = meas_val(P, im["alpha_true"])[:4]
            sd = meas_sd(P, sol["alpha"], sol["C_id"])[:4]
            hits.append(np.abs(mh - mt) <= Z90 * sd)
        gap = abs(float(np.mean(hits)) - 0.90)
        if gap < best_tau[0]:
            best_tau = (gap, float(tau))
    tau_cov = best_tau[1]

    def gnm_w(im, lin):
        vi = lin["vis_idx"]
        raw = 1.0 / np.maximum(im["sig_hat"][vi], 0.15) ** 2
        w = (raw / np.median(raw)) ** 0.25
        w *= np.median(raw) / np.median(w)
        return np.repeat(w, 2), None

    def eb_w(par):
        def fn(im, lin):
            vi = lin["vis_idx"]
            Sp = build_cov_from_params(im["sig_hat"][vi], P["reg_of"][vi],
                                       P["Dist"][np.ix_(vi, vi)], par["s_reg"], par["rho"], par["ell"])
            return inv_sp_to_W(Sp), None
        return fn

    def sandwich_w(im, lin):
        vi = lin["vis_idx"]
        W = np.repeat(1.0 / np.maximum(im["sig_hat"][vi], 0.15) ** 2, 2)
        Sp = build_cov_from_params(im["sig_hat"][vi], P["reg_of"][vi],
                                   P["Dist"][np.ix_(vi, vi)], eb_reg["s_reg"], eb_reg["rho"], eb_reg["ell"])
        return W, Sp

    def oracle_w(im, lin):
        vi = lin["vis_idx"]
        return inv_sp_to_W(im["Sp_true"][np.ix_(vi, vi)]), None

    methods_spec = [
        ("naive", diag_w(lambda im, lin: im["sig_hat"][lin["vis_idx"]]), 0),
        ("gnm_style", gnm_w, 3),
        ("temp_ml", diag_w(lambda im, lin: eb_temp["s_reg"][0] * im["sig_hat"][lin["vis_idx"]]), 3),
        ("temp_cov", diag_w(lambda im, lin: tau_cov * im["sig_hat"][lin["vis_idx"]]), 3),
        ("reg_diag_eb", diag_w(lambda im, lin: eb_reg_diag["s_reg"][P["reg_of"][lin["vis_idx"]]] * im["sig_hat"][lin["vis_idx"]]), 3),
        ("gls_eb_global", eb_w(eb_global), 3),
        ("gls_eb_reg", eb_w(eb_reg), 3),
        ("sandwich_eb", sandwich_w, 0),
        ("oracle", oracle_w, 3),
    ]
    res = {}
    t_ev0 = time.perf_counter()
    for name, fn, ngn in methods_spec:
        res[name] = evaluate_method(P, name, imgs_fit, lins_fit, imgs_cf, lins_cf,
                                    imgs_te, lins_te, fn, n_gn=ngn)
    t_ev = time.perf_counter() - t_ev0
    return dict(
        methods=res,
        fitted=dict(
            tau_ml=float(eb_temp["s_reg"][0]),
            tau_cov=tau_cov,
            reg_diag_s=[float(x) for x in eb_reg_diag["s_reg"]],
            eb_global=dict(s=float(eb_global["s_reg"][0]), rho=eb_global["rho"], ell_cm=eb_global["ell"] * 100),
            eb_reg=dict(s_reg=[float(x) for x in eb_reg["s_reg"]], rho=eb_reg["rho"], ell_cm=eb_reg["ell"] * 100,
                        nfev=eb_reg["nfev"]),
        ),
        timing=dict(lin_s=t_lin, eb_s=t_eb, eval_s=t_ev),
    )


def summarize(runs):
    def walk(objs):
        if isinstance(objs[0], dict):
            return {k: walk([o[k] for o in objs]) for k in objs[0]}
        if isinstance(objs[0], (list, bool)):
            return objs[0] if len(objs) == 1 else np.mean(np.array(objs, dtype=float), axis=0).tolist()
        arr = np.array(objs, dtype=float)
        return {"mean": float(arr.mean()), "sd": float(arr.std(ddof=1)) if len(arr) > 1 else 0.0}
    return walk(runs)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, default=3)
    ap.add_argument("--n-eb", type=int, default=30)
    ap.add_argument("--n-fit", type=int, default=60)
    ap.add_argument("--n-cf", type=int, default=120)
    ap.add_argument("--n-test", type=int, default=150)
    ap.add_argument("--regimes", nargs="+",
                    default=["R1_short_range_t5", "R2_occlusion_patch", "R3_prior_shift_bias"])
    ap.add_argument("--tag", default="stress_v2")
    args = ap.parse_args()

    P = load_problem()
    print(f"Loaded GNM Head v4: L={P['L']}, K_id={P['K_id']}, K_ex={P['K_ex']}")
    report = dict(args=vars(args), region_names=list(REGION_NAMES),
                  region_true_mult=REGION_TRUE_MULT.tolist(),
                  region_sig50=REGION_SIG50.tolist(), regimes={})
    ckpt_dir = RESULTS / f"{args.tag}_ckpt"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    for reg in args.regimes:
        runs = []
        for s in range(args.seeds):
            ckpt = ckpt_dir / f"{reg}_s{s}.json"
            if ckpt.exists():
                r = json.loads(ckpt.read_text())
                runs.append(r)
                er = r["fitted"]["eb_reg"]
                print(f"{reg} seed={s} [RESUMED] | tau_ml={r['fitted']['tau_ml']:.2f} "
                      f"tau_cov={r['fitted']['tau_cov']:.2f} eb_reg rho={er['rho']:.2f} ell={er['ell_cm']:.2f}cm", flush=True)
                continue
            t0 = time.perf_counter()
            r = run_regime(P, reg, s, args)
            ckpt.write_text(json.dumps(r))
            runs.append(r)
            er = r["fitted"]["eb_reg"]
            print(f"{reg} seed={s} ({time.perf_counter()-t0:.1f}s) | "
                  f"lin={r['timing']['lin_s']:.1f}s eb={r['timing']['eb_s']:.1f}s eval={r['timing']['eval_s']:.1f}s | "
                  f"tau_ml={r['fitted']['tau_ml']:.2f} tau_cov={r['fitted']['tau_cov']:.2f} "
                  f"eb_reg rho={er['rho']:.2f} ell={er['ell_cm']:.2f}cm", flush=True)
        report["regimes"][reg] = dict(summary=summarize(runs), runs=runs)
    RESULTS.mkdir(parents=True, exist_ok=True)
    out = RESULTS / f"{args.tag}.json"
    out.write_text(json.dumps(report, indent=1))
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
