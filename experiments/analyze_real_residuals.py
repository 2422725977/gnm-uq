# /// script
# requires-python = ">=3.12"
# dependencies = ["numpy", "scipy", "pillow"]
# ///
"""Fit GNM Head v4 (pose + focal + identity + expression) to real GLR edge_xxs
landmarks on 200 FFHQ images, and audit:
  1. Residual spatial correlation vs 3D mesh distance (REAL vs matched IID-null)
  2. Within-region vs cross-region correlation at matched distances
  3. Calibration of GLR predicted sigma_hat per anatomical region
  4. Residual heavy-tailedness (kurtosis, Student-t fit, >3sigma rate)
  5. Implied Godambe sandwich variance inflation on real data
Also renders 3 fitted-mesh projection overlays for visual sanity checking.
"""
from __future__ import annotations

import json
from pathlib import Path
import time

import numpy as np
from PIL import Image, ImageDraw
from scipy import stats
from scipy.spatial.transform import Rotation

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
IMG_DIR = ROOT / "data" / "ffhq_sample"


def load_model():
    d = np.load(ROOT / "data" / "gnm_head_v4.npz")
    glr = np.load(RESULTS / "ffhq_glr_edge_xxs.npz")
    lm = glr["landmark_indices"]
    T = d["template_vertex_positions"].astype(np.float64)[lm]          # (L,3)
    B_id = d["vertex_identity_basis"].astype(np.float64)[:, lm, :]     # (253,L,3)
    B_ex = d["expression_basis"].astype(np.float64)[:, lm, :]          # (383,L,3)
    B_full = np.concatenate([B_id, B_ex], axis=0)                      # (636,L,3)
    names = [str(n) for n in d["vertex_group_names"]]
    G = d["vertex_groups"][:, lm]
    rids = [i for i, n in enumerate(names) if n.endswith("_region")]
    memb = G[rids]
    region_of = np.where(memb.max(0) > 0.5, memb.argmax(0), -1)
    # Anatomical group flags (disjoint display priority for per-region table)
    gmasks = {n: G[names.index(n)] > 0.5
              for n in ("skin", "hockey_mask", "upper_lip", "lower_lip",
                        "eyes", "teeth", "tongue", "ears")}
    return dict(
        T=T, B_id=B_id, B_ex=B_ex, B_full=B_full,
        T_all=d["template_vertex_positions"].astype(np.float64),
        K_id=B_id.shape[0], K_ex=B_ex.shape[0],
        K=B_full.shape[0], L=len(lm), region_of=region_of,
        region_names=[names[i] for i in rids], gmasks=gmasks,
        Dist=np.linalg.norm(T[:, None] - T[None], axis=-1),
        glr=glr,
    )


def project(X: np.ndarray, rotvec: np.ndarray, t: np.ndarray, f: float, cx=224.0, cy=224.0):
    R = Rotation.from_rotvec(rotvec).as_matrix()
    Xc = X @ R.T + t
    z = np.clip(Xc[:, 2], 0.05, None)
    return np.stack([f * Xc[:, 0] / z + cx, f * Xc[:, 1] / z + cy], axis=-1), Xc, R


def init_pose_ortho(T: np.ndarray, y: np.ndarray, sig: np.ndarray, f: float):
    """Initialize R, t using the 383-ish facial core with lowest sigmas via Kabsch."""
    w = 1.0 / np.maximum(sig, 0.5) ** 2
    keep = sig <= np.percentile(sig, 65)
    # First rough scale/translation assuming frontal face facing +Z -> camera frame (x,-y,-z)
    R0 = np.diag([1.0, -1.0, -1.0])
    X0 = T @ R0.T
    # Match centered 2D std
    wk = w[keep]; wk /= wk.sum()
    mu_x = (wk[:, None] * X0[keep, :2]).sum(0)
    mu_y = (wk[:, None] * y[keep]).sum(0)
    sx = np.sqrt((wk * ((X0[keep, :2] - mu_x) ** 2).sum(1)).sum())
    sy = np.sqrt((wk * ((y[keep] - mu_y) ** 2).sum(1)).sum())
    z0 = float(f * sx / max(sy, 1.0))
    t0 = np.array([(mu_y[0] - 224.0) * z0 / f - mu_x[0],
                   (mu_y[1] - 224.0) * z0 / f - mu_x[1],
                   z0 - float(X0[keep, 2].mean())])
    # Center T at its centroid so rotation perturbations are well conditioned
    return Rotation.from_matrix(R0).as_rotvec(), t0


def fit_image(M: dict, y: np.ndarray, sig: np.ndarray, *, mode: str = "bayes",
              f_init: float = 700.0, n_iters: int = 8, exclude_intraoral: bool = False):
    """Weighted Gauss-Newton MAP fit for [rotvec(3), t(3), log_f(1), alpha(253), delta(383)].

    mode="bayes": weights = 1 / sig^2, prior = N(0, I) on alpha, delta (exact MAP).
    mode="gnm":   GNM-style tempered weights (target_scale=25000/D^2, power=0.25).
    """
    L, K = M["L"], M["K"]
    T, B_full = M["T"], M["B_full"]
    center = T.mean(0)
    Tc = T - center  # center for well-conditioned pose Jacobian

    sig_safe = np.maximum(sig, 0.25)
    if mode == "bayes":
        w_lm = 1.0 / (sig_safe ** 2)
    elif mode == "gnm":
        raw = 1.0 / (sig_safe ** 2)
        span = np.ptp(y, axis=0)
        D2 = max(float(np.sum(span ** 2)), 1.0)
        w_lm = (25000.0 / D2) * (raw / np.median(raw)) ** 0.25
    else:
        raise ValueError(mode)
    if exclude_intraoral:
        hide = M["gmasks"]["teeth"] | M["gmasks"]["tongue"]
        w_lm = w_lm.copy()
        w_lm[hide] = 0.0
    w_vec = np.repeat(w_lm, 2)  # (2L,)

    # Initial pose from centered template
    rotvec, t = init_pose_ortho(Tc, y, sig_safe, f_init)
    log_f = np.log(f_init)
    coef = np.zeros(K, dtype=np.float64)
    # Prior precision: tiny on pose, soft around f_init, 1.0 on identity & expression
    prior_p = np.ones(7 + K, dtype=np.float64)
    prior_p[:6] = 1e-4
    prior_p[6] = 4.0  # log_f ~ N(log(f_init), 0.5^2)
    # Flatten basis: (3L, K)
    B_flat = B_full.reshape(K, -1).T  # (3L, K)

    def forward_and_jac(rv, tv, lf, c):
        f = np.exp(lf)
        X = Tc + (B_flat @ c).reshape(L, 3)
        R = Rotation.from_rotvec(rv).as_matrix()
        Xc = X @ R.T + tv
        z = np.clip(Xc[:, 2], 0.05, None)
        u = f * Xc[:, 0] / z + 224.0
        v = f * Xc[:, 1] / z + 224.0
        pred = np.stack([u, v], axis=-1)
        # Projection Jacobian d(u,v)/d(Xc): (L, 2, 3)
        invz = 1.0 / z
        invz2 = invz * invz
        du_dx, du_dy, du_dz = f * invz, np.zeros(L), -f * Xc[:, 0] * invz2
        dv_dx, dv_dy, dv_dz = np.zeros(L), f * invz, -f * Xc[:, 1] * invz2
        # Left-perturbation dR = [omega]_x R => dXc = omega x (X R^T) + dt
        XR = X @ R.T
        J = np.zeros((2 * L, 7 + K), dtype=np.float64)
        # omega (left tangent)
        for j in range(3):
            ej = np.zeros(3); ej[j] = 1.0
            dXc = np.cross(ej, XR)
            J[0::2, j] = du_dx * dXc[:, 0] + du_dz * dXc[:, 2]
            J[1::2, j] = dv_dy * dXc[:, 1] + dv_dz * dXc[:, 2]
        # translation
        J[0::2, 3] = du_dx; J[0::2, 5] = du_dz
        J[1::2, 4] = dv_dy; J[1::2, 5] = dv_dz
        # log_f
        J[0::2, 6] = f * Xc[:, 0] * invz
        J[1::2, 6] = f * Xc[:, 1] * invz
        # shape coefficients: d(Xc)/dc = R B_full  -> vectorized
        # (2L, 3) block: pack [du_dx, 0, du_dz] @ R and [0, dv_dy, dv_dz] @ R
        pu = np.stack([du_dx, du_dy, du_dz], axis=-1) @ R  # (L, 3)
        pv = np.stack([dv_dx, dv_dy, dv_dz], axis=-1) @ R  # (L, 3)
        # B_full: (K, L, 3) -> J[0::2, 7:] = sum_d pu[l,d] * B_full[k,l,d]
        J[0::2, 7:] = np.einsum("ld,kld->lk", pu, B_full)
        J[1::2, 7:] = np.einsum("ld,kld->lk", pv, B_full)
        return pred, J, R

    def obj(rv, tv, lf, c):
        p, _, _ = forward_and_jac(rv, tv, lf, c)
        r = (y - p).reshape(-1)
        return 0.5 * float(np.sum(w_vec * r * r) + np.sum(prior_p[:6] * 0) + prior_p[6] * (lf - np.log(f_init)) ** 2 + np.sum(c * c))

    for it in range(n_iters):
        pred, J, R = forward_and_jac(rotvec, t, log_f, coef)
        r = (y - pred).reshape(-1)
        # Damped Gauss-Newton (Levenberg-Marquardt)
        Jw = J * w_vec[:, None]
        H = J.T @ Jw + np.diag(prior_p)
        g_prior = np.zeros(7 + K)
        g_prior[6] = prior_p[6] * (log_f - np.log(f_init))
        g_prior[7:] = coef
        rhs = Jw.T @ r - g_prior
        # Try step with backtracking damping
        cur = 0.5 * float(np.sum(w_vec * r * r) + prior_p[6] * (log_f - np.log(f_init)) ** 2 + np.sum(coef * coef))
        accepted = False
        for damp in (1e-4, 1e-2, 1e-1, 1.0, 10.0):
            try:
                step = np.linalg.solve(H + damp * np.eye(7 + K), rhs)
            except np.linalg.LinAlgError:
                continue
            R_new = Rotation.from_rotvec(step[:3]).as_matrix() @ R
            rv_new = Rotation.from_matrix(R_new).as_rotvec()
            t_new = t + step[3:6]
            lf_new = float(np.clip(log_f + step[6], np.log(250.0), np.log(3000.0)))
            c_new = coef + step[7:]
            # quick forward
            X_n = Tc + (B_flat @ c_new).reshape(L, 3)
            Xc_n = X_n @ R_new.T + t_new
            if np.any(Xc_n[:, 2] < 0.05):
                continue
            p_n = np.stack([np.exp(lf_new) * Xc_n[:, 0] / Xc_n[:, 2] + 224.0,
                            np.exp(lf_new) * Xc_n[:, 1] / Xc_n[:, 2] + 224.0], axis=-1)
            rn = (y - p_n).reshape(-1)
            val = 0.5 * float(np.sum(w_vec * rn * rn) + prior_p[6] * (lf_new - np.log(f_init)) ** 2 + np.sum(c_new * c_new))
            if val <= cur:
                rotvec, t, log_f, coef = rv_new, t_new, lf_new, c_new
                accepted = True
                break
        if not accepted or np.linalg.norm(step) < 1e-4:
            break

    pred, J, R = forward_and_jac(rotvec, t, log_f, coef)
    resid = y - pred  # (L, 2)
    # Leverage / residual-maker matrix H_hat = A (A^T W A + P)^-1 A^T W
    Jw = J * w_vec[:, None]
    H_inv = np.linalg.inv(J.T @ Jw + np.diag(prior_p))
    return dict(pred=pred, resid=resid, z=resid / sig_safe[:, None], coef=coef,
                f=float(np.exp(log_f)), J=J, w_vec=w_vec, H_inv=H_inv,
                sig=sig_safe, rotvec=rotvec, t=t)


def corr_curve(Z: np.ndarray, Dist: np.ndarray, region_of: np.ndarray,
               pair_mask: np.ndarray, bin_edges: np.ndarray):
    """Mean correlation of x-x and y-y standardized residuals across images, binned by 3D distance.
    Z: (n_img, L, 2). Returns mean corr, pair count, and within/cross-region at 1-4 cm."""
    # Standardize each coordinate across images so we measure pure correlation (not mean bias)
    n, L, _ = Z.shape
    cx = np.corrcoef(Z[:, :, 0], rowvar=False)  # (L, L)
    cy = np.corrcoef(Z[:, :, 1], rowvar=False)
    cxy = 0.5 * (cx + cy)
    triu = np.triu(np.ones((L, L), dtype=bool), k=1) & pair_mask
    d = Dist[triu]
    c = cxy[triu]
    ok = np.isfinite(c)
    d, c = d[ok], c[ok]
    means, counts, centers = [], [], []
    for a, b in zip(bin_edges[:-1], bin_edges[1:]):
        m = (d >= a) & (d < b)
        counts.append(int(m.sum()))
        means.append(float(c[m].mean()) if m.sum() > 0 else float("nan"))
        centers.append(0.5 * (a + b))
    # Matched distance (1.5-4.0 cm) within-region vs cross-region
    ri, rj = np.broadcast_to(region_of[:, None], (L, L)), np.broadcast_to(region_of[None, :], (L, L))
    valid_r = (ri >= 0) & (rj >= 0)
    mid = triu & valid_r & (Dist >= 0.015) & (Dist < 0.04)
    same = mid & (ri == rj)
    diff = mid & (ri != rj)
    within = float(np.nanmean(cxy[same])) if same.sum() > 0 else float("nan")
    across = float(np.nanmean(cxy[diff])) if diff.sum() > 0 else float("nan")
    # Mean abs correlation between x and y of the same landmark
    same_pt_xy = float(np.nanmean([np.corrcoef(Z[:, l, 0], Z[:, l, 1])[0, 1] for l in range(L) if pair_mask[l, l]]))
    return dict(centers_cm=[round(x * 100, 2) for x in centers], corr=means, counts=counts,
                within_1p5_4cm=within, n_within=int(same.sum()),
                cross_1p5_4cm=across, n_cross=int(diff.sum()),
                same_pt_xy_corr=same_pt_xy)


def save_fit_overlay(img_path: Path, y_obs, y_pred, gmasks, dest: Path, scale_back, roi_origin):
    # We'll overlay directly in ROI 448x448 or map back; pass image coords directly here
    im = Image.open(img_path).convert("RGB")
    dr = ImageDraw.Draw(im)
    sx0, sy0, sc = roi_origin[0], roi_origin[1], scale_back
    yo = y_obs / sc + np.array([sx0, sy0])
    yp = y_pred / sc + np.array([sx0, sy0])
    for i in range(len(yo)):
        dr.line((float(yo[i, 0]), float(yo[i, 1]), float(yp[i, 0]), float(yp[i, 1])),
                fill=(255, 80, 80), width=1)
        dr.point((float(yp[i, 0]), float(yp[i, 1])), fill=(0, 255, 255))
    im.save(dest)


def run_mode(M: dict, mode: str, rng: np.random.Generator, *,
             exclude_intraoral: bool = False, save_overlays: bool = False):
    glr = M["glr"]
    n = glr["coords_roi"].shape[0]
    L = M["L"]
    Z_real = np.zeros((n, L, 2))
    Z_null = np.zeros((n, L, 2))
    R_real = np.zeros((n, L, 2))
    SIG = np.zeros((n, L))
    rmses, focals, coef_norms, infl_ratios = [], [], [], []
    # Also compute leverage factor per image and per region (E[z_null^2])
    t0 = time.perf_counter()
    for i in range(n):
        y = glr["coords_roi"][i].astype(np.float64)
        sig = glr["sigmas_roi"][i].astype(np.float64)
        fit = fit_image(M, y, sig, mode=mode, exclude_intraoral=exclude_intraoral)
        if save_overlays and i < 3:
            manifest = json.loads((IMG_DIR / "manifest.json").read_text())["items"]
            # Reconstruct ROI origin from img coords and roi coords
            y_img = glr["coords_img"][i].astype(np.float64)
            sc = float(glr["roi_scales"][i])
            origin = (y_img[0] - y[0] / sc) * sc  # wait: y_img = y/sc + sx -> sx = y_img - y/sc
            save_fit_overlay(IMG_DIR / manifest[i]["file"], y, fit["pred"], M["gmasks"],
                             RESULTS / f"fit_overlay_{mode}_{i}.png", sc, y_img[0] - y[0] / sc)
        Z_real[i] = fit["z"]
        R_real[i] = fit["resid"]
        SIG[i] = fit["sig"]
        # Weighted & unweighted RMSE (skin exterior / hockey_mask)
        hm = M["gmasks"]["hockey_mask"]
        rmses.append(float(np.sqrt(np.mean(fit["resid"][hm] ** 2))))
        focals.append(fit["f"])
        coef_norms.append(float(np.linalg.norm(fit["coef"][:M["K_id"]])))
        # Matched IID-null residual: e ~ N(0, sig^2 I), r_null = (I - J H^-1 J^T W) e
        e = fit["sig"][:, None] * rng.standard_normal((L, 2))
        e_vec = e.reshape(-1)
        delta_hat = fit["H_inv"] @ (fit["J"].T @ (fit["w_vec"] * e_vec))
        r_null = (e_vec - fit["J"] @ delta_hat).reshape(L, 2)
        Z_null[i] = r_null / fit["sig"][:, None]
    dt = time.perf_counter() - t0

    # Filter out obvious failed fits (top 5% RMSE) and report count
    rmses_arr = np.array(rmses)
    thr = max(6.0, float(np.percentile(rmses_arr, 95)))
    keep = rmses_arr <= thr

    bins = np.array([0.0, 0.005, 0.01, 0.015, 0.02, 0.03, 0.04, 0.06, 0.08, 0.12])
    skin_m = M["gmasks"]["hockey_mask"]
    skin_pair = np.outer(skin_m, skin_m)
    all_pair = np.ones((L, L), dtype=bool)

    cc_skin_real = corr_curve(Z_real[keep], M["Dist"], M["region_of"], skin_pair, bins)
    cc_skin_null = corr_curve(Z_null[keep], M["Dist"], M["region_of"], skin_pair, bins)
    cc_all_real = corr_curve(Z_real[keep], M["Dist"], M["region_of"], all_pair, bins)
    cc_all_null = corr_curve(Z_null[keep], M["Dist"], M["region_of"], all_pair, bins)

    # Per-region calibration table
    reg_stats = {}
    for g in ("hockey_mask", "skin", "upper_lip", "lower_lip", "eyes", "teeth", "tongue", "ears"):
        m = M["gmasks"][g]
        zr = Z_real[keep][:, m, :].reshape(-1)
        zn = Z_null[keep][:, m, :].reshape(-1)
        rr = np.linalg.norm(R_real[keep][:, m, :], axis=-1).reshape(-1)
        ss = SIG[keep][:, m].reshape(-1)
        # Note: ||r||^2 / (2 sigma^2) has mean 1 for calibrated 2D isotropic Gaussian
        ez2 = float(np.mean(zr ** 2))
        ez2_null = float(np.mean(zn ** 2))
        rho_sp = float(stats.spearmanr(ss, rr).statistic)
        reg_stats[g] = dict(
            n_lm=int(m.sum()),
            rmse_px=float(np.sqrt(np.mean(R_real[keep][:, m, :] ** 2))),
            sigma_med_px=float(np.median(ss)),
            ez2_real=ez2,
            ez2_null=ez2_null,
            variance_ratio_vs_null=ez2 / max(ez2_null, 1e-9),
            mad_sd=float(np.median(np.abs(zr)) / 0.67448975),
            p_gt_3sig=float(np.mean(np.abs(zr) > 3.0)),
            kurtosis_excess=float(stats.kurtosis(zr, fisher=True)),
            spearman_sigma_vs_err=rho_sp,
        )

    # Fit Student-t df on standardized hockey_mask residuals
    zs = Z_real[keep][:, skin_m, :].reshape(-1)
    zs_clip = zs[np.abs(zs) < 15]
    t_df, t_loc, t_scale = stats.t.fit(zs_clip, floc=0.0)
    # Cross-image empirical covariance vs diagonal on hockey_mask -> implied sandwich factor on identity basis
    Zr_hm = Z_real[keep][:, skin_m, :].reshape(int(keep.sum()), -1)
    Zn_hm = Z_null[keep][:, skin_m, :].reshape(int(keep.sum()), -1)
    # Standardize to unit variance to isolate PURE CORRELATION effect from scale error
    Zr_u = (Zr_hm - Zr_hm.mean(0)) / np.maximum(Zr_hm.std(0), 1e-6)
    Zn_u = (Zn_hm - Zn_hm.mean(0)) / np.maximum(Zn_hm.std(0), 1e-6)
    # Compute correlation-only sandwich variance inflation for first 20 identity modes using template Jacobian
    B0 = M["B_id"][:20, skin_m, :2].reshape(20, -1)  # (20, 2*M)
    v_real = np.diag(B0 @ (Zr_u.T @ Zr_u / len(Zr_u)) @ B0.T)
    v_null = np.diag(B0 @ (Zn_u.T @ Zn_u / len(Zn_u)) @ B0.T)
    v_diag = np.diag(B0 @ B0.T)
    # Mean excess eigenvalue/variance inflation purely from correlation
    # Also compute mean absolute correlation and top-5 eigenvalue fraction of R_corr
    evals_r = np.linalg.eigvalsh((Zr_u.T @ Zr_u) / len(Zr_u))[::-1]
    evals_n = np.linalg.eigvalsh((Zn_u.T @ Zn_u) / len(Zn_u))[::-1]

    return dict(
        mode=mode, exclude_intraoral=exclude_intraoral,
        runtime_s=dt, n_total=n, n_kept=int(keep.sum()), rmse_thr_px=thr,
        hockey_mask_rmse_px=dict(p50=float(np.median(rmses_arr[keep])),
                                 p90=float(np.percentile(rmses_arr[keep], 90)),
                                 max_kept=float(rmses_arr[keep].max()),
                                 max_all=float(rmses_arr.max())),
        focal_px=dict(p10=float(np.percentile(focals, 10)),
                      p50=float(np.median(focals)),
                      p90=float(np.percentile(focals, 90))),
        id_norm_med=float(np.median(coef_norms)),
        corr_hockey_mask_real=cc_skin_real,
        corr_hockey_mask_iid_null=cc_skin_null,
        corr_all_real=cc_all_real,
        corr_all_iid_null=cc_all_null,
        per_region=reg_stats,
        student_t_hockey_mask=dict(df=float(t_df), scale=float(t_scale),
                                   pct_clipped=float(1 - len(zs_clip) / len(zs))),
        corr_inflation_id20=dict(
            median_ratio_real_vs_diag=float(np.median(v_real / v_diag)),
            median_ratio_real_vs_null=float(np.median(v_real / np.maximum(v_null, 1e-9))),
            top5_eig_share_real=float(evals_r[:5].sum() / evals_r.sum()),
            top5_eig_share_null=float(evals_n[:5].sum() / evals_n.sum()),
            top1_eig_real=float(evals_r[0]),
            top1_eig_null=float(evals_n[0]),
        ),
        # Also save per-landmark mean residual bias check (are residuals zero-mean?)
        bias_check_hm=dict(
            med_abs_mean_z=float(np.median(np.abs(Zr_hm.mean(0)))),
            max_abs_mean_z=float(np.max(np.abs(Zr_hm.mean(0)))),
        ),
    )


def main():
    M = load_model()
    rng = np.random.default_rng(42)
    out = dict(
        gnm_commit="69a73d4", glr_preset="edge_xxs", dataset="gaunernst/ffhq-1024-wds (first 200)",
        runs={},
    )
    for tag, mode, ex in [("bayes", "bayes", False),
                          ("gnm_tempered", "gnm", False),
                          ("bayes_no_intraoral", "bayes", True)]:
        print(f"=== running {tag} ===")
        r = run_mode(M, mode, rng, exclude_intraoral=ex, save_overlays=(tag in ("bayes", "gnm_tempered")))
        out["runs"][tag] = r
        print(f"done in {r['runtime_s']:.1f}s | kept={r['n_kept']}/{r['n_total']} | "
              f"hm RMSE p50={r['hockey_mask_rmse_px']['p50']:.2f}px | "
              f"focal p50={r['focal_px']['p50']:.0f}px | id_norm p50={r['id_norm_med']:.1f}")
        cr = r["corr_hockey_mask_real"]; cn = r["corr_hockey_mask_iid_null"]
        print("  dist(cm):   " + " ".join(f"{x:6.2f}" for x in cr["centers_cm"]))
        print("  REAL corr:  " + " ".join(f"{x:+6.3f}" for x in cr["corr"]))
        print("  NULL corr:  " + " ".join(f"{x:+6.3f}" for x in cn["corr"]))
        print(f"  1.5-4cm: within={cr['within_1p5_4cm']:+.3f} (n={cr['n_within']}) "
              f"vs cross={cr['cross_1p5_4cm']:+.3f} (n={cr['n_cross']}) | "
              f"same-pt xy corr={cr['same_pt_xy_corr']:+.3f}")
        inf = r["corr_inflation_id20"]
        print(f"  id20 corr-only var inflation vs diag={inf['median_ratio_real_vs_diag']:.2f}x "
              f"(vs null={inf['median_ratio_real_vs_null']:.2f}x) | "
              f"top5 eig share real={inf['top5_eig_share_real']:.3f} vs null={inf['top5_eig_share_null']:.3f}")
        print(f"  Student-t df={r['student_t_hockey_mask']['df']:.2f}, "
              f"scale={r['student_t_hockey_mask']['scale']:.2f}")
        for g in ("hockey_mask", "upper_lip", "lower_lip", "eyes", "teeth", "tongue", "ears"):
            s = r["per_region"][g]
            print(f"    {g:12s} n={s['n_lm']:3d} rmse={s['rmse_px']:5.2f} sig50={s['sigma_med_px']:4.2f} "
                  f"E[z2]={s['ez2_real']:5.2f} null={s['ez2_null']:.2f} "
                  f"ratio={s['variance_ratio_vs_null']:5.2f}x >3sig={s['p_gt_3sig']:.3f} "
                  f"kurt={s['kurtosis_excess']:5.1f} rho={s['spearman_sigma_vs_err']:.2f}")
    (RESULTS / "real_residuals_ffhq.json").write_text(json.dumps(out, indent=1))
    print(f"wrote {RESULTS / 'real_residuals_ffhq.json'}")


if __name__ == "__main__":
    main()
