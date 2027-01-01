# /// script
# requires-python = ">=3.12"
# dependencies = ["numpy", "scipy", "pillow"]
# ///
"""v2 real-residual audit on 200 FFHQ images with GLR edge_xxs landmarks.

Fixes v1's local-minimum pose failures with 3-stage multi-start rigid->coarse->full
Levenberg-Marquardt fitting, and verifies convergence visually (images 0,1,2 plus
median/worst converged overlays) before reporting residual statistics:
  - Cross-image Pearson & Spearman correlation vs 3D mesh distance (vs IID-null)
  - Per-image median spatial correlation vs 3D distance (outlier-immune)
  - Matched-distance (1.5-4 cm) within-region vs cross-region correlation
  - Per-region sigma_hat calibration, heavy-tailedness (Student-t), Spearman(sigma, |r|)
  - Mouth-opening stratification for intraoral (teeth/tongue) landmarks
  - Pure-correlation sandwich variance inflation & fitted SE-kernel (rho, ell)
"""
from __future__ import annotations

import json
from pathlib import Path
import time

import numpy as np
from PIL import Image, ImageDraw
from scipy import optimize, stats
from scipy.spatial.transform import Rotation

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
IMG_DIR = ROOT / "data" / "ffhq_sample"
PX_CX, PX_CY = 224.0, 224.0


def load_model():
    d = np.load(ROOT / "data" / "gnm_head_v4.npz")
    glr = np.load(RESULTS / "ffhq_glr_edge_xxs.npz")
    lm = glr["landmark_indices"]
    T = d["template_vertex_positions"].astype(np.float64)[lm]
    B_id = d["vertex_identity_basis"].astype(np.float64)[:, lm, :]
    B_ex = d["expression_basis"].astype(np.float64)[:, lm, :]
    B_full = np.concatenate([B_id, B_ex], axis=0)
    names = [str(n) for n in d["vertex_group_names"]]
    G = d["vertex_groups"][:, lm]
    rids = [i for i, n in enumerate(names) if n.endswith("_region")]
    memb = G[rids]
    region_of = np.where(memb.max(0) > 0.5, memb.argmax(0), -1)
    gmasks = {n: G[names.index(n)] > 0.5
              for n in ("skin", "skin_exterior", "hockey_mask", "upper_lip",
                        "lower_lip", "eyes", "teeth", "tongue", "ears")}
    return dict(
        T=T, Tc=T - T.mean(0), B_id=B_id, B_ex=B_ex, B_full=B_full,
        B_flat=B_full.reshape(B_full.shape[0], -1).T,
        K_id=B_id.shape[0], K_ex=B_ex.shape[0], K=B_full.shape[0], L=len(lm),
        region_of=region_of, region_names=[names[i] for i in rids], gmasks=gmasks,
        Dist=np.linalg.norm(T[:, None] - T[None], axis=-1),
        glr=glr,
    )


def project_pts(X: np.ndarray, R: np.ndarray, t: np.ndarray, f: float):
    Xc = X @ R.T + t
    z = np.clip(Xc[:, 2], 0.05, None)
    return np.stack([f * Xc[:, 0] / z + PX_CX, f * Xc[:, 1] / z + PX_CY], axis=-1), Xc, z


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
                R_init: np.ndarray, t_init: np.ndarray, n_iters: int = 12):
    L = len(Tc)
    w_vec = np.repeat(w_lm, 2)
    R, t = R_init.copy(), t_init.copy()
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
        H = J.T @ Jw + 1e-4 * np.eye(6)
        rhs = Jw.T @ r
        cur = float(np.sum(w_vec * r * r))
        ok = False
        for damp in (1e-4, 1e-2, 1e-1, 1.0, 10.0):
            step = np.linalg.solve(H + damp * np.eye(6), rhs)
            R_n = Rotation.from_rotvec(step[:3]).as_matrix() @ R
            t_n = t + step[3:6]
            p_n, Xc_n, _ = project_pts(Tc, R_n, t_n, f)
            if np.any(Xc_n[:, 2] < 0.05):
                continue
            rn = (y - p_n).reshape(-1)
            if float(np.sum(w_vec * rn * rn)) <= cur:
                R, t = R_n, t_n
                ok = True
                break
        if not ok or np.linalg.norm(step) < 1e-4:
            break
    pred, _, _ = project_pts(Tc, R, t, f)
    err = float(np.sum(w_vec * (y - pred).reshape(-1) ** 2))
    return R, t, err


def multi_start_rigid(Tc: np.ndarray, y: np.ndarray, w_lm: np.ndarray, hm: np.ndarray, f: float = 800.0):
    """Test a grid of yaw/pitch/roll starting rotations on hockey_mask points."""
    R_base = np.diag([1.0, -1.0, -1.0])
    keep = hm & (w_lm > 0)
    # Fast initial scoring on template points with 15-angle grid, polish top-2
    cands = []
    for yaw in (-40, 0, 40):
        for pitch in (-20, 0, 20):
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
        R, t, err = solve_rigid(Tc, y, w_rigid, f, R0, t0, n_iters=12)
        if best is None or err < best[0]:
            best = (err, R, t)
    return best[1], best[2]


def fit_image(M: dict, y: np.ndarray, sig: np.ndarray, *, mode: str = "bayes",
              f_init: float = 800.0, n_iters: int = 20, exclude_intraoral: bool = False):
    L, K = M["L"], M["K"]
    Tc, B_full, B_flat = M["Tc"], M["B_full"], M["B_flat"]
    sig_safe = np.maximum(sig, 0.25)
    if mode == "bayes":
        w_lm = 1.0 / (sig_safe ** 2)
    elif mode == "gnm":
        raw = 1.0 / (sig_safe ** 2)
        D2 = max(float(np.sum(np.ptp(y, axis=0) ** 2)), 1.0)
        w_lm = (25000.0 / D2) * (raw / np.median(raw)) ** 0.25
    else:
        raise ValueError(mode)
    if exclude_intraoral:
        w_lm = w_lm.copy()
        w_lm[M["gmasks"]["teeth"] | M["gmasks"]["tongue"]] = 0.0
    w_vec = np.repeat(w_lm, 2)

    R, t = multi_start_rigid(Tc, y, w_lm, M["gmasks"]["hockey_mask"], f=f_init)
    log_f = np.log(f_init)
    coef = np.zeros(K, dtype=np.float64)
    prior_p = np.ones(7 + K, dtype=np.float64)
    prior_p[:6] = 1e-4
    prior_p[6] = 4.0

    def fwd_jac(Rm, tv, lf, c):
        f = np.exp(lf)
        X = Tc + (B_flat @ c).reshape(L, 3)
        pred, Xc, z = project_pts(X, Rm, tv, f)
        invz = 1.0 / z; invz2 = invz * invz
        du_dx, du_dz = f * invz, -f * Xc[:, 0] * invz2
        dv_dy, dv_dz = f * invz, -f * Xc[:, 1] * invz2
        XR = X @ Rm.T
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
        pu = np.stack([du_dx, np.zeros(L), du_dz], axis=-1) @ Rm
        pv = np.stack([np.zeros(L), dv_dy, dv_dz], axis=-1) @ Rm
        J[0::2, 7:] = np.einsum("ld,kld->lk", pu, B_full)
        J[1::2, 7:] = np.einsum("ld,kld->lk", pv, B_full)
        return pred, J

    def cost(Rm, tv, lf, c):
        X = Tc + (B_flat @ c).reshape(L, 3)
        p, Xc, _ = project_pts(X, Rm, tv, np.exp(lf))
        if np.any(Xc[:, 2] < 0.05):
            return np.inf
        rn = (y - p).reshape(-1)
        return 0.5 * float(np.sum(w_vec * rn * rn) + prior_p[6] * (lf - np.log(f_init)) ** 2 + np.sum(c * c))

    n_done = 0
    for it in range(n_iters):
        pred, J = fwd_jac(R, t, log_f, coef)
        r = (y - pred).reshape(-1)
        Jw = J * w_vec[:, None]
        H = J.T @ Jw + np.diag(prior_p)
        gp = np.zeros(7 + K); gp[6] = prior_p[6] * (log_f - np.log(f_init)); gp[7:] = coef
        rhs = Jw.T @ r - gp
        cur = 0.5 * float(np.sum(w_vec * r * r) + prior_p[6] * (log_f - np.log(f_init)) ** 2 + np.sum(coef * coef))
        accepted = False
        for damp in (1e-4, 1e-2, 1e-1, 1.0, 10.0, 100.0):
            try:
                step = np.linalg.solve(H + damp * np.eye(7 + K), rhs)
            except np.linalg.LinAlgError:
                continue
            R_n = Rotation.from_rotvec(step[:3]).as_matrix() @ R
            t_n = t + step[3:6]
            lf_n = float(np.clip(log_f + step[6], np.log(250.0), np.log(3000.0)))
            c_n = coef + step[7:]
            val = cost(R_n, t_n, lf_n, c_n)
            if val <= cur:
                rel = (cur - val) / max(cur, 1.0)
                R, t, log_f, coef = R_n, t_n, lf_n, c_n
                accepted = True
                n_done = it + 1
                break
        if not accepted or np.linalg.norm(step) < 1e-3 or rel < 1e-5:
            break

    pred, J = fwd_jac(R, t, log_f, coef)
    resid = y - pred
    Jw = J * w_vec[:, None]
    H_inv = np.linalg.inv(J.T @ Jw + np.diag(prior_p))
    # Relative euler angles from frontal base diag(1,-1,-1)
    R_rel = R @ np.diag([1.0, -1.0, -1.0])
    roll, yaw, pitch = Rotation.from_matrix(R_rel).as_euler("ZYX", degrees=True)
    return dict(pred=pred, resid=resid, z=resid / sig_safe[:, None], coef=coef,
                f=float(np.exp(log_f)), J=J, w_vec=w_vec, H_inv=H_inv,
                sig=sig_safe, euler_deg=(float(yaw), float(pitch), float(roll)), iters=n_done)


def save_overlay(img_path: Path, y_roi, pred_roi, sc: float, origin: np.ndarray, dest: Path, label: str = ""):
    im = Image.open(img_path).convert("RGB")
    dr = ImageDraw.Draw(im)
    yo = y_roi / sc + origin
    yp = pred_roi / sc + origin
    for i in range(len(yo)):
        dr.line((float(yo[i, 0]), float(yo[i, 1]), float(yp[i, 0]), float(yp[i, 1])),
                fill=(255, 60, 60), width=1)
        dr.ellipse((float(yp[i, 0]) - 1, float(yp[i, 1]) - 1,
                    float(yp[i, 0]) + 1, float(yp[i, 1]) + 1), fill=(0, 255, 255))
    if label:
        dr.text((8, 8), label, fill=(255, 255, 0))
    im.save(dest)


def binned_corr(cxy: np.ndarray, Dist: np.ndarray, pair_mask: np.ndarray, bin_edges: np.ndarray):
    triu = np.triu(np.ones_like(pair_mask, dtype=bool), k=1) & pair_mask
    d, c = Dist[triu], cxy[triu]
    ok = np.isfinite(c)
    d, c = d[ok], c[ok]
    means, counts = [], []
    for a, b in zip(bin_edges[:-1], bin_edges[1:]):
        m = (d >= a) & (d < b)
        counts.append(int(m.sum()))
        means.append(float(c[m].mean()) if m.sum() else float("nan"))
    return means, counts


def analyze_correlations(Z: np.ndarray, M: dict, mask: np.ndarray, bins: np.ndarray):
    """Cross-image Pearson & Spearman + per-image spatial correlation (median across images)."""
    n, L, _ = Z.shape
    pair = np.outer(mask, mask)
    # Cross-image Pearson
    cx_p = np.corrcoef(Z[:, :, 0], rowvar=False)
    cy_p = np.corrcoef(Z[:, :, 1], rowvar=False)
    cxy_p = 0.5 * (cx_p + cy_p)
    p_means, counts = binned_corr(cxy_p, M["Dist"], pair, bins)
    # Cross-image Spearman (outlier-immune across images)
    rx = np.apply_along_axis(stats.rankdata, 0, Z[:, :, 0])
    ry = np.apply_along_axis(stats.rankdata, 0, Z[:, :, 1])
    cxy_s = 0.5 * (np.corrcoef(rx, rowvar=False) + np.corrcoef(ry, rowvar=False))
    s_means, _ = binned_corr(cxy_s, M["Dist"], pair, bins)
    # Matched-distance (1.5-4 cm) within-region vs cross-region
    ri = np.broadcast_to(M["region_of"][:, None], (L, L))
    rj = np.broadcast_to(M["region_of"][None, :], (L, L))
    triu = np.triu(np.ones((L, L), dtype=bool), k=1) & pair & (ri >= 0) & (rj >= 0)
    mid = triu & (M["Dist"] >= 0.015) & (M["Dist"] < 0.04)
    same, diff = mid & (ri == rj), mid & (ri != rj)
    # Per-image spatial correlation: for each image i, pair products standardized within image
    per_img_bins = []
    idx = np.where(mask)[0]
    subD = M["Dist"][np.ix_(idx, idx)]
    sub_triu = np.triu(np.ones((len(idx), len(idx)), dtype=bool), k=1)
    bin_masks = [sub_triu & (subD >= a) & (subD < b) for a, b in zip(bins[:-1], bins[1:])]
    for i in range(n):
        zi = Z[i, idx]  # (m, 2)
        zx = (zi[:, 0] - zi[:, 0].mean()) / max(zi[:, 0].std(), 1e-6)
        zy = (zi[:, 1] - zi[:, 1].mean()) / max(zi[:, 1].std(), 1e-6)
        pp = 0.5 * (np.outer(zx, zx) + np.outer(zy, zy))
        per_img_bins.append([float(pp[bm].mean()) if bm.any() else float("nan") for bm in bin_masks])
    per_img_arr = np.array(per_img_bins)  # (n, nb)
    same_pt_xy = float(np.nanmedian([np.corrcoef(Z[:, l, 0], Z[:, l, 1])[0, 1] for l in idx]))
    return dict(
        centers_cm=[round(0.5 * (a + b) * 100, 2) for a, b in zip(bins[:-1], bins[1:])],
        counts=counts,
        pearson=p_means,
        spearman=s_means,
        per_image_median=np.nanmedian(per_img_arr, axis=0).tolist(),
        per_image_iqr=(np.nanpercentile(per_img_arr, 75, axis=0)
                       - np.nanpercentile(per_img_arr, 25, axis=0)).tolist(),
        within_1p5_4cm_pearson=float(np.nanmean(cxy_p[same])),
        cross_1p5_4cm_pearson=float(np.nanmean(cxy_p[diff])),
        within_1p5_4cm_spearman=float(np.nanmean(cxy_s[same])),
        cross_1p5_4cm_spearman=float(np.nanmean(cxy_s[diff])),
        n_within=int(same.sum()), n_cross=int(diff.sum()),
        same_pt_xy_median=same_pt_xy,
    )


def fit_se_kernel(centers_cm, vals, counts):
    """Fit rho * exp(-0.5 * (d/ell)^2) to empirical binned correlation curve (d>=0.25 cm, positive range)."""
    d = np.array(centers_cm) / 100.0
    y = np.array(vals)
    w = np.sqrt(np.array(counts, dtype=float))
    ok = np.isfinite(y) & (d <= 0.06)
    d, y, w = d[ok], y[ok], w[ok]
    def loss(th):
        rho = 1 / (1 + np.exp(-th[0])); ell = np.exp(th[1])
        pred = rho * np.exp(-0.5 * (d / ell) ** 2)
        return float(np.sum(w * (y - pred) ** 2))
    r = optimize.minimize(loss, [0.5, np.log(0.02)], method="Nelder-Mead")
    return dict(rho=float(1 / (1 + np.exp(-r.x[0]))), ell_cm=float(np.exp(r.x[1]) * 100))


def run_mode(M: dict, mode: str, rng: np.random.Generator, *,
             exclude_intraoral: bool = False, save_diag_overlays: bool = False):
    glr = M["glr"]
    manifest = json.loads((IMG_DIR / "manifest.json").read_text())["items"]
    n, L = glr["coords_roi"].shape[0], M["L"]
    hm = M["gmasks"]["hockey_mask"]

    Z_real = np.zeros((n, L, 2))
    Z_null = np.zeros((n, L, 2))
    R_real = np.zeros((n, L, 2))
    SIG = np.zeros((n, L))
    preds = np.zeros((n, L, 2))
    rmses, focals, id_norms, eulers, iters, mouth_gaps = [], [], [], [], [], []

    ul_m, ll_m = M["gmasks"]["upper_lip"], M["gmasks"]["lower_lip"]
    ey_m = M["gmasks"]["eyes"]

    t0 = time.perf_counter()
    for i in range(n):
        y = glr["coords_roi"][i].astype(np.float64)
        sig = glr["sigmas_roi"][i].astype(np.float64)
        fit = fit_image(M, y, sig, mode=mode, exclude_intraoral=exclude_intraoral)
        Z_real[i] = fit["z"]; R_real[i] = fit["resid"]; SIG[i] = fit["sig"]; preds[i] = fit["pred"]
        rmses.append(float(np.sqrt(np.mean(fit["resid"][hm] ** 2))))
        focals.append(fit["f"]); id_norms.append(float(np.linalg.norm(fit["coef"][:M["K_id"]])))
        eulers.append(fit["euler_deg"]); iters.append(fit["iters"])
        # Rough mouth opening ratio in 2D: vertical lip distance / eye span
        ul_y = float(y[ul_m, 1].mean()); ll_y = float(y[ll_m, 1].mean())
        ey_span = max(float(np.ptp(y[ey_m, 0])), 1.0)
        mouth_gaps.append((ll_y - ul_y) / ey_span)
        # Matched IID-null residual
        e_vec = (fit["sig"][:, None] * rng.standard_normal((L, 2))).reshape(-1)
        dh = fit["H_inv"] @ (fit["J"].T @ (fit["w_vec"] * e_vec))
        Z_null[i] = (e_vec - fit["J"] @ dh).reshape(L, 2) / fit["sig"][:, None]
    dt = time.perf_counter() - t0

    rmses_arr = np.array(rmses)
    order = np.argsort(rmses_arr)
    if save_diag_overlays:
        picks = [(0, "img0"), (1, "img1"), (2, "img2"),
                 (int(order[n // 2]), "median"),
                 (int(order[-3]), "worst3"), (int(order[-1]), "worst1")]
        for idx, name in picks:
            y_img = glr["coords_img"][idx].astype(np.float64)
            y_roi = glr["coords_roi"][idx].astype(np.float64)
            sc = float(glr["roi_scales"][idx])
            orig = y_img[0] - y_roi[0] / sc
            save_overlay(IMG_DIR / manifest[idx]["file"], y_roi, preds[idx], sc, orig,
                         RESULTS / f"fitv2_{mode}_{name}.png",
                         f"{name} rmse={rmses_arr[idx]:.2f}px f={focals[idx]:.0f} ypr={np.round(eulers[idx],0)}")

    bins = np.array([0.0, 0.005, 0.01, 0.015, 0.02, 0.03, 0.04, 0.06, 0.08, 0.12])
    # Report on BOTH all (except extreme failed >4px) AND strict well-fitted (<1.5px)
    subsets = {}
    for sname, keep in [("lt_4px", rmses_arr < 4.0), ("lt_1p5px", rmses_arr < 1.5)]:
        nk = int(keep.sum())
        if nk < 20:
            subsets[sname] = {"n_kept": nk, "note": "too few images"}
            continue
        cr = analyze_correlations(Z_real[keep], M, hm, bins)
        cn = analyze_correlations(Z_null[keep], M, hm, bins)
        se_p = fit_se_kernel(cr["centers_cm"], cr["pearson"], cr["counts"])
        se_s = fit_se_kernel(cr["centers_cm"], cr["spearman"], cr["counts"])
        se_m = fit_se_kernel(cr["centers_cm"], cr["per_image_median"], cr["counts"])
        # Pure-correlation sandwich inflation on unit-variance standardized residuals (first 20 id modes)
        Zr = Z_real[keep][:, hm, :].reshape(nk, -1)
        Zn = Z_null[keep][:, hm, :].reshape(nk, -1)
        Zr_u = (Zr - Zr.mean(0)) / np.maximum(Zr.std(0), 1e-6)
        Zn_u = (Zn - Zn.mean(0)) / np.maximum(Zn.std(0), 1e-6)
        B0 = M["B_id"][:20, hm, :2].reshape(20, -1)
        v_r = np.diag(B0 @ (Zr_u.T @ Zr_u / nk) @ B0.T)
        v_n = np.diag(B0 @ (Zn_u.T @ Zn_u / nk) @ B0.T)
        v_d = np.diag(B0 @ B0.T)
        ev_r = np.linalg.eigvalsh(Zr_u.T @ Zr_u / nk)[::-1]
        ev_n = np.linalg.eigvalsh(Zn_u.T @ Zn_u / nk)[::-1]
        # Student-t & region table
        zs = Zr.reshape(-1)
        zs_c = zs[np.abs(zs) < 15]
        t_df, _, t_sc = stats.t.fit(zs_c, floc=0.0)
        reg = {}
        for g in ("hockey_mask", "skin", "upper_lip", "lower_lip", "eyes", "teeth", "tongue", "ears"):
            gm = M["gmasks"][g]
            zr = Z_real[keep][:, gm, :].reshape(-1)
            zn = Z_null[keep][:, gm, :].reshape(-1)
            rr = np.linalg.norm(R_real[keep][:, gm, :], axis=-1).reshape(-1)
            ss = SIG[keep][:, gm].reshape(-1)
            ez2, ez2n = float(np.mean(zr ** 2)), float(np.mean(zn ** 2))
            reg[g] = dict(
                n_lm=int(gm.sum()),
                rmse_px=float(np.sqrt(np.mean(R_real[keep][:, gm, :] ** 2))),
                sigma_med_px=float(np.median(ss)),
                ez2_real=ez2, ez2_null=ez2n,
                ratio_vs_null=ez2 / max(ez2n, 1e-9),
                mad_sd=float(np.median(np.abs(zr)) / 0.67448975),
                p_gt_3sig=float(np.mean(np.abs(zr) > 3.0)),
                kurt_excess=float(stats.kurtosis(zr, fisher=True)),
                spearman_sig_err=float(stats.spearmanr(ss, rr).statistic),
            )
        # Mouth-opening stratification (bottom third vs top third among kept)
        mg = np.array(mouth_gaps)[keep]
        q_lo, q_hi = np.percentile(mg, [33.3, 66.7])
        mouth_strat = {}
        for lbl, mm in [("closed_tertile", mg <= q_lo), ("open_tertile", mg >= q_hi)]:
            sub = {}
            for g in ("upper_lip", "lower_lip", "teeth", "tongue"):
                gm = M["gmasks"][g]
                zr = Z_real[keep][mm][:, gm, :].reshape(-1)
                sub[g] = dict(n_img=int(mm.sum()),
                              rmse_px=float(np.sqrt(np.mean(R_real[keep][mm][:, gm, :] ** 2))),
                              sig50=float(np.median(SIG[keep][mm][:, gm])),
                              ez2=float(np.mean(zr ** 2)),
                              mad_sd=float(np.median(np.abs(zr)) / 0.67448975))
            mouth_strat[lbl] = sub

        subsets[sname] = dict(
            n_kept=nk,
            corr_real=cr, corr_null=cn,
            se_fit_pearson=se_p, se_fit_spearman=se_s, se_fit_per_image_med=se_m,
            corr_inflation_id20=dict(
                vs_diag=float(np.median(v_r / v_d)),
                vs_null=float(np.median(v_r / np.maximum(v_n, 1e-9))),
                top5_eig_real=float(ev_r[:5].sum() / ev_r.sum()),
                top5_eig_null=float(ev_n[:5].sum() / ev_n.sum()),
            ),
            student_t=dict(df=float(t_df), scale=float(t_sc), pct_clipped=float(1 - len(zs_c) / len(zs))),
            per_region=reg,
            mouth_strat=mouth_strat,
            bias_hm=dict(med_abs_mean_z=float(np.median(np.abs(Zr.mean(0)))),
                         max_abs_mean_z=float(np.max(np.abs(Zr.mean(0))))),
        )

    return dict(
        mode=mode, exclude_intraoral=exclude_intraoral, runtime_s=dt,
        n_total=n, iters_med=float(np.median(iters)),
        rmse_quantiles=dict(p10=float(np.percentile(rmses_arr, 10)),
                            p50=float(np.percentile(rmses_arr, 50)),
                            p75=float(np.percentile(rmses_arr, 75)),
                            p90=float(np.percentile(rmses_arr, 90)),
                            p95=float(np.percentile(rmses_arr, 95)),
                            max=float(rmses_arr.max())),
        n_lt_1px=int((rmses_arr < 1.0).sum()),
        n_lt_1p5px=int((rmses_arr < 1.5).sum()),
        n_lt_2px=int((rmses_arr < 2.0).sum()),
        n_lt_4px=int((rmses_arr < 4.0).sum()),
        focal_p10_50_90=[float(np.percentile(focals, q)) for q in (10, 50, 90)],
        id_norm_p50=float(np.median(id_norms)),
        subsets=subsets,
    )


def print_summary(tag: str, r: dict):
    q = r["rmse_quantiles"]
    print(f"\n=== {tag} ({r['runtime_s']:.1f}s, med_iters={r['iters_med']:.0f}) ===")
    print(f"  hm RMSE px: p10={q['p10']:.2f} p50={q['p50']:.2f} p75={q['p75']:.2f} p90={q['p90']:.2f} p95={q['p95']:.2f} max={q['max']:.2f}")
    print(f"  counts: <1px={r['n_lt_1px']}, <1.5px={r['n_lt_1p5px']}, <2px={r['n_lt_2px']}, <4px={r['n_lt_4px']} / {r['n_total']}")
    print(f"  focal p10/p50/p90={np.round(r['focal_p10_50_90'],0)} | id_norm p50={r['id_norm_p50']:.2f}")
    for sn, s in r["subsets"].items():
        if "note" in s:
            print(f"  [{sn}] {s}"); continue
        cr, cn = s["corr_real"], s["corr_null"]
        print(f"  --- subset {sn} (n={s['n_kept']}) ---")
        print("    dist(cm):    " + " ".join(f"{x:6.2f}" for x in cr["centers_cm"]))
        print("    Pearson:     " + " ".join(f"{x:+6.3f}" for x in cr["pearson"]))
        print("    Spearman:    " + " ".join(f"{x:+6.3f}" for x in cr["spearman"]))
        print("    PerImg med:  " + " ".join(f"{x:+6.3f}" for x in cr["per_image_median"]))
        print("    IID-Null P:  " + " ".join(f"{x:+6.3f}" for x in cn["pearson"]))
        print(f"    SE fit: P rho={s['se_fit_pearson']['rho']:.2f} ell={s['se_fit_pearson']['ell_cm']:.2f}cm | "
              f"S rho={s['se_fit_spearman']['rho']:.2f} ell={s['se_fit_spearman']['ell_cm']:.2f}cm | "
              f"PerImg rho={s['se_fit_per_image_med']['rho']:.2f} ell={s['se_fit_per_image_med']['ell_cm']:.2f}cm")
        print(f"    1.5-4cm within/cross: P={cr['within_1p5_4cm_pearson']:+.3f}/{cr['cross_1p5_4cm_pearson']:+.3f} | "
              f"S={cr['within_1p5_4cm_spearman']:+.3f}/{cr['cross_1p5_4cm_spearman']:+.3f} | xy={cr['same_pt_xy_median']:+.3f}")
        ci = s["corr_inflation_id20"]
        print(f"    id20 corr-only infl: vs_diag={ci['vs_diag']:.2f}x vs_null={ci['vs_null']:.2f}x | "
              f"top5_eig real={ci['top5_eig_real']:.3f} null={ci['top5_eig_null']:.3f} | "
              f"t_df={s['student_t']['df']:.2f} bias_med={s['bias_hm']['med_abs_mean_z']:.2f}")
        for g in ("hockey_mask", "upper_lip", "lower_lip", "eyes", "teeth", "tongue", "ears"):
            x = s["per_region"][g]
            print(f"      {g:12s} rmse={x['rmse_px']:5.2f} sig50={x['sigma_med_px']:4.2f} "
                  f"E[z2]={x['ez2_real']:5.2f} null={x['ez2_null']:.2f} ratio={x['ratio_vs_null']:5.2f}x "
                  f"MAD={x['mad_sd']:4.2f} >3s={x['p_gt_3sig']:.3f} kurt={x['kurt_excess']:5.1f} sp={x['spearman_sig_err']:+.2f}")
        if sn == "lt_1p5px":
            print("    mouth stratification:")
            for lbl, sub in s["mouth_strat"].items():
                print(f"      {lbl}: " + " | ".join(
                    f"{g} rmse={v['rmse_px']:.2f} sig={v['sig50']:.2f} ez2={v['ez2']:.2f} mad={v['mad_sd']:.2f}"
                    for g, v in sub.items()))


def main():
    M = load_model()
    rng = np.random.default_rng(42)
    out = dict(gnm_commit="69a73d4", glr_preset="edge_xxs",
               dataset="gaunernst/ffhq-1024-wds (first 200)", runs={})
    for tag, mode, ex in [("bayes", "bayes", False),
                          ("gnm_tempered", "gnm", False),
                          ("bayes_no_intraoral", "bayes", True)]:
        r = run_mode(M, mode, rng, exclude_intraoral=ex, save_diag_overlays=(tag == "bayes"))
        out["runs"][tag] = r
        print_summary(tag, r)
    dest = RESULTS / "real_residuals_ffhq_v2.json"
    dest.write_text(json.dumps(out, indent=1))
    print(f"\nwrote {dest}")


if __name__ == "__main__":
    main()
