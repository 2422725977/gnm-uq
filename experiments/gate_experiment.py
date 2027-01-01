# /// script
# requires-python = ">=3.12"
# dependencies = ["numpy", "scipy", "scikit-learn"]
# ///
"""Gate experiment (weeks 1-4) for the GNM uncertainty-calibration project.

Question: when dense-landmark errors are spatially correlated, can a correlation
structure ESTIMATED from data (not the oracle) restore calibrated uncertainty
for GNM Head identity and facial measurements, and does it beat simple global
temperature scaling of the detector sigmas?

Model (synthetic, linear): y = y0 + A a + e,  a ~ N(0, I_K),  e ~ N(0, Sigma_true)
  * A: orthographic projection (s px/m) of the GNM Head v4 identity basis at
    N dense landmark vertices; K = 253 identity components; expression = 0.
  * Sigma_true: heteroscedastic per-landmark sigma x [nugget + squared-exponential
    kernel over 3D mesh distance] + low-rank per-region shifts (the region term is
    deliberately OUTSIDE the parametric family used by the EB estimator).
  * The "detector" reports sigma_hat = kappa * sigma * lognormal jitter (kappa<1:
    overconfident), as a learned landmark regressor might.

Methods (all give an estimator a_hat = M (y - y0) and a claimed covariance):
  naive       diag(1/sigma_hat^2) weights, Laplace covariance H^-1
  gnm_style   GNM-Fitter-like tempered weights (1/sigma_hat^2)^0.25 (median-matched)
  temp_ml     global temperature tau on sigma_hat, tau by marginal likelihood (no labels)
  temp_cov    global temperature tau tuned on labeled calib so pooled 90% coverage = 0.90
  sandwich_lw naive estimator, sandwich covariance with Ledoit-Wolf Sigma_hat (labels)
  gls_lw      GLS with Ledoit-Wolf Sigma_hat (labels)
  gls_fa      GLS with factor-analysis (low-rank + diagonal) Sigma_hat (labels)
  gls_eb      GLS with parametric Sigma(theta) fitted by marginal likelihood (no labels)
  oracle      GLS with Sigma_true (upper bound)
Plus a split-conformal layer on top of selected methods (normalized scores).

"labels" = calibration images with known true parameters (synthetic) or, in real
data, 3D ground-truth scans. "no labels" = only images.
"""
from __future__ import annotations

import argparse
import json
import time
import urllib.request
from pathlib import Path

import numpy as np
from scipy import optimize
from sklearn.covariance import LedoitWolf
from sklearn.decomposition import FactorAnalysis

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
RESULTS = ROOT / "results"
GNM_COMMIT = "69a73d4"
WEIGHTS_URL = "https://huggingface.co/google/gnm-v4/resolve/main/v4_0/gnm_head.npz"
LANDMARK_URL = (
    "https://raw.githubusercontent.com/google/GNM/"
    f"{GNM_COMMIT}/gnm/shape/data/landmarks/head_sparse_68.txt"
)
Z90 = 1.6448536269514722
MEASUREMENTS = {  # sparse-68 (iBUG ordering) landmark pairs, 3D Euclidean distance
    "outer_eye_dist": (36, 45),
    "nose_width": (31, 35),
    "mouth_width": (48, 54),
    "face_height": (27, 8),
}


def fetch(url: str, dest: Path) -> Path:
    if not dest.exists():
        dest.parent.mkdir(parents=True, exist_ok=True)
        print(f"downloading {url} -> {dest}")
        urllib.request.urlretrieve(url, dest)
    return dest


# ----------------------------------------------------------------------------- setup
def build_problem(n_landmarks: int, px_per_m: float, rng: np.random.Generator):
    d = np.load(fetch(WEIGHTS_URL, DATA / "gnm_head_v4.npz"))
    sp = np.loadtxt(fetch(LANDMARK_URL, DATA / "head_sparse_68.txt"))
    T = d["template_vertex_positions"].astype(np.float64)
    B = d["vertex_identity_basis"].astype(np.float64)  # (K, V, 3)
    names = [str(n) for n in d["vertex_group_names"]]
    G = d["vertex_groups"]
    K = B.shape[0]

    face = G[names.index("hockey_mask")] > 0.5
    front = T[:, 2] > np.percentile(T[:, 2], 55)
    cand = np.where(face & front)[0]
    if len(cand) < n_landmarks:
        cand = np.where(front & (G[names.index("skin_exterior")] > 0.5))[0]
    lm = np.sort(rng.choice(cand, size=n_landmarks, replace=False))
    N = len(lm)

    A = px_per_m * B[:, lm, :2].reshape(K, -1).T  # (2N, K), rows interleaved (x, y)
    y0 = px_per_m * T[lm, :2].reshape(-1)

    # region labels for the low-rank shift component
    region_ids = [i for i, n in enumerate(names) if n.endswith("_region")]
    memb = G[region_ids][:, lm]  # (R, N)
    region_of = np.where(memb.max(0) > 0.5, memb.argmax(0), -1)

    # measurements: m(a) = || c + Gm a ||, linear inside the norm
    def sparse_lin(i):
        r = sp[i]
        idx, w = r[0::2].astype(int), r[1::2]
        c = (w[:, None] * T[idx]).sum(0)
        g = np.einsum("j,kjd->dk", w, B[:, idx])  # (3, K)
        return c, g

    meas_c, meas_G = [], []
    for a_i, b_i in MEASUREMENTS.values():
        ca, ga = sparse_lin(a_i)
        cb, gb = sparse_lin(b_i)
        meas_c.append(ca - cb)
        meas_G.append(ga - gb)
    meas_c, meas_G = np.array(meas_c), np.array(meas_G)  # (Q,3), (Q,3,K)

    P3 = T[lm]
    Dist = np.linalg.norm(P3[:, None] - P3[None], axis=-1)
    return dict(A=A, y0=y0, K=K, N=N, Dist=Dist, region_of=region_of,
                meas_c=meas_c, meas_G=meas_G)


def interleave(Sp: np.ndarray) -> np.ndarray:
    """Per-point covariance (N,N) -> (2N,2N) with x and y independent."""
    n = Sp.shape[0]
    S = np.zeros((2 * n, 2 * n))
    S[0::2, 0::2] = Sp
    S[1::2, 1::2] = Sp
    return S


def se_kernel(Dist, ell):
    return np.exp(-0.5 * (Dist / ell) ** 2)


def true_noise(prob, rng, *, sigma0, sigma_logsd, nugget, ell, region_sd,
               kappa, report_jitter):
    N = prob["N"]
    sigma = sigma0 * np.exp(sigma_logsd * rng.standard_normal(N))
    C = nugget * np.eye(N) + (1 - nugget) * se_kernel(prob["Dist"], ell)
    Sp = sigma[:, None] * C * sigma[None, :]
    Sig = interleave(Sp)
    # low-rank per-region rigid shifts (outside the EB parametric family)
    reg = prob["region_of"]
    for r in np.unique(reg[reg >= 0]):
        idx = np.where(reg == r)[0]
        for c in (0, 1):
            v = np.zeros(2 * N)
            v[2 * idx + c] = 1.0
            Sig += region_sd ** 2 * np.outer(v, v)
    sigma_hat = kappa * sigma * np.exp(report_jitter * rng.standard_normal(N))
    return Sig + 1e-9 * np.eye(2 * N), sigma_hat


def simulate(prob, L_true, n, rng):
    a = rng.standard_normal((prob["K"], n))
    e = L_true @ rng.standard_normal((2 * prob["N"], n))
    Y = prob["y0"][:, None] + prob["A"] @ a + e
    return a, Y, e


# ----------------------------------------------------------------------------- methods
def gls_method(A, W):
    """Estimator using precision W; claimed covariance (A^T W A + I)^-1."""
    H = A.T @ W @ A + np.eye(A.shape[1])
    Hinv = np.linalg.inv(H)
    return Hinv @ A.T @ W, Hinv


def diag_prec(sig2_per_point):
    return np.diag(np.repeat(1.0 / sig2_per_point, 2))


def marginal_nll(S, YYt, n):
    L = np.linalg.cholesky(S)
    logdet = 2 * np.log(np.diag(L)).sum()
    Linv = np.linalg.solve(L, np.eye(S.shape[0]))
    return 0.5 * n * logdet + 0.5 * np.sum((Linv.T @ Linv) * YYt)


def fit_temperature_ml(A, sigma_hat, Yc):
    AAt, YYt, n = A @ A.T, Yc @ Yc.T, Yc.shape[1]
    D = np.repeat(sigma_hat ** 2, 2)

    def f(logt):
        return marginal_nll(AAt + np.diag(np.exp(2 * logt) * D), YYt, n)

    r = optimize.minimize_scalar(f, bounds=(np.log(0.2), np.log(20)), method="bounded")
    return float(np.exp(r.x))


def fit_eb_parametric(A, sigma_hat, Dist, Yc):
    """Sigma(theta) = s^2 Dhat^1/2 [(1-rho) I + rho K_ell] Dhat^1/2 by marginal ML."""
    AAt, YYt, n = A @ A.T, Yc @ Yc.T, Yc.shape[1]
    N = len(sigma_hat)

    def build(th):
        s, rho, ell = np.exp(th[0]), 1 / (1 + np.exp(-th[1])), np.exp(th[2])
        C = (1 - rho) * np.eye(N) + rho * se_kernel(Dist, ell)
        return interleave(s ** 2 * sigma_hat[:, None] * C * sigma_hat[None, :])

    def f(th):
        try:
            return marginal_nll(AAt + build(th) + 1e-6 * np.eye(2 * N), YYt, n)
        except np.linalg.LinAlgError:
            return 1e18

    th0 = np.array([0.0, 0.0, np.log(0.015)])
    r = optimize.minimize(f, th0, method="Nelder-Mead",
                          options=dict(maxiter=300, xatol=1e-3, fatol=1e-2))
    th = r.x
    return build(th) + 1e-6 * np.eye(2 * N), dict(
        s=float(np.exp(th[0])), rho=float(1 / (1 + np.exp(-th[1]))),
        ell_m=float(np.exp(th[2])), nll_evals=int(r.nfev))


# ----------------------------------------------------------------------------- metrics
def measurements(prob, a):
    v = prob["meas_c"][:, :, None] + np.einsum("qdk,kn->qdn", prob["meas_G"], a)
    return np.linalg.norm(v, axis=1)  # (Q, n) metres


def measurement_sd(prob, a_hat, C):
    v = prob["meas_c"][:, :, None] + np.einsum("qdk,kn->qdn", prob["meas_G"], a_hat)
    u = v / np.linalg.norm(v, axis=1, keepdims=True)  # (Q,3,n)
    g = np.einsum("qdn,qdk->qnk", u, prob["meas_G"])  # (Q,n,K)
    return np.sqrt(np.einsum("qnk,kl,qnl->qn", g, C, g))


def evaluate(prob, M_est, C, a_true, Y):
    a_hat = M_est @ (Y - prob["y0"][:, None])
    sd_a = np.sqrt(np.diag(C))[:10, None]
    cov_coef = float(np.mean(np.abs(a_hat[:10] - a_true[:10]) <= Z90 * sd_a))
    m_true, m_hat = measurements(prob, a_true), measurements(prob, a_hat)
    sd_m = measurement_sd(prob, a_hat, C)
    hit = np.abs(m_hat - m_true) <= Z90 * sd_m
    return dict(
        coef_cov90=cov_coef,
        meas_cov90={k: float(v) for k, v in zip(MEASUREMENTS, hit.mean(1))},
        meas_width_mm={k: float(v) for k, v in zip(MEASUREMENTS, 2 * Z90 * 1e3 * sd_m.mean(1))},
        meas_rmse_mm={k: float(v) for k, v in zip(MEASUREMENTS, 1e3 * np.sqrt(((m_hat - m_true) ** 2).mean(1)))},
    ), (m_hat, m_true, sd_m)


def conformal(cal, test):
    """Split conformal with normalized scores |m_hat - m| / sd, per measurement."""
    m_hat_c, m_true_c, sd_c = cal
    m_hat_t, m_true_t, sd_t = test
    n = m_hat_c.shape[1]
    level = min(1.0, np.ceil((n + 1) * 0.9) / n)
    q = np.quantile(np.abs(m_hat_c - m_true_c) / sd_c, level, axis=1, method="higher")
    hit = np.abs(m_hat_t - m_true_t) <= q[:, None] * sd_t
    width = 2 * 1e3 * (q[:, None] * sd_t).mean(1)
    return dict(meas_cov90={k: float(v) for k, v in zip(MEASUREMENTS, hit.mean(1))},
                meas_width_mm={k: float(v) for k, v in zip(MEASUREMENTS, width)})


# ----------------------------------------------------------------------------- main
def run(seed, n_cal, n_test, n_unl, cfg, prob):
    """n_cal labeled images are split 50/50: 'fit' (estimate Sigma_hat / tau) and
    'conf' (split-conformal calibration). n_unl unlabeled images feed the
    label-free estimators (temp_ml, gls_eb). Test set is independent."""
    rng = np.random.default_rng(1000 + seed)
    A, N = prob["A"], prob["N"]
    Sig_true, sigma_hat = true_noise(prob, rng, **cfg["noise"])
    L_true = np.linalg.cholesky(Sig_true)
    n_fit = n_cal // 2
    a_fit, Y_fit, e_fit = simulate(prob, L_true, n_fit, rng)
    a_cf, Y_cf, _ = simulate(prob, L_true, n_cal - n_fit, rng)
    _, Y_unl, _ = simulate(prob, L_true, n_unl, rng)
    a_te, Y_te, _ = simulate(prob, L_true, n_test, rng)
    Yc_unl = Y_unl - prob["y0"][:, None]
    out, timing, fitted = {}, {}, {}

    def add(name, M_est, C):
        res, te = evaluate(prob, M_est, C, a_te, Y_te)
        _, ca = evaluate(prob, M_est, C, a_cf, Y_cf)
        res["conformal"] = conformal(ca, te)
        out[name] = res

    W_naive = diag_prec(sigma_hat ** 2)
    M_n, H_n_inv = gls_method(A, W_naive)
    add("naive", M_n, H_n_inv)

    w = (1 / sigma_hat ** 2) ** 0.25
    w *= np.median(1 / sigma_hat ** 2) / np.median(w)
    add("gnm_style", *gls_method(A, np.diag(np.repeat(w, 2))))

    t0 = time.perf_counter()
    tau = fit_temperature_ml(A, sigma_hat, Yc_unl)
    timing["temp_ml_s"] = time.perf_counter() - t0
    fitted["tau_ml"] = tau
    add("temp_ml", *gls_method(A, diag_prec((tau * sigma_hat) ** 2)))

    best = None
    for t in np.exp(np.linspace(np.log(0.5), np.log(15), 60)):
        M_t, C_t = gls_method(A, diag_prec((t * sigma_hat) ** 2))
        r, _ = evaluate(prob, M_t, C_t, a_fit, Y_fit)
        gap = abs(np.mean(list(r["meas_cov90"].values())) - 0.90)
        if best is None or gap < best[0]:
            best = (gap, t, M_t, C_t)
    fitted["tau_cov"] = float(best[1])
    add("temp_cov", best[2], best[3])

    t0 = time.perf_counter()
    Sig_lw = LedoitWolf(assume_centered=True).fit(e_fit.T).covariance_
    timing["ledoit_wolf_s"] = time.perf_counter() - t0
    J = A.T @ W_naive @ Sig_lw @ W_naive @ A + np.eye(prob["K"])
    add("sandwich_lw", M_n, H_n_inv @ J @ H_n_inv)
    add("gls_lw", *gls_method(A, np.linalg.inv(Sig_lw)))

    t0 = time.perf_counter()
    k = int(min(cfg["fa_factors"], max(2, n_fit // 3)))
    fa = FactorAnalysis(n_components=k, random_state=seed).fit(e_fit.T)
    Sig_fa = fa.components_.T @ fa.components_ + np.diag(fa.noise_variance_)
    timing["factor_analysis_s"] = time.perf_counter() - t0
    add("gls_fa", *gls_method(A, np.linalg.inv(Sig_fa)))

    t0 = time.perf_counter()
    Sig_eb, eb_par = fit_eb_parametric(A, sigma_hat, prob["Dist"], Yc_unl)
    timing["eb_s"] = time.perf_counter() - t0
    fitted["eb"] = eb_par
    add("gls_eb", *gls_method(A, np.linalg.inv(Sig_eb)))

    add("oracle", *gls_method(A, np.linalg.inv(Sig_true)))
    return dict(methods=out, timing=timing, fitted=fitted)


def summarize(runs):
    """Mean and sd across seeds for every numeric leaf."""
    def walk(objs):
        if isinstance(objs[0], dict):
            return {k: walk([o[k] for o in objs]) for k in objs[0]}
        arr = np.array(objs, dtype=float)
        return {"mean": float(arr.mean()), "sd": float(arr.std(ddof=1)) if len(arr) > 1 else 0.0}
    return walk(runs)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, default=3)
    ap.add_argument("--n-cal", type=int, nargs="+", default=[100, 400, 2000],
                    help="labeled calibration images (split 50/50 fit/conformal)")
    ap.add_argument("--n-unlabeled", type=int, default=500,
                    help="unlabeled images for label-free estimators")
    ap.add_argument("--n-test", type=int, default=1000)
    ap.add_argument("--n-landmarks", type=int, default=729)
    ap.add_argument("--tag", default="gate")
    args = ap.parse_args()

    cfg = dict(
        px_per_m=1300.0, fa_factors=30,
        noise=dict(sigma0=1.5, sigma_logsd=0.35, nugget=0.3, ell=0.02,
                   region_sd=0.6, kappa=0.8, report_jitter=0.15),
    )
    prob = build_problem(args.n_landmarks, cfg["px_per_m"], np.random.default_rng(0))
    print(f"K={prob['K']}  N={prob['N']}  2N={2 * prob['N']}")
    report = dict(config=cfg, args=vars(args), gnm_commit=GNM_COMMIT, results={})
    for n_cal in args.n_cal:
        runs = []
        for s in range(args.seeds):
            t0 = time.perf_counter()
            runs.append(run(s, n_cal, args.n_test, args.n_unlabeled, cfg, prob))
            print(f"n_cal={n_cal} seed={s} done in {time.perf_counter() - t0:.1f}s")
        report["results"][str(n_cal)] = dict(summary=summarize(runs), runs=runs)
    RESULTS.mkdir(parents=True, exist_ok=True)
    out = RESULTS / f"{args.tag}.json"
    out.write_text(json.dumps(report, indent=1))
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
