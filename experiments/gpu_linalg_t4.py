"""Exact float64 blocked Cholesky & fast GPU ICP/S2M tuned for Tesla T4 (sm_75, PyTorch cu130).

On Colab Tesla T4 with PyTorch cu130, torch.linalg.{cholesky_ex, solve_ex} succeed for small
batched matrices (<=64x64, dispatched to cuBLAS potrfBatched/getrfBatched which include sm_75)
but fail with cudaErrorNoKernelImageForDevice for N=643/713/1426 (dispatched to cuSOLVER/MAGMA).
Factoring, solving, and inverting SPD matrices in nb=64 (or nb=32) blocks uses only small
diagonal blocks plus torch.bmm Schur complements — preserving full float64 precision while
keeping ~95%+ of FLOPs on the GPU.
"""
from __future__ import annotations

import gc
import math
from pathlib import Path
import sys
import time

import numpy as np
from scipy import optimize
from scipy.linalg import lapack
from scipy.spatial.transform import Rotation

try:
    import torch
except ImportError:
    torch = None

_THIS_DIR = Path(__file__).resolve().parent
if str(_THIS_DIR) not in sys.path:
    sys.path.insert(0, str(_THIS_DIR))

import colab_now_3d_audit as now_mod
import colab_now_conformal_and_glssand as conf_mod


# ----------------------------------------------------------------------------- blocked SPD Cholesky core
def _small_tri_inv_nocu(L: torch.Tensor) -> torch.Tensor:
    """Vectorized lower-triangular inverse (B, m, m) with zero cuSOLVER/LAPACK calls."""
    B, m, _ = L.shape
    inv = torch.zeros_like(L)
    diag = torch.diagonal(L, dim1=-2, dim2=-1)
    safe_diag = torch.where(diag.abs() > 1e-30, diag, torch.ones_like(diag))
    for i in range(m):
        inv_ii = 1.0 / safe_diag[:, i]
        inv[:, i, i] = inv_ii
        if i > 0:
            # L[i, :i] @ inv[:i, :i]
            s = torch.bmm(L[:, i:i + 1, :i], inv[:, :i, :i]).squeeze(1)
            inv[:, i, :i] = -s * inv_ii.unsqueeze(-1)
    return inv


def _small_chol_and_inv_nocu(blk: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Pure-PyTorch vectorized lower Cholesky + inverse for (B, m, m) SPD blocks."""
    B, m, _ = blk.shape
    L = torch.zeros_like(blk)
    ok = torch.ones(B, dtype=torch.bool, device=blk.device)
    for j in range(m):
        if j == 0:
            d = blk[:, 0, 0]
        else:
            row_sq = (L[:, j, :j] * L[:, j, :j]).sum(dim=-1)
            d = blk[:, j, j] - row_sq
        good = torch.isfinite(d) & (d > 0.0)
        ok = ok & good
        ljj = torch.sqrt(torch.where(good, d, torch.ones_like(d)))
        L[:, j, j] = ljj
        if j + 1 < m:
            if j == 0:
                col = blk[:, j + 1:, 0]
            else:
                upd = torch.bmm(L[:, j + 1:, :j], L[:, j, :j].unsqueeze(-1)).squeeze(-1)
                col = blk[:, j + 1:, j] - upd
            L[:, j + 1:, j] = col / ljj.unsqueeze(-1)
    inv = _small_tri_inv_nocu(L)
    return L, inv, ok


def _small_chol_and_inv_cu(blk: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """cuBLAS small-block lower Cholesky + triangular inverse for (B, m, m) with m <= 64."""
    B, m, _ = blk.shape
    L, info = torch.linalg.cholesky_ex(blk)
    ok = (info == 0) & torch.isfinite(L).all(dim=(-2, -1))
    L_safe = torch.where(ok.view(B, 1, 1), L, torch.eye(m, dtype=blk.dtype, device=blk.device).unsqueeze(0))
    L_safe = torch.tril(L_safe)
    inv = _small_tri_inv_nocu(L_safe)
    ok = ok & torch.isfinite(inv).all(dim=(-2, -1))
    return L_safe, inv, ok


def blocked_cholesky_factor(
    A: torch.Tensor,
    nb: int = 64,
    use_cu_small: bool = True,
) -> tuple[torch.Tensor, list[torch.Tensor], torch.Tensor]:
    """Blocked lower Cholesky for (B, N, N) SPD matrices.

    Returns (W_lower, inv_diags, ok_mask) where W_lower stores L in its lower triangle.
    """
    B, N, _ = A.shape
    W = A.clone()
    inv_diags: list[torch.Tensor] = []
    ok = torch.ones(B, dtype=torch.bool, device=A.device)
    for k in range(0, N, nb):
        ke = min(k + nb, N)
        blk = W[:, k:ke, k:ke]
        blk = 0.5 * (blk + blk.transpose(-2, -1))
        if use_cu_small:
            L11, L11_inv, ok_k = _small_chol_and_inv_cu(blk)
        else:
            L11, L11_inv, ok_k = _small_chol_and_inv_nocu(blk)
        ok = ok & ok_k
        W[:, k:ke, k:ke] = L11
        inv_diags.append(L11_inv)
        if ke < N:
            L21 = torch.bmm(W[:, ke:, k:ke], L11_inv.transpose(-2, -1))
            W[:, ke:, k:ke] = L21
            W[:, ke:, ke:] = W[:, ke:, ke:] - torch.bmm(L21, L21.transpose(-2, -1))
    return W, inv_diags, ok


def blocked_cholesky_solve(
    W_lower: torch.Tensor,
    inv_diags: list[torch.Tensor],
    rhs: torch.Tensor,
    nb: int = 64,
) -> torch.Tensor:
    """Solve (L L^T) X = rhs using factors from blocked_cholesky_factor. rhs: (B, N, K) or (B, N)."""
    squeeze = (rhs.ndim == 2)
    if squeeze:
        rhs = rhs.unsqueeze(-1)
    B, N, K = rhs.shape
    Y = torch.empty_like(rhs)
    n_blk = len(inv_diags)
    for bi in range(n_blk):
        k = bi * nb
        ke = min(k + nb, N)
        r = rhs[:, k:ke, :]
        if k > 0:
            r = r - torch.bmm(W_lower[:, k:ke, :k], Y[:, :k, :])
        Y[:, k:ke, :] = torch.bmm(inv_diags[bi], r)
    X = torch.empty_like(rhs)
    for bi in range(n_blk - 1, -1, -1):
        k = bi * nb
        ke = min(k + nb, N)
        r = Y[:, k:ke, :]
        if ke < N:
            r = r - torch.bmm(W_lower[:, ke:, k:ke].transpose(-2, -1), X[:, ke:, :])
        X[:, k:ke, :] = torch.bmm(inv_diags[bi].transpose(-2, -1), r)
    return X.squeeze(-1) if squeeze else X


def blocked_cholesky_inv(
    W_lower: torch.Tensor,
    inv_diags: list[torch.Tensor],
    nb: int = 64,
) -> torch.Tensor:
    """Return exact symmetric A^{-1} = L^{-T} L^{-1} from blocked_cholesky_factor output."""
    B, N, _ = W_lower.shape
    Linv = torch.zeros_like(W_lower)
    n_blk = len(inv_diags)
    for bi in range(n_blk):
        k = bi * nb
        ke = min(k + nb, N)
        di = inv_diags[bi]
        Linv[:, k:ke, k:ke] = di
        if k > 0:
            tmp = torch.bmm(W_lower[:, k:ke, :k], Linv[:, :k, :k])
            Linv[:, k:ke, :k] = -torch.bmm(di, tmp)
    return torch.bmm(Linv.transpose(-2, -1), Linv)


def blocked_logdet(W_lower: torch.Tensor) -> torch.Tensor:
    diag = torch.diagonal(W_lower, dim1=-2, dim2=-1)
    return 2.0 * torch.log(torch.clamp(diag, min=1e-30)).sum(dim=-1)


# ----------------------------------------------------------------------------- startup probe & benchmark
def _make_spd_np(B: int, N: int, seed: int = 0) -> np.ndarray:
    rng = np.random.default_rng(seed)
    X = rng.normal(0.0, 1.0 / math.sqrt(N), size=(B, N, N))
    A = np.einsum("bik,bjk->bij", X, X) + 0.5 * np.eye(N)[None]
    return A


def select_t4_blocked_linalg_config(device_arg: str = "auto", verbose: bool = True) -> dict | None:
    """Probe blocked float64 Cholesky configs on real problem sizes (643/713/1426) and benchmark vs CPU."""
    if device_arg == "cpu" or torch is None:
        return None
    if not torch.cuda.is_available():
        if device_arg == "cuda":
            raise RuntimeError("CUDA requested (--device cuda) but torch.cuda.is_available() is False")
        return None

    dev = torch.device("cuda")
    candidates = (
        (64, True),
        (32, True),
        (32, False),
    )

    # Pre-generate CPU reference test matrices
    A_643_np = _make_spd_np(24, 643, seed=1)
    rhs_643_np = np.random.default_rng(2).normal(size=(24, 643, 1))
    A_713_np = _make_spd_np(16, 713, seed=3)
    A_1426_np = _make_spd_np(5, 1426, seed=4)
    eye643 = torch.eye(643, dtype=torch.float64, device=dev).unsqueeze(0)

    # Benchmark CPU baseline on (24, 643, 643) factor + inv once
    t_c0 = time.perf_counter()
    for i in range(24):
        cf, _ = lapack.dpotrf(A_643_np[i], lower=1, overwrite_a=0)
        _ = lapack.dpotri(cf, lower=1, overwrite_c=1)
    cpu_ms = (time.perf_counter() - t_c0) * 1e3

    A643_t = torch.as_tensor(A_643_np, dtype=torch.float64, device=dev)
    rhs643_t = torch.as_tensor(rhs_643_np, dtype=torch.float64, device=dev)
    A713_t = torch.as_tensor(A_713_np, dtype=torch.float64, device=dev)
    A1426_t = torch.as_tensor(A_1426_np, dtype=torch.float64, device=dev)

    best = None
    for nb, use_cu in candidates:
        tag = f"nb={nb},cu={use_cu}"
        try:
            # Verify (24, 643, 643) factor + solve + inv
            W, invd, ok = blocked_cholesky_factor(A643_t, nb=nb, use_cu_small=use_cu)
            if not bool(ok.all()):
                raise RuntimeError("ok_mask False on SPD 643")
            x = blocked_cholesky_solve(W, invd, rhs643_t, nb=nb)
            sol_err = float((torch.bmm(A643_t, x) - rhs643_t).abs().max().item())
            Ainv = blocked_cholesky_inv(W, invd, nb=nb)
            inv_err = float((torch.bmm(A643_t, Ainv) - eye643).abs().max().item())
            # Verify (16, 713, 713) and (5, 1426, 1426)
            W7, i7, ok7 = blocked_cholesky_factor(A713_t, nb=nb, use_cu_small=use_cu)
            _ = blocked_cholesky_inv(W7, i7, nb=nb)
            W14, i14, ok14 = blocked_cholesky_factor(A1426_t, nb=nb, use_cu_small=use_cu)
            _ = blocked_cholesky_inv(W14, i14, nb=nb)
            if not (bool(ok7.all()) and bool(ok14.all())):
                raise RuntimeError("ok_mask False on SPD 713/1426")
            torch.cuda.synchronize()
            if sol_err > 1e-9 or inv_err > 1e-9:
                raise RuntimeError(f"accuracy check failed: sol_err={sol_err:.2e}, inv_err={inv_err:.2e}")

            # Benchmark (24, 643, 643) factor + inv (3 repeats after warmup)
            t_g0 = time.perf_counter()
            for _ in range(3):
                Wg, ig, _ = blocked_cholesky_factor(A643_t, nb=nb, use_cu_small=use_cu)
                _ = blocked_cholesky_inv(Wg, ig, nb=nb)
            torch.cuda.synchronize()
            gpu_ms = ((time.perf_counter() - t_g0) * 1e3) / 3.0
            speedup = cpu_ms / max(gpu_ms, 1e-6)
            cand = dict(
                device=dev,
                nb=nb,
                use_cu_small=use_cu,
                gpu_ms=float(gpu_ms),
                cpu_ms=float(cpu_ms),
                speedup=float(speedup),
                max_sol_err=sol_err,
                max_inv_err=inv_err,
            )
            if verbose:
                print(f"[T4 Linalg Probe] {tag}: gpu={gpu_ms:.1f}ms cpu={cpu_ms:.1f}ms "
                      f"speedup={speedup:.2f}x sol_err={sol_err:.2e} inv_err={inv_err:.2e}", flush=True)
            if best is None or cand["gpu_ms"] < best["gpu_ms"]:
                best = cand
        except Exception as e:
            if verbose:
                print(f"[T4 Linalg Probe] {tag} failed: {e}", flush=True)

    del A643_t, rhs643_t, A713_t, A1426_t, eye643
    gc.collect()
    torch.cuda.empty_cache()

    if best is None:
        if device_arg == "cuda":
            raise RuntimeError("All blocked float64 CUDA probes failed on this GPU")
        if verbose:
            print("[T4 Linalg Probe] all GPU configs failed; falling back to NumPy/CPU", flush=True)
        return None
    if best["speedup"] < 1.0 and device_arg != "cuda":
        if verbose:
            print(f"[T4 Linalg Probe] GPU slower than CPU ({best['speedup']:.2f}x); falling back to CPU", flush=True)
        return None
    if verbose:
        print(f"[T4 Linalg Selected] nb={best['nb']}, use_cu_small={best['use_cu_small']}, "
              f"speedup={best['speedup']:.2f}x ({best['gpu_ms']:.1f}ms vs {best['cpu_ms']:.1f}ms CPU)",
              flush=True)
    return best


# ----------------------------------------------------------------------------- exact-parity GPU solvers
def fit_batch_gpu_t4(
    P: dict,
    coords: np.ndarray,
    sigs: np.ndarray,
    *,
    mode: str = "bayes",
    f_init: float = 1300.0,
    n_iters: int = 25,
    batch_size: int = 32,
    cfg: dict,
) -> list[dict]:
    """Exact port of now_mod.fit_batch_torch using blocked float64 Cholesky on Tesla T4."""
    device = cfg["device"]
    nb = int(cfg["nb"])
    use_cu = bool(cfg["use_cu_small"])

    n, L = coords.shape[0], P["L"]
    Pt = now_mod._stage_problem_torch(P, device)
    hm = P["gmasks"]["hockey_mask"]
    lf0 = float(np.log(f_init))
    lf_min, lf_max = float(np.log(250.0)), float(np.log(3500.0))
    prior = Pt["prior_map"]
    diag_prior = torch.diag(prior).unsqueeze(0)
    d_idx = torch.arange(7 + P["K"], device=device)
    out = []

    for s in range(0, n, batch_size):
        e = min(s + batch_size, n)
        B = e - s
        y_np = coords[s:e].astype(np.float64)
        sig_np = sigs[s:e].astype(np.float64)
        R0_l, t0_l, w_l, ss_l = [], [], [], []
        for k in range(B):
            wl, ss = now_mod.compute_lm_weights(y_np[k], sig_np[k], mode)
            R0, t0 = now_mod.multi_start_rigid(P["Tc"], y_np[k], wl, hm, f=f_init)
            R0_l.append(R0); t0_l.append(t0); w_l.append(wl); ss_l.append(ss)

        y_t = torch.as_tensor(y_np, dtype=torch.float64, device=device)
        yv = y_t.reshape(B, 2 * L)
        w_vec = torch.as_tensor(np.stack(w_l), dtype=torch.float64, device=device).repeat_interleave(2, dim=1)
        R = torch.as_tensor(np.stack(R0_l), dtype=torch.float64, device=device)
        t = torch.as_tensor(np.stack(t0_l), dtype=torch.float64, device=device)
        lf = torch.full((B,), lf0, dtype=torch.float64, device=device)
        c = torch.zeros((B, P["K"]), dtype=torch.float64, device=device)
        damp = torch.full((B,), 1e-2, dtype=torch.float64, device=device)
        active = torch.ones(B, dtype=torch.bool, device=device)

        for _ in range(n_iters):
            if not active.any():
                break
            ai = torch.where(active)[0]
            Ba = int(ai.numel())
            pred, J = now_mod._fwd_and_jac_batch_torch(Pt, R[ai], t[ai], lf[ai], c[ai])
            r = yv[ai] - pred.reshape(Ba, 2 * L)
            wa = w_vec[ai]
            Jw = J * wa.unsqueeze(-1)
            H = torch.bmm(J.transpose(1, 2), Jw) + diag_prior
            dH = torch.clamp(torch.diagonal(H, dim1=-2, dim2=-1), min=1e-6)
            dlf = lf[ai] - lf0
            gp = torch.cat(
                [torch.zeros((Ba, 6), dtype=torch.float64, device=device), dlf.unsqueeze(-1), c[ai]], -1
            ) * prior.unsqueeze(0)
            rhs = torch.bmm(Jw.transpose(1, 2), r.unsqueeze(-1)).squeeze(-1) - gp
            cur = 0.5 * ((wa * r * r).sum(-1) + prior[6] * dlf * dlf + (prior[7:].unsqueeze(0) * c[ai] * c[ai]).sum(-1))
            acc = torch.zeros(Ba, dtype=torch.bool, device=device)
            rel_a = torch.zeros(Ba, dtype=torch.float64, device=device)
            snorm = torch.zeros(Ba, dtype=torch.float64, device=device)
            da = damp[ai]

            for _ in range(10):
                pend = torch.where(~acc)[0]
                if pend.numel() == 0:
                    break
                Hp = H[pend].clone()
                Hp[:, d_idx, d_idx] += da[pend].unsqueeze(-1) * dH[pend]
                Wp, invp, okp = blocked_cholesky_factor(Hp, nb=nb, use_cu_small=use_cu)
                step = blocked_cholesky_solve(Wp, invp, rhs[pend], nb=nb)
                good_s = okp & torch.isfinite(step).all(-1)
                ss = torch.where(good_s.unsqueeze(-1), step, torch.zeros_like(step))
                gi = ai[pend]
                Rn = torch.bmm(now_mod._rotvec_to_mat_torch(ss[:, :3]), R[gi])
                tn = t[gi] + ss[:, 3:6]
                lfn = torch.clamp(lf[gi] + ss[:, 6], lf_min, lf_max)
                cn = c[gi] + ss[:, 7:]
                Xn = Pt["Tc"].unsqueeze(0) + torch.matmul(cn, Pt["B_flat"].T).view(len(pend), L, 3)
                Xcn = torch.bmm(Xn, Rn.transpose(1, 2)) + tn.unsqueeze(1)
                zn = torch.clamp(Xcn[:, :, 2], min=0.05)
                fin = torch.exp(lfn).unsqueeze(1) / zn
                pn = torch.stack([fin * Xcn[:, :, 0] + now_mod.PX_CX, fin * Xcn[:, :, 1] + now_mod.PX_CY], -1)
                rn = yv[gi] - pn.reshape(len(pend), 2 * L)
                dlfn = lfn - lf0
                val = 0.5 * ((wa[pend] * rn * rn).sum(-1) + prior[6] * dlfn * dlfn + (prior[7:].unsqueeze(0) * cn * cn).sum(-1))
                ok = good_s & (Xcn[:, :, 2].min(1).values >= 0.05) & (val <= cur[pend])
                if ok.any():
                    ol = torch.where(ok)[0]
                    op = pend[ol]
                    og = ai[op]
                    R[og], t[og], lf[og], c[og] = Rn[ol], tn[ol], lfn[ol], cn[ol]
                    rel_a[op] = (cur[op] - val[ol]) / torch.clamp(cur[op], min=1.0)
                    snorm[op] = torch.linalg.norm(ss[ol], dim=-1)
                    da[op] = torch.clamp(da[op] * 0.3, min=1e-6)
                    acc[op] = True
                if (~ok).any():
                    da[pend[torch.where(~ok)[0]]] *= 5.0
            damp[ai] = da
            active[ai] = acc & (snorm >= 1e-3) & (rel_a >= 1e-5)

        pred, _ = now_mod._fwd_and_jac_batch_torch(Pt, R, t, lf, c)
        resid = y_t - pred
        r_np, res_np = pred.cpu().numpy(), resid.cpu().numpy()
        R_np, t_np, lf_np, c_np = R.cpu().numpy(), t.cpu().numpy(), lf.cpu().numpy(), c.cpu().numpy()
        for k in range(B):
            out.append(dict(
                R=R_np[k], t=t_np[k], lf=float(lf_np[k]), c=c_np[k],
                pred=r_np[k], resid=res_np[k], sig=ss_l[k], y=y_np[k],
                hm_rmse=float(np.sqrt(np.mean(res_np[k, hm] ** 2))),
            ))
        torch.cuda.empty_cache()
    return out


def solve_batch_gpu_t4(
    P: dict,
    warm_lins: list[dict],
    spec: dict,
    *,
    batch_size: int = 24,
    cfg: dict,
) -> tuple[np.ndarray, np.ndarray]:
    """Exact port of now_mod.solve_batch_torch using blocked float64 Cholesky on Tesla T4."""
    device = cfg["device"]
    nb = int(cfg["nb"])
    use_cu = bool(cfg["use_cu_small"])

    N, L, K_id = len(warm_lins), P["L"], P["K_id"]
    n_gn = int(spec["n_gn"])
    alpha_out = np.zeros((N, K_id), dtype=np.float64)
    cov_out = np.zeros((N, K_id, K_id), dtype=np.float64)

    Pt = now_mod._stage_problem_torch(P, device)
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
        sr_t = torch.as_tensor(np.asarray(par["s_reg"]), dtype=torch.float64, device=device)
        Cmat_t = ((1.0 - rho) * eye_m + rho * torch.exp(-0.5 * (Pt["Dist"] / float(par["ell"])) ** 2)) if rho > 1e-8 else eye_m
        Kmat_t = (sr_t, Cmat_t)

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
            med = torch.median(raw, 1, keepdim=True).values
            rel = (raw / med) ** 0.25
            w_d = rel * (med / torch.median(rel, 1, keepdim=True).values)
        elif kind == "diag_scaled":
            sr = torch.as_tensor(np.asarray(spec["s_reg"]), dtype=torch.float64, device=device)
            sc = torch.clamp(sig_t * sr[Pt["reg_of7"]].unsqueeze(0), min=0.1)
            w_d = 1.0 / (sc * sc)
        elif kind == "gls":
            sr, Cmat = Kmat_t
            sv = sig_t * sr[Pt["reg_of7"]].unsqueeze(0)
            Sp = sv.unsqueeze(2) * Cmat.unsqueeze(0) * sv.unsqueeze(1) + 1e-8 * eye_m.unsqueeze(0)
            Ws, invs, oks = blocked_cholesky_factor(Sp, nb=nb, use_cu_small=use_cu)
            if not bool(oks.all()):
                raise RuntimeError("Working GLS covariance not SPD on GPU")
            Sinv = blocked_cholesky_inv(Ws, invs, nb=nb)
            del Ws, invs, Sp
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
            pred, J = now_mod._fwd_and_jac_batch_torch(Pt, R[ai], t[ai], lf[ai], c[ai])
            rv = yv[ai] - pred.reshape(Ba, 2 * L)
            if w_d is not None:
                JW = J * wv[ai].unsqueeze(-1)
                cur_d = (wv[ai] * rv * rv).sum(-1)
            else:
                Si = Sinv[ai]
                JW = torch.empty_like(J)
                JW[:, 0::2, :] = torch.bmm(Si, J[:, 0::2, :])
                JW[:, 1::2, :] = torch.bmm(Si, J[:, 1::2, :])
                re_, ro_ = rv[:, 0::2], rv[:, 1::2]
                cur_d = (re_ * torch.bmm(Si, re_.unsqueeze(-1)).squeeze(-1)).sum(-1) + \
                        (ro_ * torch.bmm(Si, ro_.unsqueeze(-1)).squeeze(-1)).sum(-1)
            H = torch.bmm(J.transpose(1, 2), JW) + diag_prior
            H[:, d_idx, d_idx] += 1e-6 * torch.clamp(torch.diagonal(H, dim1=-2, dim2=-1), min=1.0)
            dlf = lf[ai] - now_mod.LOGF_MEAN
            gp = torch.cat(
                [torch.zeros((Ba, 6), dtype=torch.float64, device=device), dlf.unsqueeze(-1), c[ai]], -1
            ) * prior.unsqueeze(0)
            rhs = torch.bmm(JW.transpose(1, 2), rv.unsqueeze(-1)).squeeze(-1) - gp
            Wh, invh, okh = blocked_cholesky_factor(H, nb=nb, use_cu_small=use_cu)
            step = blocked_cholesky_solve(Wh, invh, rhs, nb=nb)
            cur = 0.5 * (cur_d + prior[6] * dlf * dlf + (prior[7:].unsqueeze(0) * c[ai] * c[ai]).sum(-1))
            acc = torch.zeros(Ba, dtype=torch.bool, device=device)
            for a_s in (1.0, 0.5, 0.25):
                pend = torch.where(~acc)[0]
                if pend.numel() == 0:
                    break
                gi = ai[pend]
                st = a_s * step[pend]
                Rn = torch.bmm(now_mod._rotvec_to_mat_torch(st[:, :3]), R[gi])
                tn = t[gi] + st[:, 3:6]
                lfn = torch.clamp(lf[gi] + st[:, 6], lf_min, lf_max)
                cn = c[gi] + st[:, 7:]
                Xn = Pt["Tc"].unsqueeze(0) + torch.matmul(cn, Pt["B_flat"].T).view(len(pend), L, 3)
                Xcn = torch.bmm(Xn, Rn.transpose(1, 2)) + tn.unsqueeze(1)
                zn = torch.clamp(Xcn[:, :, 2], min=0.05)
                fin = torch.exp(lfn).unsqueeze(1) / zn
                pn = torch.stack([fin * Xcn[:, :, 0] + now_mod.PX_CX, fin * Xcn[:, :, 1] + now_mod.PX_CY], -1)
                rnv = yv[gi] - pn.reshape(len(pend), 2 * L)
                if w_d is not None:
                    vd = (wv[gi] * rnv * rnv).sum(-1)
                else:
                    Sip = Sinv[gi]
                    rne, rno = rnv[:, 0::2], rnv[:, 1::2]
                    vd = (rne * torch.bmm(Sip, rne.unsqueeze(-1)).squeeze(-1)).sum(-1) + \
                         (rno * torch.bmm(Sip, rno.unsqueeze(-1)).squeeze(-1)).sum(-1)
                dlfn = lfn - now_mod.LOGF_MEAN
                ok = okh[pend] & (Xcn[:, :, 2].min(1).values >= 0.05) & (
                    0.5 * (vd + prior[6] * dlfn * dlfn + (prior[7:].unsqueeze(0) * cn * cn).sum(-1)) <= cur[pend] + 1e-6
                )
                if ok.any():
                    ol = torch.where(ok)[0]
                    op = pend[ol]
                    og = ai[op]
                    R[og], t[og], lf[og], c[og] = Rn[ol], tn[ol], lfn[ol], cn[ol]
                    acc[op] = True
            active[ai] = acc & (torch.linalg.norm(step, dim=-1) >= 1e-3)

        _, J = now_mod._fwd_and_jac_batch_torch(Pt, R, t, lf, c)
        if w_d is not None:
            JW = J * wv.unsqueeze(-1)
        else:
            JW = torch.empty_like(J)
            JW[:, 0::2, :] = torch.bmm(Sinv, J[:, 0::2, :])
            JW[:, 1::2, :] = torch.bmm(Sinv, J[:, 1::2, :])
        H_f = torch.bmm(J.transpose(1, 2), JW) + diag_prior
        Wf, invf, _ = blocked_cholesky_factor(H_f, nb=nb, use_cu_small=use_cu)
        H_inv = blocked_cholesky_inv(Wf, invf, nb=nb)
        if sand is not None:
            Je = J[:, 0::2, :].transpose(1, 2) * w_d.unsqueeze(1)
            Jo = J[:, 1::2, :].transpose(1, 2) * w_d.unsqueeze(1)
            meat = torch.bmm(Je, torch.bmm(sand, Je.transpose(1, 2))) + \
                   torch.bmm(Jo, torch.bmm(sand, Jo.transpose(1, 2))) + diag_prior
            Cov = torch.bmm(H_inv, torch.bmm(meat, H_inv))
        else:
            Cov = H_inv
        alpha_out[s:e] = c[:, :K_id].cpu().numpy()
        cov_out[s:e] = Cov[:, 7:7 + K_id, 7:7 + K_id].cpu().numpy()
        del J, JW, H_f, Wf, invf, H_inv, Cov, Sinv, sand
        torch.cuda.empty_cache()
    return alpha_out, cov_out


def fit_eb_gpu_t4(
    P: dict,
    lins: list[dict],
    *,
    per_region: bool,
    with_corr: bool,
    init_s=None,
    init_corr=None,
    maxiter: int = 60,
    label: str = "eb_gpu",
    cfg: dict,
    eb_batch: int = 10,
) -> dict:
    """Exact port of diag_mod.fit_eb_with_fun running (B, 1426, 1426) Cholesky on Tesla T4."""
    device = cfg["device"]
    nb = int(cfg["nb"])
    use_cu = bool(cfg["use_cu_small"])

    n_s = len(now_mod.REGION_NAMES) if per_region else 1
    m = P["L"]
    n_eb = len(lins)
    reg_of_np = P["reg_of7"] if per_region else np.zeros(m, dtype=np.int32)
    reg_of_t = torch.as_tensor(reg_of_np, dtype=torch.long, device=device)
    D_t = torch.as_tensor(P["Dist"], dtype=torch.float64, device=device)
    eye_m = torch.eye(m, dtype=torch.float64, device=device)
    idx_even = torch.arange(0, 2 * m, 2, device=device)
    idx_odd = torch.arange(1, 2 * m, 2, device=device)
    diag_2m = torch.arange(0, 2 * m, device=device)

    # Pre-stage all EB linearizations on GPU once (50 * 16.3 MB = ~815 MB << 15 GB T4 VRAM)
    APAt_all = torch.as_tensor(np.stack([x["APAt"] for x in lins]), dtype=torch.float64, device=device)
    rv_all = torch.as_tensor(np.stack([x["r_lin"] for x in lins]), dtype=torch.float64, device=device)
    sig_all = torch.as_tensor(np.stack([x["sig"] for x in lins]), dtype=torch.float64, device=device)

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

    def eval_obj(th: np.ndarray):
        nonlocal eval_count
        log_s = th[:n_s]
        s_reg_t = torch.as_tensor(np.exp(log_s), dtype=torch.float64, device=device)
        if with_corr:
            rho = float(1.0 / (1.0 + np.exp(-np.clip(th[n_s], -12.0, 12.0))))
            ell = float(np.exp(th[n_s + 1]))
            Kmat = torch.exp(-0.5 * (D_t / ell) ** 2)
            Cmat = (1.0 - rho) * eye_m + rho * Kmat
            KmI = Kmat - eye_m
            dK_dl = Kmat * ((D_t / ell) ** 2)
        else:
            rho, ell = 0.0, 0.01
            Cmat = KmI = dK_dl = None

        total_t = torch.zeros((), dtype=torch.float64, device=device)
        grad_s_t = torch.zeros(n_s, dtype=torch.float64, device=device)
        grad_rho_t = torch.zeros((), dtype=torch.float64, device=device)
        grad_ell_t = torch.zeros((), dtype=torch.float64, device=device)

        for a in range(0, n_eb, eb_batch):
            b = min(a + eb_batch, n_eb)
            sv = sig_all[a:b] * s_reg_t[reg_of_t].unsqueeze(0)  # (B, m)
            M = APAt_all[a:b].clone()
            if with_corr:
                osv = sv.unsqueeze(2) * sv.unsqueeze(1)
                Sp = osv * Cmat.unsqueeze(0)
                M[:, 0::2, 0::2] += Sp
                M[:, 1::2, 1::2] += Sp
            else:
                sv2 = sv * sv
                M[:, idx_even, idx_even] += sv2
                M[:, idx_odd, idx_odd] += sv2
            M[:, diag_2m, diag_2m] += 1e-6

            Wm, invm, okm = blocked_cholesky_factor(M, nb=nb, use_cu_small=use_cu)
            if not bool(okm.all()):
                return 1e18, np.zeros_like(th)
            rv = rv_all[a:b]
            alpha = blocked_cholesky_solve(Wm, invm, rv, nb=nb)
            total_t += 0.5 * (blocked_logdet(Wm) + (rv * alpha).sum(dim=-1)).sum()

            Minv = blocked_cholesky_inv(Wm, invm, nb=nb)
            G = 0.5 * (Minv - alpha.unsqueeze(2) * alpha.unsqueeze(1))
            Gp = G[:, 0::2, 0::2] + G[:, 1::2, 1::2]

            if with_corr:
                gs = 2.0 * (Gp * Sp).sum(dim=-1)  # (B, m)
                grad_s_t.scatter_add_(0, reg_of_t, gs.sum(dim=0))
                Gp_osv = Gp * osv
                grad_rho_t += (Gp_osv * KmI.unsqueeze(0)).sum() * (rho * (1.0 - rho))
                grad_ell_t += (Gp_osv * (rho * dK_dl).unsqueeze(0)).sum()
            else:
                gdiag = torch.diagonal(Gp, dim1=-2, dim2=-1)
                gs = 2.0 * gdiag * (sv * sv)
                grad_s_t.scatter_add_(0, reg_of_t, gs.sum(dim=0))

        grad = np.zeros_like(th)
        grad[:n_s] = grad_s_t.cpu().numpy() + 2e-2 * log_s
        if with_corr:
            grad[n_s] = float(grad_rho_t.item())
            grad[n_s + 1] = float(grad_ell_t.item())
        fval = float(total_t.item()) + 1e-2 * float(np.sum(log_s ** 2))
        eval_count += 1
        if eval_count == 1 or eval_count % 10 == 0:
            print(
                f"    [{label}] nfev={eval_count:3d} fun={fval:10.2f} "
                f"rho={rho:.3f} ell={ell * 100:.2f}cm ({time.perf_counter() - t0:.1f}s)",
                flush=True,
            )
        return fval, grad

    res = optimize.minimize(
        eval_obj, x0, method="L-BFGS-B", jac=True, bounds=bounds,
        options=dict(maxiter=maxiter, ftol=1e-5),
    )
    del APAt_all, rv_all, sig_all
    torch.cuda.empty_cache()

    th = res.x
    s_reg = np.exp(th[:n_s]) if per_region else np.repeat(np.exp(th[0]), len(now_mod.REGION_NAMES))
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


def compute_gls_emp_lw_gpu_t4(
    P: dict,
    warm_lins: list[dict],
    par_w: dict,
    pick_eb: list[int],
    al_ref: np.ndarray,
    ckpt_dir: Path,
    *,
    cfg: dict,
    s2m_device=None,
    batch_size: int = 16,
) -> tuple[dict, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Batched Tesla T4 GPU implementation of empirical Ledoit-Wolf GLS-sandwich."""
    m_npz = ckpt_dir / "esrc_method_gls_global_sand_emp_lw.npz"
    diag_json = ckpt_dir / "esrc_gls_emp_lw_diag.json"
    if m_npz.exists() and diag_json.exists():
        md = np.load(m_npz, allow_pickle=False)
        diag_info = json.loads(diag_json.read_text(encoding="utf-8"))
        print("[cache fit] gls_global_sand_emp_lw", flush=True)
        return (diag_info, md["alpha_id"], md["meas_pred_mm"], md["meas_sd_mm"],
                md["vtx_sd_iso_mm"], md["vtx_sd_norm_mm"])

    device = cfg["device"]
    nb = int(cfg["nb"])
    use_cu = bool(cfg["use_cu_small"])

    N, L, K_id = len(warm_lins), P["L"], P["K_id"]
    prior = P["prior_map"]
    s_w = np.asarray(par_w["s_reg"], dtype=np.float64)
    rho_w = float(par_w["rho"])
    C_w_np = (1.0 - rho_w) * np.eye(L) + rho_w * now_mod.se_kernel(P["Dist"], float(par_w["ell"]))

    # Pass 1 on small unlabeled pick_eb set (exact CPU helper gives cached ref + sandwich identity check)
    t0 = time.perf_counter()
    phis, dfs, Z_rows = [], [], []
    fit0 = None
    for k_i, idx in enumerate(pick_eb):
        fit = conf_mod._fit_gls_one(P, warm_lins[idx], C_w_np, s_w, n_gn=3)
        if k_i == 0:
            fit0 = fit
        phis.append(fit["phi"])
        dfs.append(fit["eff_df"])
        z_i = fit["resid"] / np.maximum(fit["sig"][:, None], 1e-6)
        Z_rows.append(z_i[:, 0])
        Z_rows.append(z_i[:, 1])

    df_mean = float(np.mean(dfs))
    lev_factor = float((2.0 * L) / max(2.0 * L - df_mean, 1.0))
    Z_mat = np.asarray(Z_rows, dtype=np.float64)
    lw = conf_mod.ledoit_wolf_corr_from_rows(Z_mat)
    C_lw_np = lw["C_lw"] * lev_factor
    sand_id_err = conf_mod.verify_sandwich_identity(fit0["J"], fit0["Sinv"], prior)
    if sand_id_err > 1e-8:
        raise RuntimeError(f"Sandwich algebra identity failed: {sand_id_err}")
    phis_arr = np.asarray(phis, dtype=np.float64)
    print(f"  [emp_lw Pass 1: n_eb={len(pick_eb)}] {time.perf_counter() - t0:.1f}s | df={df_mean:.1f} "
          f"phi_med={np.median(phis_arr):.4f} shrink={lw['shrinkage']:.4f} sand_err={sand_id_err:.2e}",
          flush=True)

    # Pass 2 batched on T4 GPU
    Pt = now_mod._stage_problem_torch(P, device)
    prior_t = Pt["prior_map"]
    diag_prior = torch.diag(prior_t).unsqueeze(0)
    d_idx = torch.arange(7 + P["K"], device=device)
    eye_m = torch.eye(L, dtype=torch.float64, device=device)
    lf_min, lf_max = float(np.log(250.0)), float(np.log(3500.0))
    sr_t = torch.as_tensor(s_w, dtype=torch.float64, device=device)
    Cw_t = torch.as_tensor(C_w_np, dtype=torch.float64, device=device)
    Clw_t = torch.as_tensor(C_lw_np, dtype=torch.float64, device=device)

    V_hm = len(P["hm_in_se"])
    B_hm = P["se_B_id"][P["hm_in_se"]]
    B_hm_flat = B_hm.reshape(V_hm * 3, K_id)
    B_hm_t = torch.as_tensor(B_hm_flat, dtype=torch.float32, device=device)
    B_hm3_t = torch.as_tensor(B_hm, dtype=torch.float32, device=device)
    se_T, se_B, se_tris, hm_idx = P["se_T"], P["se_B_id"], P["se_tris"], P["hm_in_se"]

    al_out = np.zeros((N, K_id), dtype=np.float64)
    diag_cov_out = np.zeros((N, K_id), dtype=np.float64)
    meas_pred = np.zeros((N, len(now_mod.NOW_MEAS_NAMES)), dtype=np.float64)
    meas_sd = np.zeros((N, len(now_mod.NOW_MEAS_NAMES)), dtype=np.float64)
    sd_iso = np.zeros((N, V_hm), dtype=np.float32)
    sd_norm = np.zeros((N, V_hm), dtype=np.float32)
    min_eig_worst = 1e18

    t1 = time.perf_counter()
    for s in range(0, N, batch_size):
        e = min(s + batch_size, N)
        B = e - s
        R = torch.as_tensor(np.stack([warm_lins[i]["R"] for i in range(s, e)]), dtype=torch.float64, device=device)
        t = torch.as_tensor(np.stack([warm_lins[i]["t"] for i in range(s, e)]), dtype=torch.float64, device=device)
        lf = torch.as_tensor([float(warm_lins[i]["lf"]) for i in range(s, e)], dtype=torch.float64, device=device)
        c = torch.as_tensor(np.stack([warm_lins[i]["c"] for i in range(s, e)]), dtype=torch.float64, device=device)
        yv = torch.as_tensor(np.stack([warm_lins[i]["y"].reshape(-1) for i in range(s, e)]), dtype=torch.float64, device=device)
        sig_t = torch.as_tensor(np.stack([warm_lins[i]["sig"] for i in range(s, e)]), dtype=torch.float64, device=device)

        sv = sig_t * sr_t[Pt["reg_of7"]].unsqueeze(0)
        Sp = sv.unsqueeze(2) * Cw_t.unsqueeze(0) * sv.unsqueeze(1) + 1e-8 * eye_m.unsqueeze(0)
        Ws, invs, oks = blocked_cholesky_factor(Sp, nb=nb, use_cu_small=use_cu)
        if not bool(oks.all()):
            raise RuntimeError("Working GLS covariance not SPD in emp_lw GPU pass")
        Sinv = blocked_cholesky_inv(Ws, invs, nb=nb)
        del Ws, invs, Sp

        active = torch.ones(B, dtype=torch.bool, device=device)
        for _ in range(3):
            if not active.any():
                break
            ai = torch.where(active)[0]
            Ba = int(ai.numel())
            pred, J = now_mod._fwd_and_jac_batch_torch(Pt, R[ai], t[ai], lf[ai], c[ai])
            rv = yv[ai] - pred.reshape(Ba, 2 * L)
            Si = Sinv[ai]
            JW = torch.empty_like(J)
            JW[:, 0::2, :] = torch.bmm(Si, J[:, 0::2, :])
            JW[:, 1::2, :] = torch.bmm(Si, J[:, 1::2, :])
            re_, ro_ = rv[:, 0::2], rv[:, 1::2]
            cur_d = (re_ * torch.bmm(Si, re_.unsqueeze(-1)).squeeze(-1)).sum(-1) + \
                    (ro_ * torch.bmm(Si, ro_.unsqueeze(-1)).squeeze(-1)).sum(-1)
            H = torch.bmm(J.transpose(1, 2), JW) + diag_prior
            H[:, d_idx, d_idx] += 1e-6 * torch.clamp(torch.diagonal(H, dim1=-2, dim2=-1), min=1.0)
            dlf = lf[ai] - now_mod.LOGF_MEAN
            gp = torch.cat(
                [torch.zeros((Ba, 6), dtype=torch.float64, device=device), dlf.unsqueeze(-1), c[ai]], -1
            ) * prior_t.unsqueeze(0)
            rhs = torch.bmm(JW.transpose(1, 2), rv.unsqueeze(-1)).squeeze(-1) - gp
            Wh, invh, okh = blocked_cholesky_factor(H, nb=nb, use_cu_small=use_cu)
            step = blocked_cholesky_solve(Wh, invh, rhs, nb=nb)
            cur = 0.5 * (cur_d + prior_t[6] * dlf * dlf + (prior_t[7:].unsqueeze(0) * c[ai] * c[ai]).sum(-1))
            acc = torch.zeros(Ba, dtype=torch.bool, device=device)
            for a_s in (1.0, 0.5, 0.25):
                pend = torch.where(~acc)[0]
                if pend.numel() == 0:
                    break
                gi = ai[pend]
                st = a_s * step[pend]
                Rn = torch.bmm(now_mod._rotvec_to_mat_torch(st[:, :3]), R[gi])
                tn = t[gi] + st[:, 3:6]
                lfn = torch.clamp(lf[gi] + st[:, 6], lf_min, lf_max)
                cn = c[gi] + st[:, 7:]
                Xn = Pt["Tc"].unsqueeze(0) + torch.matmul(cn, Pt["B_flat"].T).view(len(pend), L, 3)
                Xcn = torch.bmm(Xn, Rn.transpose(1, 2)) + tn.unsqueeze(1)
                zn = torch.clamp(Xcn[:, :, 2], min=0.05)
                fin = torch.exp(lfn).unsqueeze(1) / zn
                pn = torch.stack([fin * Xcn[:, :, 0] + now_mod.PX_CX, fin * Xcn[:, :, 1] + now_mod.PX_CY], -1)
                rnv = yv[gi] - pn.reshape(len(pend), 2 * L)
                Sip = Sinv[gi]
                rne, rno = rnv[:, 0::2], rnv[:, 1::2]
                vd = (rne * torch.bmm(Sip, rne.unsqueeze(-1)).squeeze(-1)).sum(-1) + \
                     (rno * torch.bmm(Sip, rno.unsqueeze(-1)).squeeze(-1)).sum(-1)
                dlfn = lfn - now_mod.LOGF_MEAN
                ok = okh[pend] & (Xcn[:, :, 2].min(1).values >= 0.05) & (
                    0.5 * (vd + prior_t[6] * dlfn * dlfn + (prior_t[7:].unsqueeze(0) * cn * cn).sum(-1)) <= cur[pend] + 1e-6
                )
                if ok.any():
                    ol = torch.where(ok)[0]
                    op = pend[ol]
                    og = ai[op]
                    R[og], t[og], lf[og], c[og] = Rn[ol], tn[ol], lfn[ol], cn[ol]
                    acc[op] = True
            active[ai] = acc & (torch.linalg.norm(step, dim=-1) >= 1e-3)

        _, J = now_mod._fwd_and_jac_batch_torch(Pt, R, t, lf, c)
        JW = torch.empty_like(J)
        JW[:, 0::2, :] = torch.bmm(Sinv, J[:, 0::2, :])
        JW[:, 1::2, :] = torch.bmm(Sinv, J[:, 1::2, :])
        H_f = torch.bmm(J.transpose(1, 2), JW) + diag_prior
        Wf, invf, _ = blocked_cholesky_factor(H_f, nb=nb, use_cu_small=use_cu)
        H_inv = blocked_cholesky_inv(Wf, invf, nb=nb)
        Je = JW[:, 0::2, :].transpose(1, 2)
        Jo = JW[:, 1::2, :].transpose(1, 2)
        Sm_lw = sig_t.unsqueeze(2) * Clw_t.unsqueeze(0) * sig_t.unsqueeze(1)
        M_lw = torch.bmm(Je, torch.bmm(Sm_lw, Je.transpose(1, 2))) + \
               torch.bmm(Jo, torch.bmm(Sm_lw, Jo.transpose(1, 2))) + diag_prior
        Cov_id = torch.bmm(H_inv, torch.bmm(M_lw, H_inv))[:, 7:7 + K_id, 7:7 + K_id]
        Cov_id_np = Cov_id.cpu().numpy()
        al_np = c[:, :K_id].cpu().numpy()

        for k in range(B):
            i = s + k
            Cov_i, me = conf_mod._psd_check_and_clip(Cov_id_np[k], "gls_global_sand_emp_lw")
            min_eig_worst = min(min_eig_worst, me)
            al_out[i] = al_np[k]
            diag_cov_out[i] = np.diag(Cov_i)
            mp, ms = conf_mod._meas_stats_from_cov(P, al_np[k], Cov_i)
            meas_pred[i], meas_sd[i] = mp, ms
            V_i = se_T + np.einsum("vdk,k->vd", se_B, al_np[k])
            n_v = now_mod.compute_vertex_normals(V_i, se_tris)[hm_idx]
            C_t = torch.as_tensor(Cov_i, dtype=torch.float32, device=device)
            U = torch.matmul(B_hm_t, C_t)
            var_3d = (U * B_hm_t).sum(dim=-1).view(V_hm, 3).sum(dim=-1)
            sd_iso[i] = (torch.sqrt(torch.clamp(var_3d / 3.0, min=1e-12)) * 1000.0).cpu().numpy()
            n_t = torch.as_tensor(n_v, dtype=torch.float32, device=device)
            g_v = (n_t.unsqueeze(-1) * B_hm3_t).sum(dim=1)
            var_n = (torch.matmul(g_v, C_t) * g_v).sum(dim=-1)
            sd_norm[i] = (torch.sqrt(torch.clamp(var_n, min=1e-12)) * 1000.0).cpu().numpy()

        del Sinv, J, JW, H_f, Wf, invf, H_inv, Sm_lw, M_lw, Cov_id
        torch.cuda.empty_cache()
        if N >= 200 and (e % 256 == 0 or e == N):
            print(f"    [emp_lw GPU] {e}/{N} ({time.perf_counter() - t1:.1f}s)", flush=True)

    max_dalpha = float(np.max(np.abs(al_out - al_ref)))
    print(f"  [emp_lw GPU Pass 2] {N} imgs in {time.perf_counter() - t1:.1f}s | max|dalpha|={max_dalpha:.3e} | min_eig={min_eig_worst:.3e}",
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


# ----------------------------------------------------------------------------- fast GPU ICP + Ericson S2M
def _umeyama_from_gpu_pairs(src: torch.Tensor, dst: torch.Tensor, with_scale: bool) -> tuple[float, np.ndarray, np.ndarray]:
    """Compute 3x3 cross-covariance on GPU; transfer only 120 bytes to CPU for SVD."""
    mu_s = src.mean(dim=0)
    mu_d = dst.mean(dim=0)
    S = src - mu_s
    D = dst - mu_d
    n = float(src.shape[0])
    cov = ((D.transpose(0, 1) @ S) / n).cpu().numpy()
    var_s = float(((S * S).sum() / n).item())
    mu_s_np = mu_s.cpu().numpy()
    mu_d_np = mu_d.cpu().numpy()
    U, sig, Vt = np.linalg.svd(cov)
    det_sign = 1.0 if np.linalg.det(U @ Vt) >= 0 else -1.0
    dm = np.array([1.0, 1.0, det_sign])
    R = U @ np.diag(dm) @ Vt
    s = float(np.sum(sig * dm) / max(var_s, 1e-12)) if with_scale else 1.0
    t = mu_d_np - s * (R @ mu_s_np)
    return s, R, t


_ORIG_ICP_ALIGN_AND_S2M = now_mod.icp_align_and_s2m


def icp_align_and_s2m_fast_gpu(
    scan_v: np.ndarray,
    pred_v: np.ndarray,
    pred_tris: np.ndarray,
    pred_inc: np.ndarray,
    scan_lm7: np.ndarray,
    pred_lm7: np.ndarray,
    *,
    with_scale: bool = False,
    n_icp: int = 15,
    k_nn: int = 2,
    device=None,
    pred_tree=None,
    tri_v_f32=None,
    skip_s2m: bool = False,
) -> tuple[np.ndarray, np.ndarray, float]:
    """Drop-in fast GPU ICP + exact Ericson S2M transferring only 3x3 covariance per iteration."""
    if device is None or device.type != "cuda":
        return _ORIG_ICP_ALIGN_AND_S2M(
            scan_v, pred_v, pred_tris, pred_inc, scan_lm7, pred_lm7,
            with_scale=with_scale, n_icp=n_icp, k_nn=k_nn,
            device=device, pred_tree=pred_tree, tri_v_f32=tri_v_f32, skip_s2m=skip_s2m,
        )

    s, R, t = now_mod.umeyama_align(pred_lm7, scan_lm7, with_scale=with_scale)
    lm_err = float(np.sqrt(np.mean(np.sum((s * (pred_lm7 @ R.T) + t - scan_lm7) ** 2, axis=1))))

    stride = max(1, len(scan_v) // 4000)
    sv_sub = scan_v[::stride]
    sv_t = torch.as_tensor(sv_sub, dtype=torch.float32, device=device)
    pv_d = torch.as_tensor(s * (pred_v @ R.T) + t, dtype=torch.float64, device=device)
    pv_t = pv_d.float()
    eye3 = np.eye(3, dtype=np.float64)

    for _ in range(n_icp):
        D = torch.cdist(sv_t, pv_t)
        nn_d, nn_idx = D.min(dim=1)
        med = torch.median(nn_d)
        keep = nn_d <= torch.clamp(2.5 * med, min=5.0, max=25.0)
        if int(keep.sum().item()) < 20:
            break
        si, Ri, ti = _umeyama_from_gpu_pairs(pv_d[nn_idx[keep]], sv_t[keep].double(), with_scale=with_scale)
        Ri_t = torch.as_tensor(Ri.T, dtype=torch.float64, device=device)
        ti_t = torch.as_tensor(ti, dtype=torch.float64, device=device)
        pv_d = si * (pv_d @ Ri_t) + ti_t
        pv_t = pv_d.float()
        if (abs(si - 1.0) < 1e-4
                and float(np.linalg.norm(ti)) < 0.02
                and float(np.linalg.norm(Ri - eye3)) < 5e-4):
            break

    pv = pv_d.cpu().numpy()
    if skip_s2m:
        return np.zeros(0, dtype=np.float64), pv, lm_err

    tri_v = torch.as_tensor(pv[pred_tris], dtype=torch.float32, device=device)
    inc_t = torch.as_tensor(pred_inc, dtype=torch.long, device=device)
    dists = np.empty(len(scan_v), dtype=np.float32)
    chunk = 2048
    for a in range(0, len(scan_v), chunk):
        b = min(a + chunk, len(scan_v))
        q = torch.as_tensor(scan_v[a:b], dtype=torch.float32, device=device)
        Dq = torch.cdist(q, pv_t)
        top_v = torch.topk(Dq, k=k_nn, dim=1, largest=False).indices
        cand_f = inc_t[top_v].reshape(b - a, -1)
        valid = cand_f >= 0
        cand_safe = torch.clamp(cand_f, min=0)
        tris_q = tri_v[cand_safe]
        pq = q.unsqueeze(1).expand(-1, cand_f.shape[1], -1)
        td = now_mod.ericson_point_to_tri_torch(pq, tris_q[:, :, 0], tris_q[:, :, 1], tris_q[:, :, 2])
        td = torch.where(valid, td, torch.full_like(td, 1e9))
        dists[a:b] = td.min(dim=1).values.cpu().numpy()
    return dists.astype(np.float64), pv, lm_err
