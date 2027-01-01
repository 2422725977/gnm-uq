# Real-Data Label-Free EB (FFHQ) & Multi-Photo E2 / ICC Audit (LFW)

GNM Head v4 (`commit 69a73d4`, `L=713` non-eyeball landmarks, `16` gaze-joint eyeball landmarks excluded, `K_id=253`, `K_ex=383`) · `GLR edge_xxs` · FFHQ unlabeled EB `n_eb=35` (converged 35/35) · LFW E2 kept `198/200` images across `50` identities (`294` within-person pairs).

> **Scope caveat (R2-M2):** Repeated-measures E2 validates cross-photo variance calibration, repeatability, and component identifiability (ICC), NOT shared prior-shrinkage bias (which requires 3D ground truth).

> **Eyeball exclusion note:** `skinning_weights` in `gnm_head_v4.npz` shows the 16 `eyes` sclera landmarks are 100% bound to the `left_eye`/`right_eye` joints (`[0, 0, 0.5, 0.5]`), which our simplified NumPy fitter holds fixed at zero. Excluding them isolates unconfounded head/face/intraoral residual structure (for reference, the prior full-729 run gave `eyes: 5.97`, `rho=0.972, ell=5.98 cm`, `ok=False` at `maxiter=30`, and LFW `gls_eb_reg` `repRMSE=1.99 mm`, `sandwich_eb` `hit90=0.924` with `outer_eye_dist` over-inflated to `1.00`).

## Part A: Label-Free Empirical Bayes Estimates on Real FFHQ

- `eb_temp`: `τ_ML = 0.337` (nfev=7, ok=True, bounds=[])
- `eb_reg_diag`: `upper_lip:0.22, lower_lip:0.28, teeth:0.13, tongue:0.12, ears:0.22, hockey_mask:0.24, outer_skin:0.56` (ok=True, bounds=[])
- `eb_global`: `s = 0.957`, `ρ = 0.964`, `ℓ = 7.16 cm` (nfev=16, ok=True, bounds=[])
- `eb_reg`: `ρ = 0.976`, `ℓ = 6.34 cm` (nfev=68, ok=True, bounds=[])
  - `s_r`: `upper_lip:1.21, lower_lip:1.89, teeth:0.86, tongue:0.75, ears:0.89, hockey_mask:1.36, outer_skin:0.73`

## Part B: Zero-Label Transfer to LFW Multi-Photo E2 (Outer-4 + Dental Arch)

| Method | P(\|z_diff\|≤1.645) | Joint-4 hit | rms(z_diff) | MAD(z_diff) | Repeat RMSE (mm) | Pred sd (mm) | Outer-4 ICC | Dental ICC | Head ICC med | Teeth ICC med | ID comps ICC≥0.50 / ≥0.75 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| **Naive (1/σ̂²)** | 0.753 | 0.711 | 1.40 | 1.36 | 2.41 | 1.84 | 0.454 | 0.140 | 0.225 | 0.131 | 2 / 0 (<0.20: 133) |
| **GNM pwr=0.25** | 0.602 | 0.473 | 2.08 | 1.96 | 3.41 | 1.73 | 0.321 | 0.089 | 0.184 | 0.132 | 0 / 0 (<0.20: 171) |
| **Temp ML (FFHQ)** | 0.511 | 0.313 | 2.50 | 2.37 | 3.07 | 1.29 | 0.356 | 0.094 | 0.169 | 0.143 | 0 / 0 (<0.20: 182) |
| **RegDiag EB (FFHQ)** | 0.539 | 0.337 | 2.25 | 2.24 | 2.74 | 1.23 | 0.392 | 0.100 | 0.201 | 0.158 | 1 / 0 (<0.20: 139) |
| **Global EB GLS (FFHQ)** | 0.748 | 0.701 | 1.48 | 1.45 | 1.82 | 1.33 | 0.412 | 0.248 | 0.298 | 0.155 | 6 / 0 (<0.20: 94) |
| **Reg+Corr EB GLS (FFHQ)** | 0.728 | 0.639 | 1.53 | 1.50 | 1.93 | 1.31 | 0.467 | 0.082 | 0.307 | 0.164 | 7 / 0 (<0.20: 84) |
| **Sandwich EB (FFHQ)** | 0.848 | 0.830 | 1.11 | 1.05 | 2.41 | 2.67 | 0.454 | 0.140 | 0.225 | 0.131 | 2 / 0 (<0.20: 133) |

### Per-Measurement Breakdown (`naive` vs `gls_eb_reg` vs `sandwich_eb`)

| Measurement | Naive hit90 / rms_z / RMSE / ICC | Reg+Corr EB hit90 / rms_z / RMSE / ICC | Sandwich EB hit90 / rms_z / RMSE / ICC |
|---|---|---|---|
| `outer_eye_dist` | 0.73 / 1.46 / 2.01 mm / 0.57 | 0.76 / 1.46 / 1.41 mm / 0.65 | 0.88 / 1.01 / 2.01 mm / 0.57 |
| `nose_width` | 0.71 / 1.55 / 1.97 mm / 0.39 | 0.66 / 1.79 / 1.54 mm / 0.41 | 0.74 / 1.43 / 1.97 mm / 0.39 |
| `mouth_width` | 0.79 / 1.28 / 2.09 mm / 0.36 | 0.76 / 1.37 / 1.69 mm / 0.29 | 0.86 / 1.11 / 2.09 mm / 0.36 |
| `face_height` | 0.78 / 1.29 / 3.31 mm / 0.50 | 0.73 / 1.49 / 2.76 mm / 0.52 | 0.90 / 0.91 / 3.31 mm / 0.50 |
| `dental_arch_width` | 0.99 / 0.57 / 0.68 mm / 0.14 | 0.79 / 1.58 / 0.68 mm / 0.08 | 0.97 / 0.69 / 0.68 mm / 0.14 |

### 253-Component Effective Identifiability (`gls_eb_reg` vs `naive`)

- `gls_eb_reg`: `0/253` components with ICC≥0.75, `7/253` with ICC≥0.50, `84/253` with ICC<0.20; block medians: `head=0.307`, `eyes=0.000`, `teeth=0.164`; Spearman(`ICC_k`, `1 - PDI_k`) = `+0.478`.
- `naive`: `0/253` ICC≥0.75, `2/253` ICC≥0.50, `133/253` ICC<0.20; Spearman(`ICC_k`, `1 - PDI_k`) = `+0.273`.
