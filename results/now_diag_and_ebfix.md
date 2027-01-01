# NoW Bias Decomposition & Multi-Start 7-Region EB Summary

- **Date**: 2027-01-01
- **Code & Commit**: `https://github.com/2422725977/gnm-uq` (`experiments/colab_now_diag_and_ebfix.py`, commit `d1e5b8f`)
- **Input Checkpoints**: `MyDrive/gnm-uq/checkpoints/now_3d_audit/` (`now_glr_vit_large.npz`, `now_warm_fits.npz`, `now_3d_audit_summary.json`, `now_method_*.npz`). Original `results/now_3d_audit_summary.json` is unmodified.
- **Output Data**: `results/now_diag_and_ebfix.json` (`93,222` bytes; `max_identity_err_mm = 0.0`, `DIAG_EXIT_CODE=0`).

---

## Part A: 3-Way Decomposition of NoW 6-Distance Bias

### 1. GNM Template & Pure 3D-to-3D Oracle Fit onto the 20 GT Scans (Zero 2D Images)

- **Template (`alpha = 0`) vs GT scans**: `s_template_icp` mean `1.0034`, median `1.0043`, std `0.0422` (`p10–p90`: `0.9476–1.0441`), rigid S2M median `1.43 mm`.
  - Despite near-unit global scale, template `outer_eye_dist` is `87.68 mm` vs GT `.pp` mean `92.16 mm` (`-4.49 mm`), whereas the other 5 distances differ by `+0.26` to `+1.40 mm` (`inner_eye_dist`: `36.73` vs `36.10`; `mouth_width`: `50.66` vs `50.39`; `nose_height`: `49.87` vs `49.22`; `eye_mouth_L`: `73.01` vs `72.20`; `eye_mouth_R`: `72.87` vs `71.47`).
- **Local synthetic ridge-regularization calibration (before Colab run)**: On a noiseless synthetic GNM mesh cropped with the NoW face radius, `reg_lam = 1.0` overfitted weakly constrained directions (`alpha_rms = 0.924` vs true `0.659`, spurious `outer_eye_gap = -2.597 mm`), whereas `reg_lam = 25.0` gave `s2m = 0.124 mm`, `outer_eye_gap = -0.003 mm`, `max_gap = 0.175 mm`. Accordingly, `oracle_3d_reg` (`reg_lam = 25.0`) is the primary reference below; `oracle_3d_light` (`reg_lam = 1.0`) is reported for sensitivity.

| Oracle Fit | `reg_lam` | S2M med (max) mm | S2M mean (mm) | `alpha_rms` mean (max) | `outer_eye` gap (mm) | `inner_eye` gap (mm) | `mouth_w` gap (mm) | `nose_h` gap (mm) | `eye_mouth_L` gap (mm) | `eye_mouth_R` gap (mm) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `oracle_3d_reg` | 25.0 | 0.374 (0.545) | 0.492 | 0.404 (0.516) | -3.82 ± 4.82 | +0.65 ± 3.27 | +0.21 ± 3.71 | +1.33 ± 1.27 | +0.39 ± 2.62 | +1.02 ± 2.54 |
| `oracle_3d_light` | 1.0 | 0.260 (0.396) | 0.346 | 1.277 (1.707) | -4.86 ± 5.40 | +1.03 ± 3.94 | +0.56 ± 4.05 | +0.98 ± 1.47 | -0.63 ± 2.95 | +0.05 ± 2.87 |

Per-landmark mean offset (`oracle_reg25 - GT_pp`) in canonical GNM head frame (`mm`):

| Landmark | Mean `[dx, dy, dz]` | `|mean|` | `mean |.|` | Signed normal | Tangential |
|---|---:|---:|---:|---:|---:|
| `R_outer_eye (sp36)` | `(+2.21, +1.24, +0.34)` | 2.55 | 3.84 | +0.25 | 3.55 |
| `R_inner_eye (sp39)` | `(-0.07, +0.88, -0.29)` | 0.93 | 2.44 | +0.14 | 2.07 |
| `L_inner_eye (sp42)` | `(+0.63, +1.08, -0.55)` | 1.37 | 2.43 | +0.50 | 2.10 |
| `L_outer_eye (sp45)` | `(-1.58, +1.28, -0.53)` | 2.10 | 3.93 | -0.43 | 3.45 |
| `nose_bottom (sp33)` | `(+0.40, -0.45, -0.20)` | 0.63 | 2.07 | +0.02 | 1.71 |
| `R_mouth (sp48)` | `(+0.52, +0.28, +0.71)` | 0.92 | 2.89 | +0.36 | 2.74 |
| `L_mouth (sp54)` | `(+0.78, -0.45, +0.48)` | 1.02 | 2.93 | +0.79 | 2.60 |

Both outer eye landmarks (`sp[36]`, `sp[45]`) lie inward toward the midline (`+2.21 mm` and `-1.58 mm` along x, total `3.79 mm` narrower) and upward (`+1.24` / `+1.28 mm` along y) relative to NoW `.pp` annotations, predominantly tangentially (`3.45–3.55 mm` vs normal `-0.43 / +0.25 mm`).

### 2. Additive Bias Decomposition (`total = scale + shape_glr + convention`, `max_err = 0.0`)

Weighted across the 352 validation images using `oracle_3d_reg` (`lam = 25.0`):

- **`s_icp` (`pred_v -> scan_v`, similarity ICP)**:
  - `naive`: mean `1.0071 ± 0.0453` (median `1.0096`, subj mean `0.956–1.083`, within-subj std `0.0316`)
  - `gnm_style`: mean `1.0044 ± 0.0645` (median `1.0081`, subj mean `0.958–1.081`, within-subj std `0.0523`)
  - `reg_diag_eb`: mean `0.9916 ± 0.0363` (median `0.9915`, subj mean `0.932–1.056`, within-subj std `0.0221`)
  - `gls_eb_global`: mean `0.9972 ± 0.0320` (median `0.9987`, subj mean `0.940–1.054`, within-subj std `0.0169`)
  - `gls_eb_reg`: mean `0.9908 ± 0.0324` (median `0.9923`, subj mean `0.931–1.046`, within-subj std `0.0177`)

| Method | `outer_eye_dist`: `tot = scale + shape + conv` | `inner_eye_dist`: `tot = scale + shape + conv` | `nose_height`: `tot = scale + shape + conv` | Overall: `tot = scale + shape + conv` |
|---|---|---|---|---|
| `naive` | `-5.29 = -0.52 - 1.26 - 3.50` | `-0.52 = -0.18 - 1.16 + 0.82` | `+1.16 = -0.33 + 0.13 + 1.36` | `-0.89 = -0.36 - 0.61 + 0.08` |
| `gnm_style` | `-4.89 = -0.12 - 1.26 - 3.50` | `-0.19 = +0.04 - 1.05 + 0.82` | `+1.57 = -0.14 + 0.35 + 1.36` | `-0.46 = -0.09 - 0.45 + 0.08` |
| `reg_diag_eb` | `-4.59 = +0.77 - 1.85 - 3.50` | `+0.05 = +0.33 - 1.11 + 0.82` | `+1.82 = +0.42 + 0.04 + 1.36` | `+0.00 = +0.55 - 0.63 + 0.08` |
| `gls_eb_global` | `-5.19 = +0.25 - 1.94 - 3.50` | `-0.35 = +0.11 - 1.28 + 0.82` | `+1.65 = +0.12 + 0.17 + 1.36` | `-0.36 = +0.18 - 0.62 + 0.08` |
| `gls_eb_reg` | `-5.00 = +0.81 - 2.31 - 3.50` | `-0.25 = +0.35 - 1.42 + 0.82` | `+1.89 = +0.46 + 0.07 + 1.36` | `-0.09 = +0.58 - 0.75 + 0.08` |

Re-evaluating Track A after removing convention gap (`vs oracle_reg25`) and/or global scale (`s_icp * pred`):

| Method | `vs oracle_reg25` (RMSE / raw90 / LOSO W / bias%) | `vs oracle_light` (RMSE / raw90 / bias%) | `scaled vs GT` (RMSE / raw90 / bias%) | `scaled vs oracle_reg25` (RMSE / raw90 / LOSO W / bias%) |
|---|---|---|---|---|
| `naive` | `3.27 / 0.412 / 11.40 / 54.3%` | `3.56 / 0.398 / 62.6%` | `3.75 / 0.354 / 80.2%` | `2.80 / 0.466 / 9.33 / 57.2%` |
| `gnm_style` | `4.21 / 0.334 / 13.29 / 36.0%` | `4.47 / 0.335 / 44.2%` | `4.06 / 0.306 / 69.7%` | `3.15 / 0.411 / 10.32 / 43.5%` |
| `reg_diag_eb` | `2.73 / 0.336 / 8.78 / 52.9%` | `3.14 / 0.270 / 65.8%` | `3.79 / 0.232 / 83.8%` | `2.75 / 0.354 / 9.04 / 60.7%` |
| `gls_eb_global` | `2.38 / 0.368 / 7.82 / 59.6%` | `2.74 / 0.285 / 69.5%` | `3.69 / 0.175 / 89.5%` | `2.63 / 0.319 / 8.73 / 70.2%` |
| `gls_eb_reg` | `2.43 / 0.349 / 8.04 / 57.6%` | `2.86 / 0.268 / 69.6%` | `3.81 / 0.188 / 89.5%` | `2.70 / 0.328 / 9.08 / 69.9%` |

### 3. 2D GLR Reprojection Check at Nearest Active 713 Landmarks (`448×448` ROI)

| Pair | Observed mean (px) | `pred - obs` (px) | Mean % diff | RMSE (px) |
|---|---:|---:|---:|---:|
| `outer_eye_dist` | 95.8 | -0.10 | -0.11% | 0.49 |
| `inner_eye_dist` | 40.3 | +0.02 | +0.03% | 0.28 |
| `mouth_width` | 55.8 | +0.49 | +0.89% | 0.60 |
| `nose_height` | 68.0 | +0.35 | +0.52% | 0.46 |
| `eye_mouth_L` | 94.4 | -0.33 | -0.36% | 0.48 |
| `eye_mouth_R` | 94.9 | -0.10 | -0.11% | 0.29 |

### Part A Conclusions (Strict Facts)
1. **Landmark-definition mismatch accounts for most of the raw `outer_eye_dist` and `nose_height` bias**: `conv = -3.50 mm` out of `-4.59` to `-5.29 mm` for `outer_eye_dist` (and `+1.36 mm` out of `+1.16` to `+1.89 mm` for `nose_height`). `2D` reprojection shows negligible shrinkage on `outer_eye_dist` (`-0.11%`).
2. **Global metric scale is not the dominant bias term**: `s_icp` means sit between `0.9908` and `1.0071`; `scale_bias` is `-0.52` to `+0.81 mm` on `outer_eye_dist`. However, `gls_eb_global` cuts within-subject `s_icp` jitter from `0.0316` (`naive`) / `0.0523` (`gnm_style`) to `0.0169`.
3. **Even after removing both convention gap and global scale, cross-subject bias remains substantial**: against `oracle_reg25` (with or without `s_icp`), `bias_share` stays `36.0%–70.2%` and `raw_cov90` stays `0.319–0.466` (well below `0.90`). Note `oracle_3d_reg` itself leaves `0.374 mm` median S2M residual, and `outer_eye_dist` / `inner_eye_dist` still have `-1.26` to `-2.31 mm` and `-1.05` to `-1.42 mm` monocular `shape_glr_bias`.

---

## Part B: Multi-Start 7-Region NoW EB & In-Domain Re-Evaluation

Exact marginal NLL (including the `1e-2 * sum(log_s^2)` prior) evaluated on the same `35/35` converged NoW linearizations (reconstructed from `now_warm_fits.npz` in `2.5 s`):

| Fit / Start | Exact `fun` (NLL + L2) | `rho` | `ell` (cm) | `s_reg` | `nfev` | `success` |
|---|---:|---:|---:|---|---:|---|
| Cached `eb_temp` | `+18,054.78` | 0.0000 | 0.00 | `[0.39]×7` | — | True |
| Cached `eb_reg_diag` | `+5,341.31` | 0.0000 | 0.00 | `[0.18, 0.23, 0.11, 0.12, 0.30, 0.18, 0.87]` | — | True |
| Cached `eb_global` | `-18,951.55` | 0.9904 | 6.22 | `[1.39]×7` | — | True |
| Cached `eb_reg` (`from_reg_diag`) | `+5,338.01` | 0.0032 | 0.31 | `[0.18, 0.23, 0.11, 0.12, 0.30, 0.18, 0.87]` | — | True |
| `eb_global_refit` | `-18,951.56` | 0.9904 | 6.22 | `[1.39]×7` | 13 | True |
| `eb_reg:from_global` | `-19,916.81` | 0.9918 | 6.00 | `[1.86, 2.23, 1.08, 1.18, 1.43, 1.51, 1.30]` | 21 | True |
| **`eb_reg:balanced`** (best) | **`-19,916.85`** | **0.9918** | **5.99** | **`[1.86, 2.22, 1.08, 1.18, 1.42, 1.51, 1.30]`** | 16 | True |
| `eb_reg:from_reg_diag` | `+5,338.01` | 0.0032 | 0.31 | `[0.18, 0.23, 0.11, 0.12, 0.30, 0.18, 0.87]` | 17 | True |
| Reference: FFHQ `eb_global` on NoW-35 | `-18,907.28` | 0.9884 | 5.94 | `[1.30]×7` | — | — |
| Reference: FFHQ `eb_reg` on NoW-35 | `-18,888.72` | 0.9912 | 5.70 | `[1.97, 2.10, 1.94, 0.81, 1.49, 1.60, 1.14]` | — | — |

The previous NoW `eb_reg` failure (`rho = 0.0032`) was confirmed to be a local minimum triggered by initializing at `eb_reg_diag` (starting objective `+227,928.99`). Both `from_global` and `balanced` converge to the same basin (`-19,916.81 / -19,916.85`), `25,254.86` NLL units below `from_reg_diag` and `965.29` units below `eb_global`.

### In-Domain Multi-Start NoW Evaluation vs FFHQ Zero-Shot Transfer (`352` images / `20` subjects)

| Method | Source | Bias (mm) | RMSE (mm) | Raw90 | NLL | ECE | LOSO90 | W_mm | J6 LOSO | J6W (mm) | S2M_m med/mean | S2M_nm med/mean | Sp_n | AUSE | Bias% |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `gls_eb_global` | FFHQ | -0.36 | 4.13 | 0.204 | 22.85 | 0.408 | 0.887 | 13.20 | 0.903 | 21.07 | 1.07 / 1.32 | 0.91 / 1.12 | +0.117 | 0.371 | 86.8% |
| `gls_eb_now_global` | NoW | -0.36 | 4.14 | 0.200 | 23.60 | 0.409 | 0.887 | 13.21 | 0.901 | 21.14 | 1.07 / 1.32 | 0.91 / 1.12 | +0.113 | 0.371 | 86.8% |
| `gls_eb_reg` | FFHQ | -0.09 | 4.20 | 0.199 | 23.03 | 0.407 | 0.888 | 13.68 | 0.895 | 21.24 | 1.10 / 1.35 | 0.91 / 1.13 | +0.114 | 0.392 | 85.7% |
| `gls_eb_now_reg` | NoW (old) | -0.10 | 4.36 | 0.192 | 23.15 | 0.417 | 0.889 | 14.15 | 0.898 | 21.74 | 1.15 / 1.47 | 0.94 / 1.20 | +0.108 | 0.401 | 80.3% |
| `gls_eb_now_reg_ms` | NoW (MS) | -0.28 | 4.18 | 0.198 | 23.81 | 0.410 | 0.889 | 13.46 | 0.895 | 21.36 | 1.09 / 1.34 | 0.91 / 1.13 | +0.116 | 0.375 | 86.4% |
| `sandwich_eb` | FFHQ | -0.89 | 4.58 | 0.433 | 5.55 | 0.296 | 0.894 | 14.73 | 0.895 | 22.58 | 1.20 / 1.58 | 0.96 / 1.23 | +0.122 | 0.378 | 77.9% |
| `sandwich_eb_now` | NoW (old) | -0.89 | 4.58 | 0.252 | 13.58 | 0.382 | 0.891 | 14.62 | 0.898 | 22.01 | 1.20 / 1.58 | 0.96 / 1.23 | +0.105 | 0.398 | 77.9% |
| `sandwich_eb_now_ms` | NoW (MS) | -0.89 | 4.58 | 0.424 | 5.68 | 0.304 | 0.892 | 14.73 | 0.892 | 21.62 | 1.20 / 1.58 | 0.96 / 1.23 | +0.122 | 0.380 | 77.9% |

### Part B Conclusions (Strict Facts)
1. Initializing 7-region EB from `eb_reg_diag` caused the previously observed failure (`+5,338` vs `-19,917`); initializing from `eb_global` or a balanced starting point removes this failure consistently.
2. Once escaped from the local minimum, in-domain NoW EB and zero-shot FFHQ EB yield very similar 3D accuracy and uncertainty metrics (`gls_eb_now_global` `4.14 mm / 1.07 mm` vs FFHQ `4.13 mm / 1.07 mm`; `gls_eb_now_reg_ms` `4.18 mm / 1.09 mm` vs FFHQ `4.20 mm / 1.10 mm`; `sandwich_eb_now_ms` `raw90=0.424, NLL=5.68` vs FFHQ `0.433, 5.55`).
3. Weak Track C per-vertex rank correlation (`Sp_n = +0.113–+0.122`, `AUSE = 0.371–0.380`) and low uncalibrated 3D coverage (`Raw90 = 0.198–0.424`) remain unchanged after fixing the EB optimizer.
