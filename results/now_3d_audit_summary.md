# NoW Validation 3D Ground-Truth Audit Summary

- **Date**: 2027-01-01
- **Codebase & Commit**: `https://github.com/2422725977/gnm-uq` (`colab_now_3d_audit.py` commit `60c7d23`, pinned `google/GNM` commit `69a73d4`)
- **Dataset**: NoW Benchmark Validation split — `352` images, `20` unique subjects, `20` 3D `.obj` scans (`mm`, median outer-eye distance `92.3 mm`), `20` `.pp` 7-landmark files; challenges: `multiview_neutral` (`108`), `multiview_expressions` (`114`), `multiview_occlusions` (`86`), `selfie` (`44`).
- **Landmarks & Fitter**: `GLR vit_large` (2-pass inference on Colab T4 via `ONNXRuntime(CUDA)`, `352/352`, `325.0 s`, `923.4 ms/img`); `713` non-eyeball landmarks (`16` sclera landmarks bound to eyeball-gaze joints excluded). Fitting & 3D ICP/S2M evaluation executed on NumPy/LAPACK CPU (`float64` fitting; `single-cKDTree` inverse ICP + `float32` Ericson `k_nn=2` point-to-triangle distance). Warm-start convergence: `352/352` (median `0.33 px`, p90 `0.49 px`, max `1.12 px`).
- **EB Sources**:
  - Primary (cross-domain zero-shot transfer, `eb_source = "ffhq_transfer"`): loaded from `ffhq_eb_stage.json` (`35` unlabeled FFHQ portraits, `713` landmarks, all `success=True`):
    - `eb_temp`: `tau_ML = 0.575`
    - `eb_reg_diag`: `[upper_lip:0.17, lower_lip:0.24, teeth:0.17, tongue:0.10, ears:0.31, hockey_mask:0.19, outer_skin:1.16]` (bound hit: `p3_lo`)
    - `eb_global`: `s = 1.299`, `rho = 0.988`, `ell = 5.94 cm`
    - `eb_reg`: `rho = 0.991`, `ell = 5.70 cm`, `s_reg = [1.97, 2.10, 1.94, 0.81, 1.49, 1.60, 1.14]`
  - In-domain unlabeled NoW EB (`35` images, `35/35` converged):
    - `eb_temp`: `tau_ML = 0.395` (`success=True`)
    - `eb_reg_diag`: `[0.18, 0.23, 0.11, 0.12, 0.30, 0.18, 0.87]` (`success=True`)
    - `eb_global`: `s = 1.391`, `rho = 0.990`, `ell = 6.22 cm` (`success=True`)
    - `eb_reg`: `rho = 0.003`, `ell = 0.31 cm`, `s_reg = [0.18, 0.23, 0.11, 0.12, 0.30, 0.18, 0.87]` (`success=True`, converged to a local minimum nearly identical to `eb_reg_diag`)
- **Artifacts**: `results/now_3d_audit_summary.json`, `results/now_3d_audit_summary.png` (in Panel C, the legend slightly overlaps the `GLS-now_reg` and `Sand_now` `Raw cov90` markers). Drive checkpoints: `MyDrive/gnm-uq/checkpoints/now_3d_audit/` (`NOW_EXIT_CODE=0`, all 9 methods evaluated).

---

## 1. Main 9-Method Comparison

`Track A` evaluates 6 anatomical 3D distances (`outer_eye_dist`, `inner_eye_dist`, `mouth_width`, `nose_height`, `eye_mouth_L`, `eye_mouth_R`). `Track B` evaluates scan-to-mesh (`S2M`) errors over cropped NoW scans (`metrical`: rigid ICP without scale; `non_metrical`: similarity ICP with scale). `LOSO` denotes leave-one-subject-out split conformal prediction at nominal coverage `0.90`. All methods had `n_init_gt20mm = 0` (`lm7_init_rmse_p50_mm`: `3.10–3.51 mm`).

| Method | Bias (mm) | RMSE (mm) | MAE (mm) | Raw90 | J6Raw | RawW (mm) | NLL | ECE | LOSO90 | W_mm | J6 LOSO | J6W (mm) | S2M_m med/mean (mm) | S2M_nm med/mean (mm) | Bias% |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `naive` | -0.89 | 4.58 | 3.58 | 0.295 | 0.000 | 3.40 | 10.48 | 0.364 | 0.892 | 14.58 | 0.898 | 21.85 | 1.20 / 1.58 | 0.96 / 1.23 | 77.9% |
| `gnm_style` | -0.46 | 5.24 | 4.05 | 0.268 | 0.006 | 3.32 | 14.04 | 0.376 | 0.896 | 16.74 | 0.889 | 24.63 | 1.50 / 2.00 | 1.12 / 1.50 | 60.2% |
| `temp_ml` | -0.80 | 4.69 | 3.66 | 0.239 | 0.000 | 2.83 | 15.28 | 0.386 | 0.893 | 14.87 | 0.895 | 22.71 | 1.30 / 1.68 | 1.02 / 1.32 | 74.8% |
| `reg_diag_eb` | +0.00 | 4.33 | 3.38 | 0.201 | 0.000 | 2.18 | 21.68 | 0.412 | 0.888 | 13.98 | 0.901 | 21.43 | 1.13 / 1.44 | 0.91 / 1.18 | 80.7% |
| `gls_eb_global` | -0.36 | 4.13 | 3.22 | 0.204 | 0.000 | 2.04 | 22.85 | 0.408 | 0.887 | 13.20 | 0.903 | 21.07 | 1.07 / 1.32 | 0.91 / 1.12 | 86.8% |
| `gls_eb_reg` | -0.09 | 4.20 | 3.28 | 0.199 | 0.000 | 2.06 | 23.03 | 0.407 | 0.888 | 13.68 | 0.895 | 21.24 | 1.10 / 1.35 | 0.91 / 1.13 | 85.7% |
| `sandwich_eb` | -0.89 | 4.58 | 3.58 | 0.433 | 0.043 | 5.25 | 5.55 | 0.296 | 0.894 | 14.73 | 0.895 | 22.58 | 1.20 / 1.58 | 0.96 / 1.23 | 77.9% |
| `gls_eb_now_reg` | -0.10 | 4.36 | 3.40 | 0.192 | 0.000 | 2.13 | 23.15 | 0.417 | 0.889 | 14.15 | 0.898 | 21.74 | 1.15 / 1.47 | 0.94 / 1.20 | 80.3% |
| `sandwich_eb_now` | -0.89 | 4.58 | 3.58 | 0.252 | 0.000 | 2.95 | 13.58 | 0.382 | 0.891 | 14.62 | 0.898 | 22.01 | 1.20 / 1.58 | 0.96 / 1.23 | 77.9% |

Relative changes for `gls_eb_global` (unrounded JSON values):
- Track A 6-dist RMSE: `4.1350 mm` vs `naive` `4.5805 mm` (`-9.73%`), vs `gnm_style` `5.2427 mm` (`-21.13%`).
- Track A marginal LOSO width: `13.2038 mm` vs `naive` `14.5797 mm` (`-9.44%`), vs `gnm_style` `16.7353 mm` (`-21.10%`).
- Track A joint-6 LOSO width: `21.0679 mm` vs `naive` `21.8503 mm` (`-3.58%`), vs `gnm_style` `24.6304 mm` (`-14.46%`).
- Track B metrical S2M median/mean: `1.0696 / 1.3234 mm` vs `naive` `1.2027 / 1.5812 mm` (`-11.07% / -16.30%`), vs `gnm_style` `1.5005 / 1.9992 mm` (`-28.71% / -33.80%`).
- Track B non-metrical S2M median/mean: `0.9074 / 1.1221 mm` vs `naive` `0.9644 / 1.2328 mm` (`-5.91% / -8.98%`), vs `gnm_style` `1.1196 / 1.5024 mm` (`-18.95% / -25.31%`).

For `gls_eb_reg` (unrounded): Track A RMSE `-8.38%` vs `naive` / `-19.96%` vs `gnm_style`; marginal LOSO width `-6.15%` / `-18.24%`; joint-6 LOSO width `-2.81%` / `-13.78%`.

---

## 2. R2-M2 Bias-Variance Decomposition & Per-Measurement Bias

### Bias-Variance Decomposition (mm²)

| Method | `mean_bias2` | `mean_within_var` | `total_mse` | `bias_share` |
|---|---:|---:|---:|---:|
| `naive` | 16.35 | 4.96 | 20.98 | 77.9% |
| `gnm_style` | 16.55 | 11.18 | 27.49 | 60.2% |
| `temp_ml` | 16.44 | 5.82 | 21.97 | 74.8% |
| `reg_diag_eb` | 15.10 | 3.57 | 18.71 | 80.7% |
| `gls_eb_global` | 14.83 | 2.12 | 17.10 | 86.8% |
| `gls_eb_reg` | 15.09 | 2.37 | 17.61 | 85.7% |
| `sandwich_eb` | 16.35 | 4.96 | 20.98 | 77.9% |
| `gls_eb_now_reg` | 15.24 | 3.73 | 18.99 | 80.3% |
| `sandwich_eb_now` | 16.35 | 4.96 | 20.98 | 77.9% |

Cross-subject squared bias accounts for `60.2%–86.8%` of total MSE (`14.83–16.55 mm²`). The main reduction achieved by `gls_eb_global` is in within-subject variance (`4.96 → 2.12 mm²` vs `naive`, `11.18 → 2.12 mm²` vs `gnm_style`), whereas cross-subject squared bias drops more modestly (`16.35 → 14.83 mm²`).

### Per-Measurement Signed Bias / RMSE / Coverage (Selected Methods)

| Measurement | `naive` bias / rmse / raw90 | `gnm_style` bias / rmse / raw90 | `reg_diag_eb` bias / rmse / raw90 | `gls_eb_global` bias / rmse / raw90 | `gls_eb_reg` bias / rmse / raw90 | `sandwich_eb` bias / rmse / raw90 |
|---|---:|---:|---:|---:|---:|---:|
| `outer_eye_dist` | -5.29 / 6.73 / 0.176 | -4.89 / 7.38 / 0.213 | -4.59 / 6.06 / 0.136 | -5.19 / 6.51 / 0.102 | -5.00 / 6.37 / 0.105 | -5.29 / 6.73 / 0.287 |
| `inner_eye_dist` | -0.52 / 2.95 / 0.372 | -0.19 / 3.99 / 0.312 | +0.05 / 2.76 / 0.293 | -0.35 / 2.78 / 0.253 | -0.25 / 2.75 / 0.256 | -0.52 / 2.95 / 0.494 |
| `mouth_width` | -0.56 / 5.12 / 0.301 | -0.35 / 5.62 / 0.287 | +0.79 / 4.92 / 0.151 | +0.75 / 4.67 / 0.153 | +0.84 / 4.71 / 0.151 | -0.56 / 5.12 / 0.358 |
| `nose_height` | +1.16 / 3.03 / 0.347 | +1.57 / 3.54 / 0.301 | +1.82 / 3.09 / 0.179 | +1.65 / 2.79 / 0.247 | +1.89 / 2.97 / 0.205 | +1.16 / 3.03 / 0.503 |
| `eye_mouth_L` | -0.26 / 4.23 / 0.267 | +0.36 / 4.93 / 0.227 | +0.79 / 4.04 / 0.244 | +0.32 / 3.36 / 0.241 | +0.81 / 3.60 / 0.261 | -0.26 / 4.23 / 0.474 |
| `eye_mouth_R` | +0.12 / 4.31 / 0.307 | +0.74 / 5.10 / 0.264 | +1.15 / 4.22 / 0.202 | +0.65 / 3.41 / 0.227 | +1.15 / 3.69 / 0.219 | +0.12 / 4.31 / 0.483 |

Key observation: `outer_eye_dist` exhibits a persistent negative bias of `-4.59` to `-5.29 mm` across all 6 methods shown (RMSE `6.06–7.38 mm`, LOSO width `21.21–25.60 mm`), and `nose_height` exhibits a positive bias of `+1.16` to `+1.89 mm`. Because the overall mean signed bias (`-0.89` to `+0.00 mm`) cancels positive and negative terms across measurements, the near-zero overall bias of `reg_diag_eb` (`+0.00 mm`) and `gls_eb_reg` (`-0.09 mm`) does **not** indicate unbiased individual measurements.

---

## 3. Per-Challenge Breakdown (Track A & Track B)

| Method | Challenge (`n`) | Bias (mm) | RMSE (mm) | Raw90 | LOSO90 | W_mm | S2M_m med/mean (mm) | S2M_nm med/mean (mm) |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| `naive` | `multiview_neutral` (108) | -0.96 | 4.75 | 0.236 | 0.878 | 14.43 | 1.17 / 1.57 | 0.92 / 1.16 |
| `naive` | `multiview_expressions` (114) | -0.95 | 4.71 | 0.285 | 0.885 | 14.17 | 1.15 / 1.58 | 0.96 / 1.21 |
| `naive` | `multiview_occlusions` (86) | -0.79 | 4.50 | 0.370 | 0.886 | 15.05 | 1.27 / 1.58 | 0.96 / 1.32 |
| `naive` | `selfie` (44) | -0.78 | 3.92 | 0.318 | 0.958 | 15.09 | 1.25 / 1.61 | 1.03 / 1.28 |
| `gnm_style` | `multiview_neutral` (108) | -0.80 | 5.23 | 0.238 | 0.903 | 16.40 | 1.50 / 1.89 | 1.06 / 1.37 |
| `gnm_style` | `multiview_expressions` (114) | -0.60 | 5.10 | 0.263 | 0.896 | 16.16 | 1.48 / 1.94 | 1.10 / 1.44 |
| `gnm_style` | `multiview_occlusions` (86) | -0.16 | 5.18 | 0.312 | 0.903 | 17.61 | 1.45 / 1.93 | 1.12 / 1.49 |
| `gnm_style` | `selfie` (44) | +0.16 | 5.74 | 0.265 | 0.864 | 17.33 | 1.75 / 2.56 | 1.41 / 2.02 |
| `gls_eb_global` | `multiview_neutral` (108) | -0.43 | 4.14 | 0.213 | 0.875 | 13.03 | 1.06 / 1.30 | 0.88 / 1.07 |
| `gls_eb_global` | `multiview_expressions` (114) | -0.37 | 4.24 | 0.196 | 0.871 | 12.86 | 1.14 / 1.36 | 0.94 / 1.12 |
| `gls_eb_global` | `multiview_occlusions` (86) | -0.17 | 4.22 | 0.198 | 0.893 | 13.94 | 1.02 / 1.28 | 0.91 / 1.15 |
| `gls_eb_global` | `selfie` (44) | -0.56 | 3.67 | 0.216 | 0.943 | 13.09 | 1.11 / 1.37 | 0.97 / 1.20 |
| `gls_eb_reg` | `multiview_neutral` (108) | -0.15 | 4.22 | 0.191 | 0.880 | 13.50 | 1.07 / 1.31 | 0.84 / 1.07 |
| `gls_eb_reg` | `multiview_expressions` (114) | -0.11 | 4.28 | 0.196 | 0.873 | 13.31 | 1.14 / 1.39 | 0.94 / 1.13 |
| `gls_eb_reg` | `multiview_occlusions` (86) | +0.18 | 4.30 | 0.202 | 0.886 | 14.41 | 1.09 / 1.34 | 0.95 / 1.17 |
| `gls_eb_reg` | `selfie` (44) | -0.46 | 3.66 | 0.223 | 0.951 | 13.67 | 1.13 / 1.36 | 0.95 / 1.18 |
| `sandwich_eb` | `multiview_neutral` (108) | -0.96 | 4.75 | 0.398 | 0.886 | 14.78 | 1.17 / 1.57 | 0.92 / 1.16 |
| `sandwich_eb` | `multiview_expressions` (114) | -0.95 | 4.71 | 0.399 | 0.868 | 14.04 | 1.15 / 1.58 | 0.96 / 1.21 |
| `sandwich_eb` | `multiview_occlusions` (86) | -0.79 | 4.50 | 0.517 | 0.924 | 16.37 | 1.27 / 1.58 | 0.96 / 1.32 |
| `sandwich_eb` | `selfie` (44) | -0.78 | 3.92 | 0.443 | 0.920 | 13.18 | 1.25 / 1.61 | 1.03 / 1.28 |

---

## 4. Track C (CLUE Per-Vertex Uncertainty)

| Method | `spearman_iso_med` | `spearman_norm_med` | `ause_norm_med` | `cov90_iso_3d` | `cov90_norm_1d` |
|---|---:|---:|---:|---:|---:|
| `naive` | +0.099 | +0.112 | 0.392 | 0.603 | 0.430 |
| `gnm_style` | +0.090 | +0.109 | 0.407 | 0.506 | 0.350 |
| `temp_ml` | +0.080 | +0.103 | 0.394 | 0.486 | 0.320 |
| `reg_diag_eb` | +0.074 | +0.103 | 0.399 | 0.411 | 0.243 |
| `gls_eb_global` | +0.083 | +0.117 | 0.371 | 0.422 | 0.250 |
| `gls_eb_reg` | +0.076 | +0.114 | 0.392 | 0.416 | 0.248 |
| `sandwich_eb` | +0.129 | +0.122 | 0.378 | 0.811 | 0.657 |
| `gls_eb_now_reg` | +0.073 | +0.108 | 0.401 | 0.389 | 0.226 |
| `sandwich_eb_now` | +0.088 | +0.105 | 0.398 | 0.529 | 0.355 |

Per-vertex rank correlation (`spearman_iso_med` `+0.073` to `+0.129`, `spearman_norm_med` `+0.103` to `+0.122`) is weak across all 9 methods, and differences between methods are small (`ause_norm_med` spans `0.371` to `0.407`). `sandwich_eb` raises uncalibrated per-vertex coverage (`cov90_iso_3d = 0.811`, `cov90_norm_1d = 0.657`), but remains below `0.90`.

---

## 5. Balanced Assessment & Limitations

1. **Point accuracy vs raw calibration trade-off**: Cross-domain `gls_eb_global` (3 parameters fit on unlabeled FFHQ images) achieves the lowest 6-distance RMSE (`4.13 mm`), lowest metrical S2M (`1.07 mm` median / `1.32 mm` mean), and narrowest LOSO conformal interval (`13.20 mm`). However, its **uncalibrated** 90% coverage (`0.204`) and NLL (`22.85`) are *worse* than `naive` (`0.295`, `10.48`) and `gnm_style` (`0.268`, `14.04`), because GLS reduces within-image posterior variance while cross-subject systematic bias (`86.8%` of MSE) remains uncorrected.
2. **Variance correction alone does not calibrate 3D intervals**: `sandwich_eb` gives the highest raw coverage (`0.433`, joint-6 `0.043`) and lowest NLL (`5.55`) / ECE (`0.296`) among all 9 methods, but still falls far short of nominal `0.90` because `77.9%` of its MSE comes from cross-subject bias (especially `outer_eye_dist` at `-5.29 mm`).
3. **Conformal coverage and interval width**: LOSO split conformal brings empirical marginal coverage to `0.887–0.896` (joint-6 `0.889–0.903`) across all methods, but at the cost of wide intervals (`13.20–16.74 mm` marginal; `21.07–24.63 mm` joint-6). For `selfie` (`n=44`), `LOSO90` ranges from `0.864` (`gnm_style`) to `0.958` (`naive`, `sandwich_eb_now`).
4. **Small subject count**: Although NoW validation has `352` images, they come from only `20` unique subjects. Subject-level finite-sample variance in empirical coverage is non-trivial (for reference, a binomial SD at `p=0.90, N=20` is `0.067`).
5. **EB optimization stability**: `[NoW EB reg]` converged to a local minimum (`rho=0.003, ell=0.31 cm`), degrading `gls_eb_now_reg` (`RMSE 4.36 mm`, `S2M_m 1.15 mm`) and `sandwich_eb_now` (`raw90 0.252`, `NLL 13.58`) relative to cross-domain FFHQ EB (`gls_eb_reg` `4.20 mm / 1.10 mm`, `sandwich_eb` `0.433 / 5.55`). In contrast, 3-parameter `eb_global` recovered nearly identical parameters across independent datasets (`FFHQ`: `s=1.299, rho=0.988, ell=5.94 cm`; `NoW`: `s=1.391, rho=0.990, ell=6.22 cm`). The 7-region EB optimizer needs multi-start initialization or regularization.
6. **Implementation scope**: These results use the simplified NumPy fitter (excluding official JAX Fitter L1 robust losses, collision loss, `teeth=100.0` prior weight, and `16` eyeball-gaze sclera landmarks). Also, `outer_eye_dist` negative bias (`-4.59` to `-5.29 mm`) has not yet been decomposed into GLR 2D bias vs GNM template/prior bias vs `.pp` annotation convention differences.
7. **Weak per-vertex uncertainty ranking**: Track C Spearman values (`+0.10` to `+0.12`) indicate that vertex-wise predicted standard deviations only weakly rank per-vertex geometric error relative to 3D scans.
