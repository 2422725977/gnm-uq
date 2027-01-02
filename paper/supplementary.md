# Supplementary Information

**Spatially Correlated Landmark Errors and Bias-Aware Conformal Uncertainty for Monocular 3D Head Reconstruction**

---

## S1. Synthetic Orthographic Gate Experiment (`results/gate.json`)

Setting: orthographic camera (`1300 px/m`), identity-only (`253` modes, expression fixed to zero), `729` frontal landmarks, `3` random seeds, `500` unlabeled images for `Temp-ML` and `GLS-EB`, `1,000` test images, and labeled calibration sets $n_{\mathrm{cal}} \in \{100, 400, 2000\}$ split 50/50 into covariance fit and conformal calibration. Noise was heteroscedastic with squared-exponential spatial correlation ($\sigma_0 = 1.5$ px, nugget $0.3$, $\ell = 2.0$ cm, $\kappa = 0.8$, reporting jitter $0.15$) plus out-of-family per-region rigid translations ($\mathrm{SD} = 0.6$ px).

- **Parameter recovery (500 unlabeled images):** `GLS-EB` recovered $s = 1.28$--$1.29$ (truth $1/0.8 = 1.25$), $\rho = 0.66$ (truth $0.70$), and $\ell = 1.84$--$1.85$ cm (truth $2.0$ cm). `Temp-ML` failed ($\tau_{\mathrm{ML}} = 1.03$--$1.04$, raw 90% coverage $0.23$--$0.43$).
- **Point accuracy:** mean measurement RMSE fell from $1.20$--$1.23$ mm (`Naive`) and $1.36$--$1.40$ mm (`GNM-style`) to $0.68$--$0.69$ mm (`GLS-EB`, $-43.5\%$ to $-44.3\%$, approaching `Oracle` $0.51$--$0.52$ mm).
- **Split-conformal 90% prediction-interval width (mm, coverage $0.89$--$0.94$):**

| $n_{\mathrm{cal}}$ (fit / conf) | `Naive` + conf | `GNM-style` + conf | `Temp-Cov` raw / conf | `GLS-LW` + conf | `GLS-FA` + conf | **`GLS-EB` + conf** | `Oracle` + conf |
|---|---:|---:|---:|---:|---:|---:|---:|
| 100 (50 / 50) | 4.44 | 5.25 | 4.40 / 4.68 | 4.72 | 4.06 | **2.48** | 1.83 |
| 400 (200 / 200) | 4.04 | 4.58 | 4.01 / 3.95 | 3.21 | 2.92 | **2.30** | 1.75 |
| 2000 (1000 / 1000) | 3.94 | 4.45 | 4.06 / 3.96 | 2.48 | 2.40 | **2.24** | 1.70 |

- **Cross-region versus within-region mechanism:** `outer_eye_dist` (36--45, cross-region) and `face_height` (27--8, cross-region) suffered raw under-coverage ($0.53$--$0.57$ and $0.75$--$0.76$) under `GLS-EB` because independent regional shifts do not cancel, whereas `nose_width` (31--35, within `nose_region`) reached $0.85$--$0.86$. This established the joint necessity of correlation-aware GLS (for width efficiency) and split conformal calibration (for misspecification-robust coverage).

---

## S2. `GLR` `edge_xxs` vs `GLR` `vit_large` Replication (`FFHQ` & `LFW`)

### S2.1 `FFHQ` v3 residual audit ($n = 200 / 200$ converged)

| Experiment | `rmse` px (`edge` → `vit`) | `sig50` px (`edge` → `vit`) | Ratio vs null (`edge` → `vit`) | SE fit $\rho, \ell$ cm (`edge` → `vit`) | `t_df` (`edge` → `vit`) |
|---|---|---|---|---|---|
| `bayes_full` | 0.55 → 0.40 | 1.45 → 0.91 | 0.15× → 0.19× | 0.33, 0.67 → 0.33, 0.52 | 5.93 → 4.89 |
| `gnm_tempered_full` | 0.69 → 0.75 | — → 0.91 | — → 0.71× | — → 0.56, 0.84 | — → 4.08 |
| `bayes_holdout_50pct_hm` | 0.74 → 0.58 | 1.45 → 0.91 | 0.22× → 0.30× | 0.48, 0.84 → 0.53, 0.70 | 5.07 → 4.30 |
| `bayes_holdout_nose` | 1.12 → 1.08 | 1.20 → 0.74 | 0.72× → 1.58× | 0.62, 2.59 → 0.64, 2.02 | — → 4.60 |

Note: Two empty far-distance bins ($7$ and $10$ cm) in `bayes_holdout_nose.pearson[7:9]` and `iid_null_p[7:9]` contain `NaN` in `results/real_audit_vit_large.json`; all remaining fields are finite.

### S2.2 Unlabeled `FFHQ` EB ($n_{\mathrm{eb}} = 35$, $L = 713$) and `LFW` multi-image E2 ($N = 50$, $n = 200$)

- `edge_xxs` EB: `tau_ML = 0.337`; `eb_global`: $s = 0.957, \rho = 0.964, \ell = 7.16$ cm; `eb_reg`: $\rho = 0.976, \ell = 6.34$ cm.
- `vit_large` EB: `tau_ML = 0.575`; `eb_global`: $s = 1.299, \rho = 0.988, \ell = 5.94$ cm; `eb_reg`: $\rho = 0.991, \ell = 5.70$ cm.
- `LFW` `vit_large` full table (`hit90` / `jhit` / `repRMSE` mm / `ICC_out` / `ID ≥ 0.50 (≥ 0.75)` / `Spearman(ICC, 1-PDI)`):
  - `Naive`: `0.639 / 0.557 / 2.78 / 0.515 / 3 (0) / +0.387`
  - `GNM-style`: `0.425 / 0.230 / 4.60 / 0.284 / 0 (0) / +0.238`
  - `Temp-ML`: `0.514 / 0.337 / 3.18 / 0.455 / 2 (0) / +0.325`
  - `RegDiag EB`: `0.465 / 0.243 / 2.65 / 0.536 / 8 (0) / +0.441`
  - `GLS-EB (global)`: `0.517 / 0.307 / 2.17 / 0.570 / 12 (1) / +0.579`
  - `GLS-EB (reg)`: `0.513 / 0.310 / 2.28 / 0.556 / 13 (0) / +0.560`
  - `Sandwich-EB`: `0.791 / 0.763 / 2.78 / 0.515 / 3 (0) / +0.377`

---

## S3. Extended `NoW` and `Stirling/ESRC` Tables

### S3.1 `NoW` multi-start 7-region EB convergence ($n_{\mathrm{eb}} = 35$, exact penalized NLL)

| Fit / Start | Objective (`NLL + L2`) | $\rho$ | $\ell$ (cm) | `success` |
|---|---:|---:|---:|---|
| `eb_temp` | $+18{,}054.78$ | 0.0000 | 0.00 | True |
| `eb_reg_diag` | $+5{,}341.31$ | 0.0000 | 0.00 | True |
| `eb_global` | $-18{,}951.55$ | 0.9904 | 6.22 | True |
| `eb_reg:from_reg_diag` (local min) | $+5{,}338.01$ | 0.0032 | 0.31 | True |
| `eb_reg:from_global` | $-19{,}916.81$ | 0.9918 | 6.00 | True |
| **`eb_reg:balanced`** (selected) | **$-19{,}916.85$** | **0.9918** | **5.99** | True |

### S3.2 `ESRC` multi-start 7-region EB convergence ($n_{\mathrm{eb}} = 50$)

All three starts converged to one basin (`bounds = []`): `from_global` (`-42,874.40`, $\rho = 0.9891$, $\ell = 5.13$ cm, `nfev = 21`), `balanced` (`-42,874.30`, $\rho = 0.9890$, $\ell = 5.10$ cm, `nfev = 19`), and `from_reg_diag` (`-42,874.13`, $\rho = 0.9893$, $\ell = 5.13$ cm, `nfev = 21`).

### S3.3 Full `asym_norm` / `asym_abs` / `shift_sym_abs_loo` / `joint-6` conformal results

On `NoW` (`raw GT`, `GLS-EB (global)`): `shift_sym_abs_loo` = `0.882 / 11.71 mm`, `asym_norm` = `0.873 / 11.48 mm`, `asym_abs` = `0.867 / 10.97 mm`; `joint-6` `sym_norm` = `0.903 / 21.07 mm` (vs `Naive` `0.898 / 21.85 mm`, `GNM-style` `0.889 / 24.63 mm`), `shift_sym_norm_loo` `joint-6` = `0.898 / 16.05 mm`.  
On `ESRC` (`raw GT`, `GLS-EB (global)`): `shift_sym_abs_loo` = `0.899 / 9.23 mm`, `asym_norm` = `0.897 / 9.70 mm`, `asym_abs` = `0.896 / 9.21 mm`; `joint-6` `sym_norm` = `0.898 / 17.56 mm` (vs `Naive` `0.897 / 19.11 mm`, `GNM-style` `0.899 / 22.90 mm`), `shift_sym_norm_loo` `joint-6` = `0.899 / 14.00 mm`.  
Complete 8-variant tables per method and per measurement are archived verbatim in `results/now_conformal_and_glssand.json` and `results/esrc_3d_audit_summary.json`.

---

## S4. `Oracle` `0.87` Under-Coverage Diagnostic & `oracle_3d_light` Sensitivity

In `stress_v2`, even the `Oracle` covariance achieved raw coverage $0.87$--$0.88$. Optimization convergence was ruled out (`n_gn = 3`, `n_gn = 15`, and `init_true = True` agreed to three decimals, `max_gnorm ≈ 1.5e-6`). Pure-Gaussian degree-of-freedom ablations (`120`--`200` images) gave exact nominal coverage when $t_z$ was fixed (`fixed all`: $0.898$; `free R`: $0.898$; `free t_xy`: $0.906$) and dropped to $0.873$ immediately upon freeing $t_z$ (`mean(z) = [-0.46, -0.25, -0.15, -0.37]`). A zero-noise control revealed `mean(dtz) = -2.304 mm` (`std = 2.57 mm`), explained by Jensen's inequality: $\mathbb{E}[\|\mathbf{X}_{xy}\|^2] = \|\mathbf{T}_{xy}\|^2 + \mathrm{Var}(\mathbf{B}_{xy}\boldsymbol{\alpha}) = 1.005\|\mathbf{T}_{xy}\|^2$ (RMS scale $+0.25\%$, or $\approx 2.53$ mm at $1$ m depth). Gaussian MAP shrinks 3D shape toward the smaller mean template, so unconstrained $t_z$ pulls the face closer to the camera by $2.3$--$3.2$ mm.

On `NoW`, sensitivity evaluation against lightly regularized `oracle_3d_light` ($\lambda = 1.0$, median `S2M` $0.26$ mm, `alpha_rms` $1.28$ vs $0.40$ at $\lambda = 25.0$) preserved method ordering (`GLS-EB (global)` RMSE $2.74$ mm, `Bias%` $69.5\%$, `Raw90` $0.285$ vs `Naive` $3.56$ mm, `Bias%` $62.6\%$, `Raw90` $0.398$).

---

## S5. Nugget-Mismatch Artifact in `GLS + Diag-S`

For `GLS-EB (global)`, $\rho = 0.9884$ leaves a small nugget component $1 - \rho = 0.0116$. The working inverse $\boldsymbol{\Sigma}_W^{-1}$ assigns large weight to high-frequency contrast directions inside that near-singular nugget subspace. In the sandwich variance $\mathbf{H}_G^{-1} \mathbf{J}^\top \boldsymbol{\Sigma}_W^{-1} \boldsymbol{\Sigma}_{\mathrm{meat}} \boldsymbol{\Sigma}_W^{-1} \mathbf{J} \mathbf{H}_G^{-1}$, setting $\boldsymbol{\Sigma}_{\mathrm{meat}} = \mathrm{diag}((s_{\mathrm{global}}\hat{\boldsymbol{\sigma}})^2)$ ignores correlation cancellations across those directions, multiplying predicted interval widths by $6.1\times$ ($2.04 \to 12.44$ mm on `NoW`). Consequently, `GLS + Diag-S` over-covers `oracle_reg25` at $0.981$ (`c_iso = 0.980`, `c_n = 0.956`), demonstrating why it is a diagnostic sensitivity check rather than a calibrated uncertainty estimator.

---

## S6. Implementation Provenance & Numerical Parity

- **Pinned `GNM` Head v4:** commit `69a73d4`, `V = 17,821` vertices, `K_id = 253`, `K_exp = 383`. `GLR` `vit_large` and `edge_xxs` share byte-identical `metadata.json`.
- **T4 GPU `float64` blocked Cholesky solver (`experiments/gpu_linalg_t4.py`):** bypasses missing `sm_75` batched `float64` cuSOLVER kernels via `nb = 64` cuBLAS blocked Cholesky + `torch.bmm`; parity vs NumPy/LAPACK: `sol_err = 5.33e-15`, `inv_err = 7.44e-15`, live Tesla T4 utilization $80\%$--$83\%$.
- **`NoW` consistency:** `sym_norm` parity vs `results/now_3d_audit_summary.json` yielded `max|dcov| = 0.0`, `max|dw| = 1.359e-6 mm`; sandwich algebra identity error `1.116e-12`.
- **`ESRC` consistency:** `emp_lw` sandwich algebra identity error `8.58e-13`; `max|dalpha| = 7.07e-11`; worst minimum eigenvalue `1.67e-3`; 3-way bias decomposition `max_identity_err = 2.58e-14 mm`; `det_source_counts = {'yunet_050': 2158, 'yunet_025': 9, 'full_frame': 1}`; `lm7 -> raw_scan` median $0.66$ mm, p90 $0.85$ mm, max $1.41$ mm; `warm_hm_rmse` p50 $0.22$ px, p90 $0.33$ px, max $4.02$ px.
- **Unlabeled `emp_lw` diagnostics:** `NoW` ($n_{\mathrm{eb}} = 35$, `70` vectors): `eff_df_mean = 392.72`, `lev_factor = 1.3801`, `phi_median = 0.9406`, `lw_shrinkage = 0.1270`. `ESRC` ($n_{\mathrm{eb}} = 50$, `100` vectors): `eff_df_mean = 425.53`, `lev_factor = 1.4253`, `phi_median = 1.4261`, `lw_shrinkage = 0.1208`.
