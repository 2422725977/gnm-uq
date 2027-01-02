# NoW Conformal & GLS-Sandwich Ablation Summary (Batch 1)

- **Date**: 2027-01-02
- **Code & Commit**: `https://github.com/2422725977/gnm-uq` (`experiments/colab_now_conformal_and_glssand.py`, commit `673c4a3`)
- **Archived Data**:
  - `results/real_audit_vit_large.json` (`14,336` bytes, downloaded from `MyDrive/gnm-uq/checkpoints/vit_large_audit/real_audit_vit_large.json`; note 4 `NaN` entries in empty far-distance histogram bins `bayes_holdout_nose.pearson[7:9]` and `iid_null_p[7:9]`, all other fields finite)
  - `results/now_conformal_and_glssand.json` (`440,064` bytes, 0 non-finite values, `CONF_EXIT_CODE=0`)
- **Consistency Checks**:
  - `sym_norm` vs `results/now_3d_audit_summary.json` (all 9 original methods): `max|dcov| = 0.0`, `max|dw| = 1.359e-6 mm` (float32 `.npz` serialization rounding).
  - `gls_eb_global` re-fit parity vs cached `now_method_gls_eb_global.npz`: `max|dalpha| = 2.238e-7`, `max|dmeas| = 3.803e-6 mm`, `max|dsd| = 5.571e-8 mm`.
  - Runtime sandwich algebra identity on image 0: `max_abs_err = 1.116e-12`.

---

## Part 1: Strictly Zero-Leakage 20-Fold LOSO Conformal Ablations

Nominal target coverage: `0.90`. All shifts (`shift_sym_*_loo`) are computed strictly inside the 19 training subjects via leave-one-training-subject-out. With `S_tr = 19` training subjects, the clustered finite-sample level is `ceil(0.90 * 20) / 19 = 18/19 = 0.9474` (and a two-sided clustered tail would hit `ceil(0.95 * 20) / 19 = 1.0`, so only symmetric subject-weighted variants are reported).

### 1. Target = `gt_meas` (Raw NoW `.pp`, 352 images / 20 subjects)

Format: `cov90 / width90_mm` (overall mean across 6 measurements).

| Method | `sym_norm` | `sym_abs` | `shift_sym_norm_loo` | `shift_sym_abs_loo` | `asym_norm` | `asym_abs` | `sym_norm_subj_wt` (lvl 18/19) | `shift_sym_norm_subj_wt` (lvl 18/19) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `naive` | 0.892 / 14.58 | 0.894 / 14.09 | 0.895 / 13.33 | 0.896 / 12.97 | 0.885 / 13.07 | 0.885 / 12.55 | 0.943 / 16.80 | 0.939 / 15.17 |
| `gnm_style` | 0.896 / 16.74 | 0.896 / 16.18 | 0.898 / 15.51 | 0.897 / 15.35 | 0.895 / 15.27 | 0.893 / 15.21 | 0.945 / 19.33 | 0.943 / 17.85 |
| `reg_diag_eb` | 0.888 / 13.98 | 0.885 / 13.66 | 0.895 / 12.78 | 0.889 / 12.42 | 0.876 / 12.30 | 0.872 / 11.86 | 0.934 / 16.23 | 0.937 / 14.68 |
| `gls_eb_global` | 0.887 / 13.20 | 0.882 / 12.90 | 0.889 / 11.87 | 0.882 / 11.71 | 0.873 / 11.48 | 0.867 / 10.97 | 0.928 / 14.96 | 0.927 / 13.34 |
| `gls_eb_reg` | 0.888 / 13.68 | 0.885 / 13.33 | 0.888 / 12.11 | 0.884 / 11.86 | 0.874 / 11.65 | 0.870 / 11.14 | 0.927 / 15.60 | 0.927 / 13.59 |
| `sandwich_eb` | 0.894 / 14.73 | 0.894 / 14.09 | 0.894 / 13.44 | 0.896 / 12.97 | 0.882 / 13.29 | 0.885 / 12.55 | 0.944 / 17.04 | 0.939 / 15.51 |
| `gls_eb_now_global` | 0.887 / 13.21 | 0.882 / 12.91 | 0.889 / 11.86 | 0.882 / 11.70 | 0.873 / 11.47 | 0.869 / 10.96 | 0.929 / 14.97 | 0.925 / 13.35 |
| `gls_eb_now_reg_ms` | 0.889 / 13.46 | 0.884 / 13.13 | 0.885 / 12.07 | 0.885 / 11.76 | 0.874 / 11.45 | 0.869 / 10.98 | 0.926 / 15.21 | 0.929 / 13.47 |
| `sandwich_eb_now_ms` | 0.892 / 14.73 | 0.894 / 14.09 | 0.894 / 13.42 | 0.896 / 12.97 | 0.881 / 13.26 | 0.885 / 12.55 | 0.944 / 17.00 | 0.937 / 15.52 |

Joint-6 widths (`gt_meas`, `gls_eb_global` vs `naive` / `gnm_style`):
- `sym_norm`: `21.07 mm` (`cov 0.903`) vs `21.85` (`0.898`) / `24.63` (`0.889`).
- `shift_sym_norm_loo`: `16.05 mm` (`cov 0.898`) vs `17.41` (`0.895`) / `20.65` (`0.901`).
- `asym_norm`: `16.10 mm` (`cov 0.892`) vs `20.30` (`0.889`) / `24.88` (`0.932`).

Per-measurement width reduction for `gls_eb_global` (`gt_meas`):
- `outer_eye_dist`: `sym_norm 21.76 mm (0.895)` → `shift_sym_norm_loo 13.76 mm (0.886, shift +5.38 mm)` / `asym_norm 13.78 mm (0.866)`.
- `nose_height`: `sym_norm 9.95 mm (0.878)` → `shift_sym_norm_loo 7.74 mm (0.884, shift -1.49 mm)` / `asym_norm 7.66 mm (0.881)`.
- Other 4 measurements (small bias): `inner_eye_dist 10.16 → 11.37 / 9.67`, `mouth_width 14.98 → 15.86 / 15.29`, `eye_mouth_L 10.55 → 10.89 / 11.14`, `eye_mouth_R 11.82 → 11.63 / 11.34 mm`.

Subject-level coverage spread (`gt_meas`, `gls_eb_global`):
- `sym_norm`: `0.893 ± 0.113` (range `0.62–1.00`); `shift_sym_norm_loo`: `0.896 ± 0.115` (`0.64–1.00`); `asym_norm`: `0.880 ± 0.109` (`0.64–1.00`).
- `sym_norm_subj_wt`: `0.932 ± 0.085` (`0.75–1.00`, overall `0.928`, width `14.96 mm`).
- `naive` `sym_norm`: `0.891 ± 0.081` (`0.69–1.00`). Note that `gls_eb_global` has *higher* cross-subject coverage SD (`0.113`) than `naive` (`0.081`) because its within-image SD is smaller while subject-specific shape biases persist.

### 2. Target = `oracle_reg25` (Convention-Aligned 3D Oracle, 352 images / 20 subjects)

| Method | `sym_norm` | `sym_abs` | `shift_sym_norm_loo` | `shift_sym_abs_loo` | `asym_norm` | `asym_abs` |
|---|---:|---:|---:|---:|---:|---:|
| `naive` | 0.897 / 11.40 | 0.897 / 10.68 | 0.898 / 10.61 | 0.899 / 10.08 | 0.892 / 10.47 | 0.893 / 10.11 |
| `gnm_style` | 0.896 / 13.29 | 0.899 / 12.76 | 0.899 / 13.18 | 0.897 / 12.83 | 0.895 / 13.01 | 0.895 / 12.87 |
| `reg_diag_eb` | 0.897 / 8.78 | 0.898 / 8.52 | 0.897 / 8.70 | 0.895 / 8.56 | 0.896 / 8.57 | 0.893 / 8.39 |
| `gls_eb_global` | 0.893 / 7.82 | 0.896 / 7.54 | 0.894 / 7.32 | 0.896 / 7.15 | 0.888 / 7.23 | 0.886 / 7.09 |
| `gls_eb_reg` | 0.892 / 8.04 | 0.897 / 7.71 | 0.891 / 7.58 | 0.897 / 7.37 | 0.888 / 7.55 | 0.892 / 7.24 |
| `sandwich_eb` | 0.894 / 11.40 | 0.897 / 10.68 | 0.894 / 10.61 | 0.899 / 10.08 | 0.892 / 10.55 | 0.893 / 10.11 |

### 3. Part 1 Factual Findings (Including Negative Results)
1. **Unnormalized constant-width (`*_abs`) is slightly narrower than `*_norm` on almost every method and target**: on `gt_meas`, `gls_eb_global` `sym_abs` is `12.90 mm` vs `sym_norm 13.20 mm` (`-2.33%`), `shift_sym_abs_loo 11.71` vs `11.87 mm`, and `asym_abs 10.97` vs `11.48 mm`. On `oracle_reg25`, `sym_abs` is `7.54` vs `7.82 mm` (`-3.56%`). Moreover, `*_norm` did not improve per-challenge coverage stability on `gt_meas` (`gls_eb_global` `sym_norm`: `neut 0.88, expr 0.87, occl 0.89, self 0.94`; `sym_abs`: `0.88, 0.87, 0.87, 0.94`). This is consistent with the weak correlation between predicted $\hat{\sigma}$ and 3D error when cross-subject bias dominates.
2. **Zero-leakage debiasing narrows intervals substantially, mostly on biased measurements**: for `gls_eb_global` on `gt_meas`, `shift_sym_norm_loo` reduces marginal width by `-10.07%` (`13.20 → 11.87 mm`, `cov 0.889`) and joint-6 width by `-23.8%` (`21.07 → 16.05 mm`, `cov 0.898`); `asym_norm` reaches `11.48 mm` (`-13.05%`) but drops empirical marginal coverage to `0.873` (`asym_abs 0.867`). On `oracle_reg25`, `shift_sym_norm_loo` drops width by `-6.43%` (`7.82 → 7.32 mm`, `cov 0.894`).
3. **Subject-weighted clustered conformal raises coverage past `0.90` at a wider cost**: `sym_norm_subj_wt` (level `18/19 = 0.9474`) yields `cov 0.928–0.945` (`width 14.96–19.33 mm`) and lowers subject-level coverage SD (`0.113 → 0.085` for `gls_eb_global`).
4. **Point estimator (`GLS`) remains the primary driver of conformal width**: even under `shift_sym_abs_loo` or `asym_abs`, `gls_eb_global` (`11.71 / 10.97 mm` on `gt_meas`, `7.15 / 7.09 mm` on `oracle_reg25`) stays narrower than `naive` (`12.97 / 12.55 mm`; `10.08 / 10.11 mm`) and `gnm_style` (`15.35 / 15.21 mm`; `12.83 / 12.87 mm`).

---

## Part 2: Quasi-GLS & GLS-Sandwich Covariance Ablations (at `gls_eb_global` Point Estimate)

Unlabeled diagnostics on `35` NoW images (`pick_eb = 0, 10, ..., 340`):
- `eff_df_mean = 392.72` (leverage factor `2L / (2L - df) = 1.3801`).
- Generalized dispersion `phi`: median `0.9406`, mean `0.9789`, `p10–p90 = 0.6275–1.2345`.
- Ledoit-Wolf residual covariance (`70` standardized vectors of length `713`): `shrinkage = 0.1270`, `diag_mean = 1.4641`, `offdiag_abs_mean = 0.2814`, `eigs = [0.1859, 225.25]`.

| Covariance Estimator | `min_eig` | `Raw90` (gt) | `J6Raw` (gt) | `RawW` (mm) | `NLL` (gt) | `ECE` (gt) | `orc_Raw90` | `orc_NLL` | `Sp_iso` | `Sp_n` | `AUSE` | `c_iso` | `c_n` | `gt symN` | `gt shfN` | `orc symN` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `gls_eb_global` | >0 | 0.204 | 0.000 | 2.04 | 22.85 | 0.408 | 0.368 | 8.14 | +0.083 | +0.117 | 0.371 | 0.422 | 0.250 | 0.887 / 13.20 | 0.889 / 11.87 | 0.893 / 7.82 |
| `gls_global_qdisp` | >0 | 0.198 | 0.000 | 1.98 | 24.23 | 0.411 | 0.359 | 8.60 | +0.083 | +0.117 | 0.371 | 0.407 | 0.237 | 0.887 / 13.20 | 0.889 / 11.87 | 0.893 / 7.82 |
| `gls_global_sand_ffhq_reg` | >0 | 0.229 | 0.000 | 2.29 | 18.24 | 0.396 | 0.413 | 6.70 | +0.089 | +0.119 | 0.374 | 0.486 | 0.306 | 0.888 / 13.14 | 0.887 / 11.89 | 0.892 / 7.85 |
| `gls_global_sand_emp_lw` | >0 | 0.500 | 0.054 | 5.32 | 4.62 | 0.265 | 0.735 | 2.56 | +0.097 | +0.126 | 0.369 | 0.857 | 0.716 | 0.891 / 13.18 | 0.888 / 11.81 | 0.893 / 7.91 |
| `gls_global_sand_diag_s` | >0 | 0.875 | 0.807 | 12.44 | 2.81 | 0.020 | 0.981 | 2.44 | +0.100 | +0.124 | 0.371 | 0.980 | 0.956 | 0.890 / 13.16 | 0.886 / 11.80 | 0.891 / 7.92 |

### Part 2 Factual Findings & Caveats
1. **Why `gls_eb_global` and `qdisp` / `ffhq_reg` sandwich stay narrow (`RawW = 1.98–2.29 mm`)**: `phi_median = 0.9406` confirms the working `FFHQ eb_global` model fits the in-sample GLS residual scale well (`qdisp` shrinks `Raw90` slightly from `0.204` to `0.198`). Even with `FFHQ eb_reg` as meat, `Raw90` only moves `0.204 → 0.229`.
2. **Empirical Ledoit-Wolf sandwich (`gls_global_sand_emp_lw`) partially closes the gap without labels**: `RawW` widens `2.04 → 5.32 mm`, raising `Raw90` to `0.500` on `gt_meas` (`NLL 22.85 → 4.62`, `ECE 0.408 → 0.265`) and `0.735` on `oracle_reg25` (`c_iso = 0.857, c_n = 0.716`). Per-measurement `gt_meas` `Raw90` is `0.26` (`outer_eye`), `0.57` (`inner_eye`), `0.44` (`mouth_w`), `0.52` (`nose_h`), `0.57` (`eye_mouth_L`), `0.63` (`eye_mouth_R`). Note that `LW` was computed on only `70` residual vectors of dimension `713` (`shrinkage = 0.1270`), so finite-sample variance of the empirical covariance estimate is non-trivial.
3. **Diagonal-meat sandwich (`gls_global_sand_diag_s`) reveals strong nugget sensitivity (`1 - rho = 0.012`)**: replacing the working correlated meat with `diag((s_global * sig)^2)` inflates `RawW` by `6.1×` (`2.04 → 12.44 mm`), yielding `gt_meas Raw90 = 0.875` (`ECE = 0.020`, `NLL = 2.81`) **only as an over-inflation / misspecification artifact**: on `oracle_reg25` it **over-covers** at `0.981` (`c_iso = 0.980, c_n = 0.956`), and on `gt_meas` `outer_eye_dist` is still `0.66` while `mouth_w / eye_mouth` are `0.93–0.95`. Because `gls_eb_global` weights differ across the near-singular nugget subspace (`rho = 0.988`), a mismatch in `rho` strongly blows up $H_{GLS}^{-1} J^\top \Sigma_W^{-1} \Sigma_{\text{meat}} \Sigma_W^{-1} J H_{GLS}^{-1}$. Do **not** present `diag_s` as a calibrated estimator.
4. **Across all 5 covariances, Track C ranking and LOSO conformal widths barely change**: `Sp_n = +0.117–+0.126`, `AUSE = 0.369–0.374`, `gt symN W = 13.14–13.20 mm`, `gt shfN W = 11.80–11.89 mm`.
