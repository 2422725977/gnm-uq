# Stirling/ESRC 133-Subject 3D Ground-Truth Audit Summary

- **Date**: 2027-01-02
- **Code & Commit**: `https://github.com/2422725977/gnm-uq` (`experiments/colab_esrc_3d_audit.py` + `experiments/gpu_linalg_t4.py`, commit `c2611fd`)
- **Hardware / Compute**: Google Colab Tesla T4 (`sm_75`, `15.4 GB`), `GLR vit_large` via `ONNXRuntime(CUDA)` (`~321.6 ms/pass`), `float64` fitting/EB/GLS via `T4-blocked-CUDA(nb=64,cu=True)` (`sol_err=5.33e-15`, `inv_err=7.44e-15`, live `nvidia-smi` `80%–83%` util), `float32` ICP/Ericson S2M & vertex SD on CUDA.
- **Archived Files**:
  - `results/esrc_3d_audit_summary.json` (`361,226` bytes, `0` non-finite entries, `FULL_EXIT_CODE=0`)
  - `results/esrc_3d_audit_summary.png` (`125,678` bytes)

---

## 1. Dataset & Quality Verification

- **High-resolution union**: **`2,168` 3D-paired images across `133/133` unique subjects** (`fg2018_hq`: `649` @ `1200×1200`; `free_indoors`: `958` @ `800×1200`; `free_outdoors`: `561` @ `800×1200`; incl. `167` `sub_e` far-distance photos). Low-res `FG2018 LQ` (~`163–191 px`) was excluded from the primary benchmark.
- **Exact 3D registration pairing**: `133/133` FLAME2020 registrations (`FLAME.zip`, meters `×1000` → mm) matched their raw Di3D `.obj` scan stems (`M_3D_N.zip` + `F_3D_N.zip`, mm), with `0` fallbacks and `0` missing.
- **DECA FLAME2020 7-landmark embedding**: `outer_eye` median `91.22 mm` (`[82.7, 100.0]`), `lm7 → raw_scan` distance median `0.66 mm`, `p90 = 0.85 mm`, `max = 1.41 mm`.
- **Face detection (YuNet) & warm-start convergence (`L=713` non-eyeball landmarks)**: `det_source = {'yunet_050': 2158, 'yunet_025': 9, 'full_frame': 1}`; `warm_hm_rmse`: `p50 = 0.22 px`, `p90 = 0.33 px`, `max = 4.02 px` (`100%` of images `<= 5.0 px`).
- **Consistency checks**: `emp_lw` sandwich algebra identity err `8.58e-13`, `max|dalpha| = 7.07e-11`, `min_eig_worst = 1.67e-3`; 3-way bias decomposition `max_identity_err = 2.58e-14 mm`.

---

## 2. Unlabeled EB Convergence: FFHQ vs ESRC Multi-Start (`n_eb=50`)

All 3 starts of 7-region ESRC `eb_reg` converged cleanly (`success=True`, `bounds=[]`) to the same global optimum:

| Start | `fun` | `rho` | `ell (cm)` | `nfev` | Runtime (s) |
|---|---:|---:|---:|---:|---:|
| `from_global` (best) | `-42,874.40` | `0.9891` | `5.13` | `21` | `69.3` |
| `balanced` | `-42,874.30` | `0.9890` | `5.10` | `19` | `63.3` |
| `from_reg_diag` | `-42,874.13` | `0.9893` | `5.13` | `21` | `69.9` |

Cross-dataset comparison of zero-label EB parameters:
- **FFHQ (`n_eb=35`, transfer source)**: `eb_temp = 0.58`; `eb_reg_diag = [0.17, 0.24, 0.17, 0.10, 0.31, 0.19, 1.16]` (`p3_lo`); `eb_global`: `s=1.30, rho=0.9884, ell=5.94 cm`; `eb_reg`: `rho=0.9912, ell=5.70 cm, s=[1.97, 2.10, 1.94, 0.81, 1.49, 1.60, 1.14]`.
- **ESRC (`n_eb=50`, in-domain)**: `eb_temp = 0.45` (`fun=6,316.72`); `eb_reg_diag = [0.21, 0.20, 0.12, 0.11, 0.49, 0.23, 0.94]` (`fun=-10,907.19`); `eb_global`: `s=1.45, rho=0.9874, ell=5.31 cm` (`fun=-40,795.54`); `eb_reg`: `rho=0.9891, ell=5.13 cm, s=[1.80, 1.93, 1.18, 0.96, 1.96, 1.68, 1.27]` (`fun=-42,874.40`).

Unlabeled `emp_lw` diagnostics (`n_eb=50`, `n_vec=100` of length `713`): `eff_df_mean = 425.53`, `lev_factor = 1.4253`, `phi_median = 1.4261` (`mean = 1.5469`), `lw_shrinkage = 0.1208`, `lw_diag_mean = 1.6106`, `lw_offdiag_abs_mean = 0.3319`, `lw_eigs = [0.1946, 230.49]`.

---

## 3. Main 10-Method Benchmark (`eb_source = ffhq_transfer`)

| Method | Bias | RMSE | Raw90 | J6Raw | NLL | ECE | Bias% | `S2M_m` med/mean | `S2M_nm` med/mean | `Sp_iso` | `Sp_n` | AUSE | `c_iso` | `c_n` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `naive` | `-1.13` | `4.67` | `0.267` | `0.001` | `11.79` | `0.377` | `79.4%` | `1.15 / 1.66` | `0.94 / 1.28` | `+0.081` | `+0.062` | `0.447` | `0.575` | `0.415` |
| `gnm_style` | `-1.05` | `5.49` | `0.249` | `0.003` | `17.09` | `0.387` | `61.7%` | `1.52 / 2.29` | `1.12 / 1.63` | `+0.092` | `+0.088` | `0.468` | `0.457` | `0.317` |
| `temp_ml` | `-1.13` | `4.82` | `0.219` | `0.000` | `17.31` | `0.397` | `76.2%` | `1.22 / 1.76` | `0.97 / 1.35` | `+0.071` | `+0.061` | `0.464` | `0.467` | `0.314` |
| `reg_diag_eb` | `-0.36` | `4.11` | `0.177` | `0.000` | `20.26` | `0.419` | `91.4%` | `1.12 / 1.47` | `0.91 / 1.21` | `+0.063` | `+0.050` | `0.477` | `0.386` | `0.234` |
| `gls_eb_global` | `-0.09` | `4.21` | `0.165` | `0.000` | `27.07` | `0.424` | `95.4%` | `1.12 / 1.44` | `0.91 / 1.19` | `+0.076` | `+0.087` | `0.419` | `0.347` | `0.200` |
| `gls_eb_reg` | `+0.17` | `4.12` | `0.175` | `0.000` | `24.55` | `0.421` | `95.4%` | `1.16 / 1.47` | `0.91 / 1.19` | `+0.051` | `+0.051` | `0.469` | `0.346` | `0.202` |
| `sandwich_eb` | `-1.13` | `4.67` | `0.358` | `0.024` | `7.09` | `0.334` | `79.4%` | `1.15 / 1.66` | `0.94 / 1.28` | `+0.105` | `+0.092` | `0.406` | `0.714` | `0.559` |
| `gls_eb_esrc_global` | `-0.08` | `4.17` | `0.179` | `0.000` | `22.35` | `0.418` | `95.9%` | `1.11 / 1.43` | `0.90 / 1.18` | `+0.076` | `+0.088` | `0.410` | `0.393` | `0.237` |
| `gls_eb_esrc_reg_ms` | `+0.03` | `4.11` | `0.187` | `0.000` | `20.95` | `0.415` | `95.6%` | `1.14 / 1.45` | `0.90 / 1.19` | `+0.058` | `+0.062` | `0.449` | `0.393` | `0.239` |
| `gls_global_sand_emp_lw` | `-0.09` | `4.21` | `0.447` | `0.054` | `4.69` | `0.293` | `95.4%` | `1.12 / 1.44` | `0.91 / 1.19` | `+0.087` | `+0.090` | `0.414` | `0.808` | `0.662` |

Note on `reg_diag_eb` vs `gls_*` on raw `gt_meas`: `reg_diag_eb` (`4.11 mm`) ties `gls_eb_esrc_reg_ms` (`4.11 mm`) and is `0.10 mm` lower than `gls_eb_global` (`4.21 mm`) because `mouth_width` carries a `+6.23 mm` FLAME-vs-GNM annotation gap partially offset by `reg_diag_eb`'s shape shrinkage (see Section 5). Once the annotation gap is removed (`oracle_reg25`), `gls_eb_reg` (`2.14 mm`), `gls_eb_esrc_reg_ms` (`2.16 mm`), and `gls_eb_global` (`2.26 mm`) all beat `reg_diag_eb` (`2.49 mm`), `naive` (`3.46 mm`), and `gnm_style` (`4.57 mm`).

---

## 4. 133-Fold LOSO Conformal Suite (Nominal `0.90`)

### A. Target = `gt_meas` (Raw FLAME 7-Landmark Distances, `cov90 / width90_mm`)

| Method | `sym_norm` | `sym_abs` | `shift_sym_norm_loo` | `shift_sym_abs_loo` | `asym_norm` | `asym_abs` | `sym_norm_subj_wt` | `shift_sym_norm_subj_wt` | `symN` J6 | `shfN` J6 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `naive` | `0.898 / 13.69` | `0.899 / 13.36` | `0.899 / 10.65` | `0.899 / 10.60` | `0.896 / 10.80` | `0.897 / 10.68` | `0.900 / 13.79` | `0.899 / 10.64` | `0.897 / 19.11` | `0.899 / 14.31` |
| `gnm_style` | `0.899 / 15.81` | `0.899 / 15.75` | `0.899 / 13.56` | `0.899 / 13.76` | `0.898 / 14.11` | `0.898 / 14.22` | `0.893 / 15.32` | `0.893 / 13.12` | `0.899 / 22.90` | `0.899 / 18.40` |
| `temp_ml` | `0.898 / 13.96` | `0.899 / 13.75` | `0.899 / 11.00` | `0.899 / 11.03` | `0.898 / 11.20` | `0.897 / 11.22` | `0.900 / 13.99` | `0.899 / 11.02` | `0.898 / 19.71` | `0.897 / 14.91` |
| `reg_diag_eb` | `0.898 / 12.22` | `0.898 / 11.99` | `0.898 / 9.30` | `0.899 / 9.21` | `0.897 / 9.39` | `0.897 / 9.26` | `0.909 / 12.58` | `0.909 / 9.61` | `0.898 / 16.90` | `0.898 / 13.47` |
| `gls_eb_global` | `0.898 / 12.74` | `0.899 / 11.98` | `0.899 / 9.51` | `0.899 / 9.23` | `0.897 / 9.70` | `0.896 / 9.21` | `0.913 / 13.29` | `0.911 / 9.83` | `0.898 / 17.56` | `0.899 / 14.00` |
| `gls_eb_reg` | `0.898 / 12.31` | `0.899 / 11.71` | `0.898 / 9.30` | `0.899 / 8.99` | `0.897 / 9.41` | `0.896 / 8.98` | `0.911 / 12.72` | `0.909 / 9.57` | `0.898 / 17.17` | `0.898 / 13.83` |
| `sandwich_eb` | `0.898 / 14.28` | `0.899 / 13.36` | `0.898 / 10.81` | `0.899 / 10.60` | `0.897 / 10.88` | `0.897 / 10.68` | `0.905 / 14.58` | `0.902 / 10.92` | `0.899 / 20.27` | `0.900 / 15.01` |
| `gls_eb_esrc_global` | `0.899 / 12.59` | `0.899 / 11.87` | `0.898 / 9.40` | `0.898 / 9.11` | `0.896 / 9.59` | `0.897 / 9.13` | `0.913 / 13.13` | `0.911 / 9.75` | `0.899 / 17.39` | `0.899 / 13.85` |
| `gls_eb_esrc_reg_ms` | `0.898 / 12.32` | `0.898 / 11.72` | `0.899 / 9.31` | `0.898 / 9.02` | `0.896 / 9.43` | `0.897 / 9.02` | `0.911 / 12.72` | `0.909 / 9.61` | `0.899 / 16.97` | `0.899 / 13.81` |
| `gls_global_sand_emp_lw` | `0.898 / 12.61` | `0.899 / 11.98` | `0.898 / 9.46` | `0.899 / 9.23` | `0.897 / 9.59` | `0.896 / 9.21` | `0.913 / 13.13` | `0.911 / 9.75` | `0.898 / 17.28` | `0.898 / 13.61` |

Subject-level `sym_norm` coverage spread (`133` subjects): `0.892–0.913 ± 0.112–0.150` (min `0.20–0.37`, max `1.00`). Per-regime `gls_eb_global` `sym_norm`: `fg2018_hq 0.936 / 13.73 mm`, `free_indoors 0.891 / 12.27 mm`, `free_outdoors 0.867 / 12.39 mm` (`sym_abs`: `0.908 / 0.906 / 0.876` at `11.98 mm`).

### B. Target = `oracle_reg25` (Convention-Aligned 3D Oracle, `cov90 / width90_mm`)

| Method | `sym_norm` | `sym_abs` | `shift_sym_norm_loo` | `shift_sym_abs_loo` | `asym_norm` | `asym_abs` |
|---|---:|---:|---:|---:|---:|---:|
| `naive` | `0.899 / 10.22` | `0.898 / 9.70` | `0.900 / 8.03` | `0.900 / 7.96` | `0.898 / 8.15` | `0.898 / 8.05` |
| `gnm_style` | `0.899 / 12.64` | `0.900 / 12.38` | `0.899 / 11.30` | `0.900 / 11.46` | `0.898 / 12.00` | `0.899 / 12.20` |
| `reg_diag_eb` | `0.898 / 8.41` | `0.899 / 8.07` | `0.899 / 7.00` | `0.899 / 6.95` | `0.898 / 7.06` | `0.897 / 6.94` |
| `gls_eb_global` | `0.899 / 8.14` | `0.898 / 7.46` | `0.899 / 6.67` | `0.899 / 6.42` | `0.897 / 6.81` | `0.897 / 6.42` |
| `gls_eb_reg` | `0.899 / 7.55` | `0.899 / 7.01` | `0.898 / 6.60` | `0.899 / 6.40` | `0.897 / 6.75` | `0.897 / 6.44` |
| `sandwich_eb` | `0.899 / 10.97` | `0.898 / 9.70` | `0.899 / 8.26` | `0.900 / 7.96` | `0.897 / 8.42` | `0.898 / 8.05` |
| `gls_eb_esrc_global` | `0.899 / 7.95` | `0.898 / 7.28` | `0.899 / 6.46` | `0.899 / 6.23` | `0.897 / 6.62` | `0.897 / 6.21` |
| `gls_eb_esrc_reg_ms` | `0.899 / 7.71` | `0.898 / 7.09` | `0.899 / 6.46` | `0.899 / 6.25` | `0.896 / 6.62` | `0.898 / 6.29` |
| `gls_global_sand_emp_lw` | `0.898 / 8.11` | `0.898 / 7.46` | `0.899 / 6.64` | `0.899 / 6.42` | `0.898 / 6.80` | `0.897 / 6.42` |

---

## 5. 3-Way Additive Bias Decomposition (`total = scale + shape_glr + convention`)

- Template vs 133 raw Di3D scans: `s_template_icp = 0.9859 ± 0.0484`, rigid S2M median `1.62 mm`.
- Pure 3D `oracle_reg25` (`reg_lam=25.0`): S2M median `0.411 mm`, mean `0.575 mm`, `alpha_rms = 0.434`.
- Convention gap (`oracle_GNM - FLAME_lm7`): `outer_eye_dist = -3.51 mm` (cf. NoW `.pp`: `-3.50 mm`), `nose_height = +1.33 mm` (cf. NoW `.pp`: `+1.36 mm`), `mouth_width = +6.23 mm` (`R_mouth: -3.05 mm`, `L_mouth: +3.12 mm`, tangential `3.68–3.74 mm`), `inner_eye_dist = +0.10 mm`, `eye_mouth_L/R = +0.43 / +0.54 mm`.

| Method | `s_icp` (within SD) | `vs oracle_reg25` RMSE | `vs oracle_reg25` Raw90 | `outer_eye` (`tot = scale + shape + conv`) | `mouth_width` (`tot = scale + shape + conv`) |
|---|---:|---:|---:|---|---|
| `naive` | `1.0081 (0.0245)` | `3.46` | `0.351` | `-5.36 = -0.55 - 1.30 - 3.51` | `+4.42 = -0.32 - 1.48 + 6.23` |
| `gnm_style` | `1.0125 (0.0482)` | `4.57` | `0.324` | `-5.42 = -0.57 - 1.34 - 3.51` | `+3.95 = -0.35 - 1.93 + 6.23` |
| `reg_diag_eb` | `0.9921 (0.0145)` | `2.49` | `0.303` | `-4.35 = +0.71 - 1.54 - 3.51` | `+5.38 = +0.40 - 1.25 + 6.23` |
| `gls_eb_global` | `0.9875 (0.0118)` | `2.26` | `0.311` | `-3.87 = +1.08 - 1.44 - 3.51` | `+6.27 = +0.63 - 0.59 + 6.23` |
| `gls_eb_reg` | `0.9829 (0.0129)` | `2.14` | `0.333` | `-3.68 = +1.50 - 1.66 - 3.51` | `+6.33 = +0.88 - 0.77 + 6.23` |

---

## 6. Cross-Dataset Conformal Transfer (`ESRC 133 subj ↔ NoW 20 subj`)

### Target = `oracle_reg25` (Convention-Aligned)

| Method | `E → N symN` | `E → N symA` | `E → N shfN` | `E → N subW` | `N → E symN` | `N → E shfN` |
|---|---:|---:|---:|---:|---:|---:|
| `naive` | `0.896 / 10.98` | `0.866 / 9.71` | `0.821 / 8.62` | `0.885 / 10.78` | `0.898 / 10.61` | `0.925 / 9.90` |
| `gnm_style` | `0.917 / 13.87` | `0.894 / 12.40` | `0.879 / 12.37` | `0.902 / 13.23` | `0.885 / 12.15` | `0.892 / 11.98` |
| `reg_diag_eb` | `0.909 / 9.04` | `0.885 / 8.08` | `0.808 / 7.52` | `0.911 / 9.08` | `0.880 / 8.20` | `0.865 / 8.04` |
| `gls_eb_global` | `0.925 / 9.23` | `0.870 / 7.47` | `0.874 / 7.58` | `0.928 / 9.35` | `0.826 / 6.90` | `0.820 / 6.43` |
| `gls_eb_reg` | `0.913 / 8.53` | `0.862 / 7.02` | `0.858 / 7.45` | `0.917 / 8.59` | `0.871 / 7.13` | `0.837 / 6.71` |
| `sandwich_eb` | `0.943 / 13.28` | `0.866 / 9.71` | `0.885 / 9.98` | `0.942 / 13.18` | `0.824 / 9.40` | `0.864 / 8.74` |

### Target = `gt_meas_raw` (Raw Dataset Landmarks)

| Method | `E → N symN` | `E → N symA` | `E → N shfN` | `E → N subW` | `N → E symN` | `N → E shfN` |
|---|---:|---:|---:|---:|---:|---:|
| `naive` | `0.901 / 14.69` | `0.879 / 13.37` | `0.814 / 11.41` | `0.905 / 14.81` | `0.890 / 13.56` | `0.891 / 12.45` |
| `gnm_style` | `0.911 / 17.33` | `0.884 / 15.77` | `0.855 / 14.85` | `0.901 / 16.76` | `0.890 / 15.25` | `0.882 / 14.24` |
| `reg_diag_eb` | `0.868 / 13.14` | `0.845 / 12.00` | `0.775 / 9.98` | `0.884 / 13.54` | `0.911 / 13.03` | `0.898 / 11.91` |
| `gls_eb_global` | `0.901 / 14.45` | `0.849 / 11.98` | `0.809 / 10.77` | `0.915 / 15.10` | `0.832 / 11.48` | `0.823 / 10.46` |
| `gls_eb_reg` | `0.884 / 13.89` | `0.832 / 11.71` | `0.804 / 10.49` | `0.894 / 14.37` | `0.862 / 12.06` | `0.837 / 10.67` |
| `sandwich_eb` | `0.949 / 17.26` | `0.879 / 13.37` | `0.857 / 13.04` | `0.955 / 17.62` | `0.828 / 12.21` | `0.825 / 11.12` |

---

## 7. Negative Findings, Caveats & Limitations

1. **Unnormalized `*_abs` remains slightly narrower than `*_norm`**: on `gt_meas`, `gls_eb_global` `sym_abs` is `11.98` vs `sym_norm 12.74 mm` (`-6.0%`), and on `oracle_reg25`, `7.46` vs `8.14 mm` (`-8.4%`). `sym_abs` also showed tighter coverage parity between `fg2018_hq` and `free_indoors` (`0.908/0.906` vs `0.936/0.891`). This replicates the NoW finding: predicted $\hat{\sigma}$ does not track cross-subject bias magnitude well enough to outperform constant-width conformal scoring.
2. **Cross-subject bias dominates (`61.7%–95.9%` of MSE)**, keeping uncalibrated `Raw90` low (`0.165–0.358`); even `emp_lw` sandwich only lifts `Raw90` to `0.447` on `gt_meas` (`0.702` on `oracle_reg25`, `NLL 27.07 → 4.69`).
3. **Shift-corrected conformal (`shift_sym_norm`) does not transfer across datasets**: transferring `ESRC` bias shifts (which include `+6.23 mm` FLAME mouth gap) onto `NoW` drops coverage to `0.775–0.857` (`gt_meas`) and `0.808–0.885` (`oracle_reg25`). Use `sym_norm` or `sym_norm_subj_wt` for zero-shot cross-cohort transfer (`ESRC → NoW` hits `0.913–0.925` on `oracle_reg25`).
4. **Yaw stratification convention bug**: all `2,168` images fell into the `ge30` bin because `extract_yaw_deg` used `Rotation.from_matrix(R).as_euler("YXZ", degrees=True)[0]` directly without accounting for GNM's rotated/flipped world-axis convention. Do **not** interpret `yaw_and_filtered_*.by_yaw_abs` as profile-view stratification; recompute relative to the frontal template frame in a follow-up script if yaw breakdown is needed.
5. **Track C per-vertex ranking remains weak across all 10 methods**: `Sp_n = +0.050–+0.092`, `AUSE = 0.406–0.477` (consistent with NoW's `+0.103–+0.122`).
6. **Remaining scope limits**: simplified NumPy/T4 fitter excludes 16 eyeball-bound sclera landmarks and omits the official JAX Fitter's L1 loss, collision term, and `teeth=100.0` prior weight; `FG2018 LQ` (`1,324` low-res crops) was not evaluated in this primary high-res run.
