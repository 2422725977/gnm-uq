# GLR `vit_large` Replication Audit Summary (Colab T4 + Drive Checkpoints)

- **Date**: 2027-01-01
- **Hardware / Backend**: Google Colab Tesla T4 (`ONNXRuntime(CUDA)` via custom `TFL_GELU` handler, `~343 ms/pass`, `~780 ms/img` 2-pass; parity vs LiteRT CPU: `xy_max=0.00079 px`, `sig_max=0.00002 px`) + NumPy/LAPACK CPU for `float64` fitting (`PyTorch 2.14.1+cu130` lacks `sm_75` batched cuSOLVER kernels).
- **Drive Checkpoint Dir**: `MyDrive/gnm-uq/checkpoints/vit_large_audit/` (`real_audit_vit_large.json`, `v3_ffhq_stage.json`, `ffhq_eb_stage.json`, `lfw_e2_stage.json`, `ffhq_glr_vit_large.npz`, `lfw_glr_vit_large.npz`, `ffhq_eb_lins.npz`, `lfw_warm_lins.npz`).
- **GitHub Repo**: `https://github.com/2422725977/gnm-uq` (commit `7319d1e`).

## 1. Side-by-Side Comparison: `edge_xxs` vs `vit_large`

### v3 FFHQ Residual Audit (200/200 converged)

| Experiment | `rmse` (px) | `sig50` (px) | `ratio` vs null | `p0.25 / p0.75 / p2.5` | SE fit (`rho`, `ell`) | `id20_vs_null` | `t_df` |
|---|---|---|---|---|---|---|---|
| `bayes_full` | 0.55 → **0.40** | 1.45 → **0.91** | 0.15× → **0.19×** | `+0.288 / +0.125 / +0.013` | `0.33, 0.67` → **`0.33, 0.52 cm`** | `14.00×` | 5.93 → **4.89** |
| `gnm_tempered_full` (`power=0.25`) | 0.69 → **0.75** | 0.91 | **0.71×** | `+0.542 / +0.379 / +0.026` | **`0.56, 0.84 cm`** | `14.68×` | **4.08** |
| `bayes_ho50` (50% random holdout) | 0.74 → **0.58** | 1.45 → **0.91** | 0.22× → **0.30×** | `+0.480 / +0.312 / +0.034` | `0.48, 0.84` → **`0.53, 0.70 cm`** | `0.98×` | 5.07 → **4.30** |
| `bayes_ho_nose` (whole nose holdout) | 1.12 → **1.08** | 1.20 → **0.74** | 0.72× → **1.58×** | `+0.590 / +0.712 / +0.293` | `0.62, 2.59` → **`0.64, 2.02 cm`** | `2.09×` | **4.60** |

> Eyeball-gaze confound note (`skinning_weights` `[0,0,0.5,0.5]` omitted in simplified NumPy fitter): `eyes` ratio `1.20× / 8.08×` (`edge_xxs`) → `1.66× / 18.14×` (`vit_large`). Cannot be attributed solely to GLR overconfidence without the official JAX Fitter.

### FFHQ 713 Non-Eyeball Landmark Label-Free EB (`n_eb=35`, all `ok=True`)

- `eb_temp`: `tau_ML = 0.575` (`edge_xxs`: `0.337`)
- `eb_reg_diag`: `upper_lip:0.17, lower_lip:0.24, teeth:0.17, tongue:0.10, ears:0.31, hockey_mask:0.19, outer_skin:1.16`
- `eb_global`: `s = 1.299`, `rho = 0.988`, `ell = 5.94 cm` (`edge_xxs`: `0.957, 0.964, 7.16 cm`)
- `eb_reg`: `rho = 0.991`, `ell = 5.70 cm` (`edge_xxs`: `0.976, 6.34 cm`)
  - `s_r`: `upper_lip:1.97, lower_lip:2.10, teeth:1.94, tongue:0.81, ears:1.49, hockey_mask:1.60, outer_skin:1.14`
  - (`edge_xxs`: `upper_lip:1.21, lower_lip:1.89, teeth:0.86, tongue:0.75, ears:0.89, hockey_mask:1.36, outer_skin:0.73`)

### LFW Multi-Photo E2 & 253-Component ICC (Zero 3D Labels, Zero LFW Leakage)

Warm-start RMSE p50: `0.35 px` (`edge_xxs`: `0.50 px`).

| Method | `hit90` | `jhit` | `repRMSE` (mm) | `ICC_out` | `ID >=0.50 / >=0.75` | `Spearman(ICC, 1-PDI)` |
|---|---:|---:|---:|---:|---:|---:|
| `naive` | 0.639 (`0.753`) | 0.557 | 2.78 (`2.41`) | 0.515 (`0.454`) | 3 / 0 | +0.387 |
| `gnm_style` (`power=0.25`) | 0.425 (`0.602`) | 0.230 | 4.60 (`3.41`) | 0.284 (`0.321`) | 0 / 0 | +0.238 |
| `temp_ml` | 0.514 | 0.337 | 3.18 | 0.455 | 2 / 0 | +0.325 |
| `reg_diag_eb` | 0.465 | 0.243 | 2.65 | 0.536 | 8 / 0 | +0.441 |
| `gls_eb_global` | 0.517 (`0.748`) | 0.307 | **2.17** (`1.82`) | **0.570** (`0.412`) | **12 / 1** | **+0.579** |
| `gls_eb_reg` | 0.513 (`0.728`) | 0.310 | **2.28** (`1.93`) | **0.556** (`0.467`) | **13 / 0** | **+0.560** |
| `sandwich_eb` | **0.791** (`0.848`) | **0.763** | 2.78 (`2.41`) | 0.515 | 3 / 0 | +0.377 |

Note: Values in parentheses are local `edge_xxs` reference numbers.
- `gls_eb_global` cuts `repRMSE` by **−21.9%** vs `naive` (`2.78 → 2.17 mm`) and **−52.8%** vs `gnm_style` (`4.60 → 2.17 mm`), and achieves our first identity mode with `ICC ≥ 0.75` (`12/1`).
- `gls_eb_reg` cuts `repRMSE` by **−18.0%** vs `naive` and **−50.4%** vs `gnm_style`, lifting `ID >= 0.50` from `3/253` to `13/253`.
- `sandwich_eb` lifts `hit90` from `0.639 → 0.791` (`jhit 0.557 → 0.763`), whereas `gls_eb` raw intervals undercover (`0.513–0.517`) under FFHQ→LFW domain shift + heavy tails (`t_df ≈ 4.3`), motivating GLS + conformal/sandwich calibration.
