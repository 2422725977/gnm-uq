# Gate experiment results (`smoke`)

GNM commit `69a73d4` · seeds=1 · test images=200 · landmarks=729

Noise config: `{"sigma0": 1.5, "sigma_logsd": 0.35, "nugget": 0.3, "ell": 0.02, "region_sd": 0.6, "kappa": 0.8, "report_jitter": 0.15}`

Cells are mean±sd across seeds. Nominal coverage 0.90.

## Calibration set size n_cal = 50

### Raw (model-based) 90% intervals

| Method | coef cov | outer_eye_dist cov | nose_width cov | mouth_width cov | face_height cov | mean width mm | mean RMSE mm |
|---|---|---|---|---|---|---|---|
| Naive independent (1/σ̂²) | 0.71 | 0.20 | 0.41 | 0.28 | 0.42 | 1.12 | 1.28 |
| GNM-style tempered (power 0.25) | 0.71 | 0.19 | 0.43 | 0.29 | 0.40 | 1.19 | 1.41 |
| Global temperature, marginal ML (no labels) | 0.72 | 0.21 | 0.41 | 0.29 | 0.42 | 1.14 | 1.27 |
| Global temperature, tuned on calib coverage (labels) | 0.91 | 0.89 | 0.96 | 0.94 | 0.95 | 4.95 | 1.32 |
| Sandwich + Ledoit-Wolf Σ̂ (labels) | 0.87 | 0.71 | 0.87 | 0.78 | 0.72 | 3.16 | 1.28 |
| GLS + Ledoit-Wolf Σ̂ (labels) | 0.79 | 0.33 | 0.47 | 0.39 | 0.45 | 1.45 | 1.30 |
| GLS + factor-analysis Σ̂ (labels) | 0.72 | 0.24 | 0.39 | 0.25 | 0.39 | 1.01 | 1.22 |
| GLS + parametric Σ(θ), empirical Bayes (no labels) | 0.88 | 0.55 | 0.85 | 0.80 | 0.77 | 1.61 | 0.70 |
| GLS + true Σ (oracle) | 0.91 | 0.90 | 0.86 | 0.91 | 0.92 | 1.75 | 0.53 |

### After split conformal (normalized scores)

| Method | outer_eye_dist cov | nose_width cov | mouth_width cov | face_height cov | mean width mm |
|---|---|---|---|---|---|
| Naive independent (1/σ̂²) | 0.91 | 0.96 | 0.93 | 0.86 | 4.42 |
| GNM-style tempered (power 0.25) | 0.94 | 1.00 | 0.91 | 0.86 | 5.14 |
| Global temperature, marginal ML (no labels) | 0.91 | 0.96 | 0.93 | 0.86 | 4.42 |
| Global temperature, tuned on calib coverage (labels) | 0.97 | 0.96 | 0.91 | 0.95 | 5.07 |
| Sandwich + Ledoit-Wolf Σ̂ (labels) | 0.91 | 0.96 | 0.93 | 0.86 | 4.40 |
| GLS + Ledoit-Wolf Σ̂ (labels) | 0.18 | 0.30 | 0.20 | 0.30 | 0.80 |
| GLS + factor-analysis Σ̂ (labels) | 0.36 | 0.67 | 0.62 | 0.67 | 2.02 |
| GLS + parametric Σ(θ), empirical Bayes (no labels) | 0.89 | 0.96 | 0.83 | 0.94 | 2.42 |
| GLS + true Σ (oracle) | 0.97 | 0.85 | 0.79 | 0.94 | 1.84 |

Fitted: τ_ML=1.02, τ_cov=10.02, EB s=1.28, ρ=0.66, ℓ=1.83 cm
