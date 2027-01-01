# Gate experiment results (`gate`)

GNM commit `69a73d4` · seeds=3 · test images=1000 · landmarks=729 · unlabeled images=500 · labeled calib split 50/50 into fit / conformal

Noise config: `{"sigma0": 1.5, "sigma_logsd": 0.35, "nugget": 0.3, "ell": 0.02, "region_sd": 0.6, "kappa": 0.8, "report_jitter": 0.15}`

Cells are mean±sd across seeds. Nominal coverage 0.90.

## Calibration set size n_cal = 100

### Raw (model-based) 90% intervals

| Method | coef cov | outer_eye_dist cov | nose_width cov | mouth_width cov | face_height cov | mean width mm | mean RMSE mm |
|---|---|---|---|---|---|---|---|
| Naive independent (1/σ̂²) | 0.73±0.01 | 0.23±0.02 | 0.41±0.02 | 0.31±0.02 | 0.40±0.02 | 1.10 | 1.23 |
| GNM-style tempered (power 0.25) | 0.72±0.01 | 0.23±0.02 | 0.37±0.01 | 0.30±0.02 | 0.38±0.01 | 1.19 | 1.40 |
| Global temperature, marginal ML (no labels) | 0.74±0.01 | 0.23±0.02 | 0.42±0.02 | 0.32±0.02 | 0.41±0.02 | 1.13 | 1.23 |
| Global temperature, tuned on calib coverage (labels) | 0.92±0.01 | 0.84±0.04 | 0.94±0.02 | 0.93±0.02 | 0.93±0.01 | 4.40 | 1.26 |
| Sandwich + Ledoit-Wolf Σ̂ (labels) | 0.89±0.00 | 0.78±0.04 | 0.82±0.04 | 0.77±0.02 | 0.81±0.03 | 3.17 | 1.23 |
| GLS + Ledoit-Wolf Σ̂ (labels) | 0.80±0.00 | 0.36±0.00 | 0.47±0.03 | 0.39±0.01 | 0.47±0.00 | 1.47 | 1.28 |
| GLS + factor-analysis Σ̂ (labels) | 0.72±0.00 | 0.26±0.02 | 0.36±0.02 | 0.28±0.02 | 0.40±0.04 | 1.02 | 1.17 |
| GLS + parametric Σ(θ), empirical Bayes (no labels) | 0.86±0.00 | 0.53±0.00 | 0.86±0.01 | 0.76±0.04 | 0.76±0.04 | 1.54 | 0.69 |
| GLS + true Σ (oracle) | 0.90±0.00 | 0.90±0.00 | 0.90±0.01 | 0.89±0.01 | 0.90±0.01 | 1.69 | 0.52 |

### After split conformal (normalized scores)

| Method | outer_eye_dist cov | nose_width cov | mouth_width cov | face_height cov | mean width mm |
|---|---|---|---|---|---|
| Naive independent (1/σ̂²) | 0.94±0.03 | 0.92±0.01 | 0.92±0.04 | 0.93±0.02 | 4.44 |
| GNM-style tempered (power 0.25) | 0.94±0.03 | 0.94±0.00 | 0.92±0.04 | 0.94±0.02 | 5.25 |
| Global temperature, marginal ML (no labels) | 0.94±0.03 | 0.93±0.01 | 0.92±0.04 | 0.93±0.02 | 4.43 |
| Global temperature, tuned on calib coverage (labels) | 0.92±0.02 | 0.91±0.06 | 0.91±0.04 | 0.96±0.02 | 4.68 |
| Sandwich + Ledoit-Wolf Σ̂ (labels) | 0.94±0.03 | 0.92±0.01 | 0.92±0.04 | 0.93±0.02 | 4.43 |
| GLS + Ledoit-Wolf Σ̂ (labels) | 0.93±0.01 | 0.93±0.01 | 0.94±0.03 | 0.94±0.04 | 4.72 |
| GLS + factor-analysis Σ̂ (labels) | 0.93±0.02 | 0.93±0.01 | 0.91±0.02 | 0.90±0.04 | 4.06 |
| GLS + parametric Σ(θ), empirical Bayes (no labels) | 0.93±0.01 | 0.92±0.03 | 0.91±0.04 | 0.94±0.04 | 2.48 |
| GLS + true Σ (oracle) | 0.91±0.05 | 0.91±0.05 | 0.92±0.03 | 0.93±0.03 | 1.83 |

Fitted: τ_ML=1.04±0.00, τ_cov=8.38±1.66, EB s=1.29±0.01, ρ=0.66±0.00, ℓ=1.85±0.02 cm

## Calibration set size n_cal = 400

### Raw (model-based) 90% intervals

| Method | coef cov | outer_eye_dist cov | nose_width cov | mouth_width cov | face_height cov | mean width mm | mean RMSE mm |
|---|---|---|---|---|---|---|---|
| Naive independent (1/σ̂²) | 0.72±0.00 | 0.23±0.00 | 0.41±0.01 | 0.32±0.03 | 0.41±0.02 | 1.10 | 1.21 |
| GNM-style tempered (power 0.25) | 0.71±0.00 | 0.23±0.02 | 0.38±0.02 | 0.30±0.01 | 0.40±0.03 | 1.19 | 1.36 |
| Global temperature, marginal ML (no labels) | 0.73±0.00 | 0.24±0.00 | 0.42±0.02 | 0.33±0.03 | 0.43±0.03 | 1.13 | 1.20 |
| Global temperature, tuned on calib coverage (labels) | 0.91±0.01 | 0.82±0.04 | 0.93±0.01 | 0.93±0.00 | 0.93±0.01 | 4.01 | 1.19 |
| Sandwich + Ledoit-Wolf Σ̂ (labels) | 0.89±0.01 | 0.87±0.03 | 0.86±0.02 | 0.89±0.01 | 0.89±0.01 | 3.72 | 1.21 |
| GLS + Ledoit-Wolf Σ̂ (labels) | 0.76±0.00 | 0.48±0.01 | 0.54±0.03 | 0.53±0.04 | 0.50±0.00 | 1.32 | 0.94 |
| GLS + factor-analysis Σ̂ (labels) | 0.79±0.00 | 0.51±0.01 | 0.55±0.03 | 0.54±0.05 | 0.51±0.02 | 1.27 | 0.88 |
| GLS + parametric Σ(θ), empirical Bayes (no labels) | 0.86±0.00 | 0.57±0.00 | 0.85±0.02 | 0.77±0.04 | 0.76±0.04 | 1.54 | 0.68 |
| GLS + true Σ (oracle) | 0.90±0.00 | 0.90±0.01 | 0.90±0.02 | 0.89±0.02 | 0.90±0.00 | 1.69 | 0.52 |

### After split conformal (normalized scores)

| Method | outer_eye_dist cov | nose_width cov | mouth_width cov | face_height cov | mean width mm |
|---|---|---|---|---|---|
| Naive independent (1/σ̂²) | 0.89±0.04 | 0.91±0.03 | 0.90±0.01 | 0.92±0.02 | 4.04 |
| GNM-style tempered (power 0.25) | 0.89±0.03 | 0.91±0.02 | 0.90±0.01 | 0.92±0.03 | 4.58 |
| Global temperature, marginal ML (no labels) | 0.89±0.04 | 0.91±0.03 | 0.90±0.01 | 0.92±0.02 | 4.03 |
| Global temperature, tuned on calib coverage (labels) | 0.89±0.03 | 0.90±0.03 | 0.90±0.02 | 0.90±0.02 | 3.95 |
| Sandwich + Ledoit-Wolf Σ̂ (labels) | 0.89±0.04 | 0.91±0.03 | 0.90±0.01 | 0.91±0.02 | 4.03 |
| GLS + Ledoit-Wolf Σ̂ (labels) | 0.88±0.01 | 0.92±0.03 | 0.92±0.01 | 0.91±0.04 | 3.21 |
| GLS + factor-analysis Σ̂ (labels) | 0.90±0.01 | 0.90±0.04 | 0.90±0.02 | 0.91±0.03 | 2.92 |
| GLS + parametric Σ(θ), empirical Bayes (no labels) | 0.90±0.02 | 0.92±0.00 | 0.89±0.03 | 0.93±0.01 | 2.30 |
| GLS + true Σ (oracle) | 0.90±0.03 | 0.91±0.02 | 0.90±0.02 | 0.91±0.02 | 1.75 |

Fitted: τ_ML=1.04±0.00, τ_cov=7.10±0.41, EB s=1.29±0.01, ρ=0.66±0.00, ℓ=1.85±0.01 cm

## Calibration set size n_cal = 2000

### Raw (model-based) 90% intervals

| Method | coef cov | outer_eye_dist cov | nose_width cov | mouth_width cov | face_height cov | mean width mm | mean RMSE mm |
|---|---|---|---|---|---|---|---|
| Naive independent (1/σ̂²) | 0.72±0.00 | 0.25±0.00 | 0.41±0.00 | 0.34±0.03 | 0.41±0.02 | 1.10 | 1.20 |
| GNM-style tempered (power 0.25) | 0.72±0.01 | 0.25±0.01 | 0.38±0.01 | 0.33±0.00 | 0.40±0.01 | 1.19 | 1.36 |
| Global temperature, marginal ML (no labels) | 0.73±0.00 | 0.26±0.00 | 0.42±0.01 | 0.35±0.03 | 0.43±0.02 | 1.12 | 1.20 |
| Global temperature, tuned on calib coverage (labels) | 0.91±0.00 | 0.83±0.01 | 0.93±0.00 | 0.94±0.00 | 0.92±0.01 | 4.06 | 1.19 |
| Sandwich + Ledoit-Wolf Σ̂ (labels) | 0.89±0.01 | 0.90±0.01 | 0.88±0.01 | 0.89±0.02 | 0.89±0.00 | 3.88 | 1.20 |
| GLS + Ledoit-Wolf Σ̂ (labels) | 0.70±0.01 | 0.57±0.01 | 0.60±0.02 | 0.59±0.02 | 0.57±0.01 | 1.22 | 0.75 |
| GLS + factor-analysis Σ̂ (labels) | 0.83±0.00 | 0.68±0.01 | 0.77±0.01 | 0.78±0.02 | 0.60±0.02 | 1.52 | 0.73 |
| GLS + parametric Σ(θ), empirical Bayes (no labels) | 0.86±0.00 | 0.55±0.05 | 0.85±0.02 | 0.77±0.04 | 0.75±0.05 | 1.54 | 0.68 |
| GLS + true Σ (oracle) | 0.90±0.00 | 0.91±0.00 | 0.90±0.01 | 0.91±0.00 | 0.90±0.01 | 1.69 | 0.51 |

### After split conformal (normalized scores)

| Method | outer_eye_dist cov | nose_width cov | mouth_width cov | face_height cov | mean width mm |
|---|---|---|---|---|---|
| Naive independent (1/σ̂²) | 0.91±0.01 | 0.89±0.01 | 0.89±0.01 | 0.90±0.01 | 3.94 |
| GNM-style tempered (power 0.25) | 0.91±0.02 | 0.89±0.01 | 0.89±0.00 | 0.90±0.00 | 4.45 |
| Global temperature, marginal ML (no labels) | 0.91±0.01 | 0.89±0.01 | 0.89±0.01 | 0.89±0.01 | 3.94 |
| Global temperature, tuned on calib coverage (labels) | 0.91±0.00 | 0.90±0.00 | 0.91±0.01 | 0.90±0.01 | 3.96 |
| Sandwich + Ledoit-Wolf Σ̂ (labels) | 0.91±0.01 | 0.89±0.01 | 0.89±0.01 | 0.90±0.01 | 3.95 |
| GLS + Ledoit-Wolf Σ̂ (labels) | 0.90±0.01 | 0.90±0.00 | 0.91±0.02 | 0.90±0.01 | 2.48 |
| GLS + factor-analysis Σ̂ (labels) | 0.91±0.01 | 0.90±0.01 | 0.90±0.01 | 0.89±0.02 | 2.40 |
| GLS + parametric Σ(θ), empirical Bayes (no labels) | 0.91±0.01 | 0.89±0.01 | 0.90±0.03 | 0.90±0.00 | 2.24 |
| GLS + true Σ (oracle) | 0.90±0.02 | 0.89±0.01 | 0.91±0.02 | 0.91±0.01 | 1.70 |

Fitted: τ_ML=1.03±0.01, τ_cov=7.23±0.24, EB s=1.28±0.00, ρ=0.66±0.00, ℓ=1.84±0.02 cm
