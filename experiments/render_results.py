# /// script
# requires-python = ">=3.12"
# ///
"""Render results/<tag>.json from gate_experiment.py into a markdown report."""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
ORDER = ["naive", "gnm_style", "temp_ml", "temp_cov", "sandwich_lw", "gls_lw",
         "gls_fa", "gls_eb", "oracle"]
LABEL = {
    "naive": "Naive independent (1/σ̂²)",
    "gnm_style": "GNM-style tempered (power 0.25)",
    "temp_ml": "Global temperature, marginal ML (no labels)",
    "temp_cov": "Global temperature, tuned on calib coverage (labels)",
    "sandwich_lw": "Sandwich + Ledoit-Wolf Σ̂ (labels)",
    "gls_lw": "GLS + Ledoit-Wolf Σ̂ (labels)",
    "gls_fa": "GLS + factor-analysis Σ̂ (labels)",
    "gls_eb": "GLS + parametric Σ(θ), empirical Bayes (no labels)",
    "oracle": "GLS + true Σ (oracle)",
}


def ms(d, scale=1.0, digits=2):
    m, s = d["mean"] * scale, d["sd"] * scale
    return f"{m:.{digits}f}" if s == 0 else f"{m:.{digits}f}±{s:.{digits}f}"


def main(tag):
    rep = json.loads((ROOT / "results" / f"{tag}.json").read_text())
    meas = list(next(iter(rep["results"].values()))["summary"]["methods"]["naive"]["meas_cov90"])
    lines = [f"# Gate experiment results (`{tag}`)", "",
             f"GNM commit `{rep['gnm_commit']}` · seeds={rep['args']['seeds']} · "
             f"test images={rep['args']['n_test']} · landmarks={rep['args']['n_landmarks']} · "
             f"unlabeled images={rep['args'].get('n_unlabeled', 'n/a')} · "
             "labeled calib split 50/50 into fit / conformal",
             "", "Noise config: `" + json.dumps(rep["config"]["noise"]) + "`", "",
             "Cells are mean±sd across seeds. Nominal coverage 0.90.", ""]
    for n_cal, block in rep["results"].items():
        S = block["summary"]["methods"]
        lines += [f"## Calibration set size n_cal = {n_cal}", "",
                  "### Raw (model-based) 90% intervals", "",
                  "| Method | coef cov | " + " | ".join(f"{m} cov" for m in meas)
                  + " | mean width mm | mean RMSE mm |",
                  "|---|" + "---|" * (len(meas) + 3)]
        for k in ORDER:
            r = S[k]
            w = sum(r["meas_width_mm"][m]["mean"] for m in meas) / len(meas)
            e = sum(r["meas_rmse_mm"][m]["mean"] for m in meas) / len(meas)
            lines.append(f"| {LABEL[k]} | {ms(r['coef_cov90'])} | "
                         + " | ".join(ms(r["meas_cov90"][m]) for m in meas)
                         + f" | {w:.2f} | {e:.2f} |")
        lines += ["", "### After split conformal (normalized scores)", "",
                  "| Method | " + " | ".join(f"{m} cov" for m in meas) + " | mean width mm |",
                  "|---|" + "---|" * (len(meas) + 1)]
        for k in ORDER:
            r = S[k]["conformal"]
            w = sum(r["meas_width_mm"][m]["mean"] for m in meas) / len(meas)
            lines.append(f"| {LABEL[k]} | " + " | ".join(ms(r["meas_cov90"][m]) for m in meas)
                         + f" | {w:.2f} |")
        f = block["summary"]["fitted"]
        lines += ["", f"Fitted: τ_ML={ms(f['tau_ml'])}, τ_cov={ms(f['tau_cov'])}, "
                  f"EB s={ms(f['eb']['s'])}, ρ={ms(f['eb']['rho'])}, "
                  f"ℓ={ms(f['eb']['ell_m'], 100)} cm", ""]
    out = ROOT / "results" / f"{tag}.md"
    out.write_text("\n".join(lines))
    print("\n".join(lines))


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "gate")
