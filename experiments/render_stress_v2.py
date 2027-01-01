# /// script
# requires-python = ">=3.12"
# dependencies = ["numpy", "matplotlib"]
# ///
"""Render results/<tag>.json from stress_test_v2.py into markdown + 2-panel summary figure."""
from __future__ import annotations

import json
from pathlib import Path
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
ORDER = ["naive", "gnm_style", "temp_ml", "temp_cov", "reg_diag_eb",
         "gls_eb_global", "gls_eb_reg", "sandwich_eb", "oracle"]
SHORT = {
    "naive": "Naive (1/σ̂²)",
    "gnm_style": "GNM pwr=0.25",
    "temp_ml": "Temp ML (0-lbl)",
    "temp_cov": "Temp Cov (lbl)",
    "reg_diag_eb": "RegDiag EB (0-lbl)",
    "gls_eb_global": "Global EB GLS (0-lbl)",
    "gls_eb_reg": "Reg+Corr EB GLS (0-lbl)",
    "sandwich_eb": "Sandwich EB (0-lbl)",
    "oracle": "Oracle GLS",
}
REGIME_TITLE = {
    "R1_short_range_t5": "R1: Short-range (ℓ=0.8 cm) + inverted σ̂ + Student-t(5)",
    "R2_occlusion_patch": "R2: R1 + random patch occlusion (ℓ=2.5 cm) + region shifts",
    "R3_prior_shift_bias": "R3: R1 + heavy-tailed prior t(5) + shared 2D bias",
}


def ms(d, digits=2):
    m, s = d["mean"], d["sd"]
    return f"{m:.{digits}f}" if s == 0 else f"{m:.{digits}f}±{s:.{digits}f}"


def main(tag: str):
    rep = json.loads((RESULTS / f"{tag}.json").read_text())
    args = rep["args"]
    lines = [
        f"# Empirically Anchored Nonlinear Stress-Test (`{tag}`)",
        "",
        f"GNM Head v4 (`L=729`, `K_id=253`, `K_ex=383`) · seeds={args['seeds']} · "
        f"n_eb={args['n_eb']} (unlabeled) · n_fit={args['n_fit']} · n_cf={args['n_cf']} · n_test={args['n_test']}",
        "",
        "True regional multipliers `m_r = σ_true / σ̂` (`"
        + ", ".join(f"{n}:{m}" for n, m in zip(rep["region_names"], rep["region_true_mult"]))
        + "`). Nominal 90% coverage. Outer-4 metrics: `outer_eye_dist`, `nose_width`, `mouth_width`, `face_height`.",
        "",
    ]

    for reg, block in rep["regimes"].items():
        S = block["summary"]["methods"]
        f = block["summary"]["fitted"]
        lines += [
            f"## {REGIME_TITLE.get(reg, reg)}",
            "",
            "| Method | Raw cov | Raw w (mm) | RMSE (mm) | NLL | CRPS | ECE | Conf cov | Conf w (mm) | Joint cov | Joint w (mm) | ≤2mm pass | Teeth cov (raw/conf) |",
            "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|",
        ]
        for k in ORDER:
            r = S[k]["raw"]
            c = S[k]["conformal"]
            d_r = ms(r["cov90"]["dental_arch_width"])
            d_c = ms(c["cov90"]["dental_arch_width"])
            lines.append(
                f"| **{SHORT[k]}** | {ms(r['cov90_outer_mean'])} | {ms(r['width_outer_mm'])} | "
                f"{ms(r['rmse_outer_mm'])} | {ms(r['nll'])} | {ms(r['crps_mm'])} | {ms(r['ece'], 3)} | "
                f"{ms(c['cov90_outer_mean'])} | {ms(c['width_outer_mm'])} | "
                f"{ms(c['joint_cov90_outer'])} | {ms(c['joint_width_outer_mm'])} | "
                f"{ms(c['tol2mm_pass_mean'])} | {d_r} / {d_c} |"
            )
        # Conditional coverage mini-table (comparing key baselines vs proposed)
        cond_keys = [k for k in ("frontal_lt10", "angled_ge15", "unoccluded", "occluded")
                     if k in S["naive"]["conditional"]]
        if cond_keys:
            lines += ["", "Conditional 90% coverage (raw / conformal, outer-4 mean):", "",
                      "| Method | " + " | ".join(f"{ck}" for ck in cond_keys) + " |",
                      "|---|" + "---|" * len(cond_keys)]
            for k in ("naive", "gnm_style", "temp_cov", "reg_diag_eb", "gls_eb_global", "gls_eb_reg", "sandwich_eb", "oracle"):
                cells = [f"{ms(S[k]['conditional'][ck]['raw_cov'])} / {ms(S[k]['conditional'][ck]['cf_cov'])}"
                         for ck in cond_keys]
                lines.append(f"| {SHORT[k]} | " + " | ".join(cells) + " |")
        # Fitted parameters & PDI
        s_hat = f["eb_reg"]["s_reg"]
        s_str = ", ".join(f"{n}:{v:.2f}" for n, v in zip(rep["region_names"], s_hat))
        p_o = {k: round(v["mean"], 3) for k, v in S["gls_eb_reg"]["pdi_open"].items()}
        p_c = {k: round(v["mean"], 3) for k, v in S["gls_eb_reg"]["pdi_closed"].items()}
        lines += [
            "",
            f"- Fitted `τ_ML={ms(f['tau_ml'])}`, `τ_cov={ms(f['tau_cov'])}`, "
            f"`eb_global=(s={ms(f['eb_global']['s'])}, ρ={ms(f['eb_global']['rho'])}, ℓ={ms(f['eb_global']['ell_cm'])} cm)`, "
            f"`eb_reg=(ρ={ms(f['eb_reg']['rho'])}, ℓ={ms(f['eb_reg']['ell_cm'])} cm)`",
            f"- Fitted `eb_reg s_r`: `{s_str}`",
            f"- Prior Dominance Index (`gls_eb_reg`, post var / prior var): open `{p_o}` · closed `{p_c}`",
            "",
        ]

    md_path = RESULTS / f"{tag}.md"
    md_path.write_text("\n".join(lines))

    # Plot summary figure across regimes
    regimes = list(rep["regimes"].keys())
    plt.rcParams.update({"font.size": 9.5, "axes.spines.top": False, "axes.spines.right": False, "figure.dpi": 160})
    fig, axes = plt.subplots(2, len(regimes), figsize=(4.8 * len(regimes), 7.6), constrained_layout=True, squeeze=False)
    colors = {
        "naive": "#7f7f7f", "gnm_style": "#8c564b", "temp_ml": "#bcbd22",
        "temp_cov": "#e377c2", "reg_diag_eb": "#17becf", "gls_eb_global": "#ff7f0e",
        "gls_eb_reg": "#1f77b4", "sandwich_eb": "#9467bd", "oracle": "#2ca02c",
    }
    xp = np.arange(len(ORDER))
    short_lbl = ["Naive", "GNM\n0.25", "Temp\nML", "Temp\nCov", "Reg\nDiag", "Glob\nEB", "Reg+\nCorr", "Sand\nEB", "Oracle"]
    for col, reg in enumerate(regimes):
        S = rep["regimes"][reg]["summary"]["methods"]
        # Top row: Raw vs Conformal coverage
        ax = axes[0, col]
        rc = [S[k]["raw"]["cov90_outer_mean"]["mean"] for k in ORDER]
        rs = [S[k]["raw"]["cov90_outer_mean"]["sd"] for k in ORDER]
        cc = [S[k]["conformal"]["cov90_outer_mean"]["mean"] for k in ORDER]
        ax.bar(xp - 0.19, rc, width=0.36, yerr=rs, capsize=2, color=[colors[k] for k in ORDER], alpha=0.88, label="Raw")
        ax.bar(xp + 0.19, cc, width=0.36, color=[colors[k] for k in ORDER], alpha=0.40, hatch="//", edgecolor="#333333", lw=0.6, label="+Conformal")
        ax.axhline(0.90, color="black", ls="--", lw=1.0)
        ax.set_ylim(0.0, 1.16)
        ax.set_xticks(xp)
        ax.set_xticklabels(short_lbl, fontsize=7.5)
        ax.set_title(REGIME_TITLE.get(reg, reg).replace(": ", ":\n"), fontsize=9.2)
        if col == 0:
            ax.set_ylabel("90% empirical coverage (outer-4)")
            ax.legend(fontsize=7.8, frameon=False, loc="upper left", ncol=2)
        # Bottom row: Conformal width (mm) & RMSE (mm)
        ax = axes[1, col]
        cw = [S[k]["conformal"]["width_outer_mm"]["mean"] for k in ORDER]
        cs = [S[k]["conformal"]["width_outer_mm"]["sd"] for k in ORDER]
        rm = [S[k]["raw"]["rmse_outer_mm"]["mean"] for k in ORDER]
        bars = ax.bar(xp - 0.19, cw, width=0.36, yerr=cs, capsize=2, color=[colors[k] for k in ORDER], alpha=0.85, label="Conf width (mm)")
        ax.bar(xp + 0.19, rm, width=0.36, color="#333333", alpha=0.55, label="RMSE (mm)")
        for b, sd_v in zip(bars, cs):
            h = b.get_height()
            ax.text(b.get_x() + b.get_width() / 2, h + sd_v + 0.08, f"{h:.2f}",
                    ha="center", va="bottom", fontsize=6.6, rotation=90)
        ax.set_xticks(xp)
        ax.set_xticklabels(short_lbl, fontsize=7.5)
        ax.set_ylim(0, max(c + s for c, s in zip(cw, cs)) * 1.28)
        if col == 0:
            ax.set_ylabel("Millimetres (mm)")
            ax.legend(fontsize=7.8, frameon=False, loc="upper right", ncol=2)
    fig_path = RESULTS / f"{tag}.png"
    fig.savefig(fig_path, bbox_inches="tight")
    print(f"wrote {md_path} and {fig_path}")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "stress_v2")
