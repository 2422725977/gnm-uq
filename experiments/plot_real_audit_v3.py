# /// script
# requires-python = ">=3.12"
# dependencies = ["numpy", "matplotlib"]
# ///
"""Generate diagnostic 3-panel figure from results/real_residuals_ffhq_v3.json."""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"


def main():
    rep = json.loads((RESULTS / "real_residuals_ffhq_v3.json").read_text())
    ex = rep["experiments"]

    plt.rcParams.update({
        "font.size": 10,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "figure.dpi": 160,
    })
    fig, axes = plt.subplots(1, 3, figsize=(13.5, 4.1), constrained_layout=True)

    # Panel A: spatial correlation vs 3D mesh distance
    ax = axes[0]
    series = [
        ("bayes_full", "In-sample (hockey_mask, L=383)", "#1f77b4", "o", "-"),
        ("bayes_holdout_50pct_hm", "50% held-out (L=191)", "#ff7f0e", "s", "-"),
        ("bayes_holdout_nose", "Whole nose held-out (L=52)", "#d62728", "^", "-"),
    ]
    for key, label, col, mk, ls in series:
        cr = ex[key]["eval"]["corr_real"]
        x = np.array(cr["centers_cm"])
        y = np.array(cr["pearson"], dtype=float)
        m = np.isfinite(y)
        ax.plot(x[m], y[m], ls=ls, marker=mk, color=col, lw=1.8, ms=5, label=label)
        if key == "bayes_holdout_50pct_hm":
            ym = np.array(cr["per_image_median"], dtype=float)
            ax.plot(x[m], ym[m], ls="--", marker="x", color=col, lw=1.2, ms=4.5,
                    alpha=0.8, label="50% held-out (per-image med)")
    cn = ex["bayes_holdout_50pct_hm"]["eval"]["corr_null"]
    x0 = np.array(cn["centers_cm"])
    y0 = np.array(cn["pearson"], dtype=float)
    ax.plot(x0, y0, ls=":", color="#555555", lw=1.5, label="IID-null (50% held-out)")
    cn_f = ex["bayes_full"]["eval"]["corr_null"]
    ax.plot(np.array(cn_f["centers_cm"]), np.array(cn_f["pearson"], dtype=float),
            ls="-.", color="#888888", lw=1.2, label="IID-null (in-sample)")
    ax.axhline(0.0, color="#bbbbbb", lw=0.8, zorder=0)
    ax.set_xlabel("3D template distance (cm)")
    ax.set_ylabel("Mean residual correlation (x/y avg)")
    ax.set_title("A. Spatial residual correlation\n(200/200 FFHQ converged, GLR edge_xxs)")
    ax.set_xlim(0, 10.5)
    ax.set_ylim(-0.18, 0.80)
    ax.legend(fontsize=7.5, frameon=False, loc="upper right")

    # Panel B: regional sigma_hat calibration ratio E[z^2] / E[z_null^2]
    ax = axes[1]
    reg = ex["bayes_full"]["per_region"]
    items = [
        ("tongue", "tongue\n(in-sample)", reg["tongue"]["ratio"]),
        ("upper_lip", "upper_lip\n(in-sample)", reg["upper_lip"]["ratio"]),
        ("lower_lip", "lower_lip\n(in-sample)", reg["lower_lip"]["ratio"]),
        ("hockey_mask", "hockey_mask\n(in-sample)", reg["hockey_mask"]["ratio"]),
        ("ears", "ears\n(in-sample)", reg["ears"]["ratio"]),
        ("teeth", "teeth\n(in-sample)", reg["teeth"]["ratio"]),
        ("ho50", "hockey_mask\n(50% held-out)", ex["bayes_holdout_50pct_hm"]["eval"]["ratio_vs_null"]),
        ("ho_nose", "nose\n(region held-out)", ex["bayes_holdout_nose"]["eval"]["ratio_vs_null"]),
        ("eyes", "eyes\n(in-sample)", reg["eyes"]["ratio"]),
    ]
    labels = [x[1] for x in items]
    vals = np.array([x[2] for x in items])
    colors = ["#2ca02c" if v < 0.5 else ("#d62728" if v > 1.1 else "#1f77b4") for v in vals]
    yp = np.arange(len(items))
    ax.barh(yp, vals, color=colors, alpha=0.88, height=0.68)
    ax.axvline(1.0, color="black", lw=1.2, ls="--", label="Calibrated (1.0x)")
    ax.set_xscale("log")
    ax.set_xlim(0.012, 4.0)
    ax.set_yticks(yp)
    ax.set_yticklabels(labels, fontsize=7.8)
    for y_i, v in zip(yp, vals):
        ax.text(v * 1.12, y_i, f"{v:.2f}x", va="center", fontsize=7.5)
    ax.set_xlabel("Variance ratio  E[z²] / E[z²_IID-null]  (log scale)")
    ax.set_title("B. Regional σ̂ calibration\n(<1: under-confident, >1: over-confident)")
    ax.legend(fontsize=7.5, frameon=False, loc="lower right")

    # Panel C: summary comparison of rmse, sig50, and SE length scale
    ax = axes[2]
    cats = ["In-sample\nhockey_mask", "50% held-out\nhockey_mask", "Region held-out\nnose", "In-sample\neyes"]
    rmse = [
        ex["bayes_full"]["per_region"]["hockey_mask"]["rmse"],
        ex["bayes_holdout_50pct_hm"]["eval"]["rmse_px"],
        ex["bayes_holdout_nose"]["eval"]["rmse_px"],
        ex["bayes_full"]["per_region"]["eyes"]["rmse"],
    ]
    sig50 = [
        ex["bayes_full"]["per_region"]["hockey_mask"]["sig50"],
        ex["bayes_holdout_50pct_hm"]["eval"]["sig50_px"],
        ex["bayes_holdout_nose"]["eval"]["sig50_px"],
        ex["bayes_full"]["per_region"]["eyes"]["sig50"],
    ]
    xp = np.arange(len(cats))
    w = 0.36
    b1 = ax.bar(xp - w / 2, rmse, width=w, color="#ff7f0e", label="Actual residual RMSE (px)")
    b2 = ax.bar(xp + w / 2, sig50, width=w, color="#1f77b4", label="GLR predicted median σ̂ (px)")
    for bars in (b1, b2):
        for bar in bars:
            h = bar.get_height()
            ax.text(bar.get_x() + bar.get_width() / 2, h + 0.03, f"{h:.2f}",
                    ha="center", va="bottom", fontsize=7.5)
    ax.set_xticks(xp)
    ax.set_xticklabels(cats, fontsize=7.8)
    ax.set_ylabel("Pixels (448×448 ROI)")
    ax.set_ylim(0, 1.80)
    ax.set_title("C. Predicted σ̂ vs actual residual RMSE\n(inverted calibration across regions)")
    ax.legend(fontsize=7.5, frameon=False, loc="upper right")

    dest = RESULTS / "real_residual_audit_v3.png"
    fig.savefig(dest, bbox_inches="tight")
    print(f"wrote {dest}")


if __name__ == "__main__":
    main()
