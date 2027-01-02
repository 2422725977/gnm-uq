#!/usr/bin/env python3
"""Generate 4 publication-grade multi-panel figures (183 mm double-column)
and tidy source-data CSVs from verified gnm-uq JSON artifacts.

Enforces:
- Python/Matplotlib exclusive rendering with editable SVG/PDF TrueType text
- >= 5.2 pt glyph floor using Unicode symbols (no shrunken mathtext scripts)
- Unified method color palette across all figures
- Zero truncated-baseline bars (diverging deviations anchored at nominal 0.90
  or dot-and-errorbar plots)
- Blocking render-time panel alignment gate (<= 1.5 pt tolerance)
"""
from __future__ import annotations

import csv
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from matplotlib.transforms import ScaledTranslation
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
RESULTS = ROOT / "results"
OUT_FIG = ROOT / "paper" / "figures"
OUT_SRC = ROOT / "paper" / "source_data"
OUT_FIG.mkdir(parents=True, exist_ok=True)
OUT_SRC.mkdir(parents=True, exist_ok=True)

SKILL_SCRIPTS = Path("/Users/xi/.agents/skills/nature-figure/scripts")
sys.path.insert(0, str(SKILL_SCRIPTS))
from audit_panel_alignment import require_matplotlib_panel_alignment

MM_TO_IN = 1.0 / 25.4
COL2_MM = 183.0

# ── Mandatory Nature-style publication rcParams (editable text, >= 5.2 pt floor) ──
mpl.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
    "svg.fonttype": "none",
    "pdf.fonttype": 42,
    "font.size": 6.8,
    "axes.titlesize": 7.2,
    "axes.labelsize": 6.8,
    "xtick.labelsize": 6.1,
    "ytick.labelsize": 6.1,
    "legend.fontsize": 5.8,
    "axes.spines.right": False,
    "axes.spines.top": False,
    "axes.linewidth": 0.7,
    "xtick.major.width": 0.65,
    "ytick.major.width": 0.65,
    "xtick.major.size": 2.6,
    "ytick.major.size": 2.6,
    "legend.frameon": False,
    "figure.facecolor": "white",
    "axes.facecolor": "white",
    "savefig.facecolor": "white",
})

# ── Unified restrained palette across all 4 figures ──────────────────────────
COLORS = {
    "gnm_style": "#A8A8A8",
    "temp_ml": "#808080",
    "naive": "#4D4D4D",
    "reg_diag_eb": "#42949E",
    "gls_eb_global": "#0F4D92",
    "gls_eb_reg": "#3775BA",
    "gls_indomain": "#6BA3D6",
    "sandwich": "#9A4D8E",
    "sandwich_eb": "#9A4D8E",
    "emp_lw": "#7B3F8C",
    "oracle": "#2E7D32",
    "alert": "#B64342",
    "bias_light": "#D98A89",
    "scale_col": "#E0A458",
    "shape_col": "#3775BA",
    "conv_col": "#B64342",
}

DISPLAY = {
    "gnm_style": "GNM-style",
    "temp_ml": "Temp-ML",
    "naive": "Naive",
    "reg_diag_eb": "RegDiag EB",
    "gls_eb_global": "GLS-EB (global)",
    "gls_eb_reg": "GLS-EB (reg)",
    "sandwich_eb": "Sandwich-EB",
    "gls_global_sand_emp_lw": "GLS + Emp-LW",
    "gls_global_sand_diag_s": "GLS + Diag-S",
    "oracle": "Oracle",
}

MEAS_LABELS = {
    "outer_eye_dist": "Outer eye",
    "inner_eye_dist": "Inner eye",
    "mouth_width": "Mouth width",
    "nose_height": "Nose height",
    "eye_mouth_L": "Eye–mouth L",
    "eye_mouth_R": "Eye–mouth R",
}


def load_json(name: str) -> dict:
    return json.loads((RESULTS / name).read_text(encoding="utf-8"))


def write_csv(name: str, fieldnames: list[str], rows: list[dict]) -> None:
    p = OUT_SRC / name
    with p.open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=fieldnames)
        w.writeheader()
        w.writerows(rows)


def add_panel_label(ax, label: str, x_pt: float = -30.0, y_pt: float = 16.0) -> None:
    offset = ScaledTranslation(x_pt / 72.0, y_pt / 72.0, ax.figure.dpi_scale_trans)
    ax.text(
        0.0, 1.0, label,
        transform=ax.transAxes + offset,
        fontsize=8.0, fontweight="bold", color="#1A1A1A",
        ha="left", va="bottom",
    )


def save_and_align(fig, stem: str) -> dict:
    base = OUT_FIG / stem
    fig.canvas.draw()
    report = require_matplotlib_panel_alignment(
        fig,
        json_out=str(base) + ".alignment.json",
        overlay_svg=str(base) + ".alignment.svg",
        tolerance_pt=1.5,
        gutter_tolerance_pt=1.5,
        require_panel_labels=True,
        strict=True,
    )
    fig.savefig(str(base) + ".svg")
    fig.savefig(str(base) + ".pdf")
    fig.savefig(str(base) + ".png", dpi=300)
    plt.close(fig)
    return report


# ══════════════════════════════════════════════════════════════════════════════
# FIGURE 1: Spatial Error Correlation Anatomy & Misspecification Cancellation
# ══════════════════════════════════════════════════════════════════════════════
def make_fig1() -> None:
    rv = load_json("real_audit_vit_large.json")
    nd = load_json("now_diag_and_ebfix.json")
    es = load_json("esrc_3d_audit_summary.json")
    sv = load_json("stress_v2.json")

    fig = plt.figure(figsize=(COL2_MM * MM_TO_IN, 134.0 * MM_TO_IN))
    gs = GridSpec(
        2, 2, figure=fig,
        left=0.088, right=0.972, bottom=0.088, top=0.895,
        wspace=0.28, hspace=0.50,
    )
    ax_a = fig.add_subplot(gs[0, 0])
    ax_b = fig.add_subplot(gs[0, 1])
    ax_c = fig.add_subplot(gs[1, 0])
    ax_d = fig.add_subplot(gs[1, 1])

    # ── Panel a: FFHQ vit_large real spatial correlation ──
    ho50 = rv["v3_ffhq"]["bayes_holdout_50pct_hm"]
    hon = rv["v3_ffhq"]["bayes_holdout_nose"]
    d_cm = np.asarray(ho50["centers_cm"], dtype=float)
    p_ho50 = np.asarray(ho50["pearson"], dtype=float)
    n_ho50 = np.asarray(ho50["iid_null_p"], dtype=float)
    p_hon = np.asarray(hon["pearson"], dtype=float)
    n_hon = np.asarray(hon["iid_null_p"], dtype=float)
    m_hon = np.isfinite(p_hon) & np.isfinite(n_hon)  # 2 empty far bins (7, 10 cm) omitted

    ax_a.axhline(0.0, color="#B0B0B0", lw=0.6, ls=":")
    ax_a.plot(d_cm[m_hon], p_hon[m_hon], color=COLORS["gls_eb_global"], lw=1.6, marker="s",
              ms=3.5, label="Nose holdout (ρ = 0.64, ℓ = 2.02 cm)")
    ax_a.plot(d_cm, p_ho50, color=COLORS["reg_diag_eb"], lw=1.5, marker="o",
              ms=3.5, label="Random 50% holdout (ρ = 0.53, ℓ = 0.70 cm)")
    ax_a.plot(d_cm[m_hon], n_hon[m_hon], color="#909090", lw=1.0, ls="--",
              label="IID null (nose holdout)")
    ax_a.plot(d_cm, n_ho50, color="#B8B8B8", lw=0.9, ls=":",
              label="IID null (50% holdout)")

    ax_a.set_xlim(0.0, 10.4)
    ax_a.set_ylim(-0.08, 0.85)
    ax_a.set_xticks([0, 2, 4, 6, 8, 10])
    ax_a.set_yticks([0.0, 0.2, 0.4, 0.6, 0.8])
    ax_a.set_xlabel("Canonical 3D distance (cm)")
    ax_a.set_ylabel("Residual Pearson correlation")
    ax_a.legend(loc="upper right", fontsize=5.5, handlelength=1.5, labelspacing=0.30)
    add_panel_label(ax_a, "a", x_pt=-28, y_pt=10)

    write_csv(
        "fig1a_ffhq_spatial_corr.csv",
        ["distance_cm", "ho50_pearson", "ho50_iid_null", "nose_ho_pearson", "nose_ho_iid_null"],
        [{
            "distance_cm": d_cm[i],
            "ho50_pearson": p_ho50[i],
            "ho50_iid_null": n_ho50[i],
            "nose_ho_pearson": p_hon[i] if np.isfinite(p_hon[i]) else "",
            "nose_ho_iid_null": n_hon[i] if np.isfinite(n_hon[i]) else "",
        } for i in range(len(d_cm))],
    )

    # ── Panel b: Cross-cohort unlabeled EB parameter consistency (ell vs rho) ──
    ff_g = rv["ffhq_eb"]["eb_global"]
    ff_r = rv["ffhq_eb"]["eb_reg"]
    nw_g = nd["part_b"]["multistart"]["eb_global_refit"]
    nw_r_bad = nd["part_b"]["multistart"]["eb_reg_starts"]["from_reg_diag"]
    nw_r_best = nd["part_b"]["multistart"]["best_eb_reg"]
    es_g = es["esrc_in_domain_eb"]["eb_global"]
    es_r = es["esrc_in_domain_eb"]["eb_reg"]

    basin_rect = mpl.patches.Rectangle((4.82, 0.92), 1.68, 0.125, facecolor="#EAF1F8",
                                       edgecolor="#9AB8D8", lw=0.6, zorder=0)
    ax_b.add_patch(basin_rect)
    ax_b.text(5.66, 0.89, "Global EB basin\nρ = 0.987–0.992\nℓ = 5.13–6.22 cm",
              fontsize=5.3, color=COLORS["gls_eb_global"], va="top", ha="center")

    pts_b = [
        ("FFHQ", "global", ff_g["ell_cm"], ff_g["rho"], COLORS["gls_eb_global"], "o"),
        ("FFHQ", "reg", ff_r["ell_cm"], ff_r["rho"], COLORS["gls_eb_global"], "^"),
        ("NoW", "global", nw_g["ell_cm"], nw_g["rho"], COLORS["reg_diag_eb"], "o"),
        ("NoW", "reg_ms", nw_r_best["ell_cm"], nw_r_best["rho"], COLORS["reg_diag_eb"], "^"),
        ("ESRC", "global", es_g["ell_cm"], es_g["rho"], COLORS["sandwich"], "o"),
        ("ESRC", "reg_ms", es_r["ell_cm"], es_r["rho"], COLORS["sandwich"], "^"),
        ("NoW", "reg_local_min", nw_r_bad["ell_cm"], nw_r_bad["rho"], COLORS["alert"], "X"),
    ]
    for cohort, kind, ell, rho, col, mk in pts_b:
        ms = 6.2 if kind == "reg_local_min" else 5.0
        ax_b.scatter([ell], [rho], color=col, marker=mk, s=ms**2,
                     edgecolors="white" if kind != "reg_local_min" else "#5E1C1B",
                     linewidths=0.45, zorder=3)

    ax_b.annotate(
        "", xy=(4.78, 0.96), xytext=(0.56, 0.055),
        arrowprops=dict(arrowstyle="->", color=COLORS["alert"], lw=0.85, ls="--",
                        connectionstyle="arc3,rad=-0.16"),
        zorder=2,
    )
    ax_b.text(0.32, 0.59, "NoW single-start\nlocal min\n(ρ = 0.003, ℓ = 0.31 cm)",
              fontsize=5.2, color=COLORS["alert"], ha="left", va="bottom")
    ax_b.text(2.85, 0.34, "Multi-start fix\nΔNLL = −25,255", fontsize=5.2,
              color=COLORS["alert"], ha="left", va="center")

    leg_b = [
        Line2D([0], [0], marker="o", color="none", markerfacecolor=COLORS["gls_eb_global"], ms=4.5, label="FFHQ (n = 35)"),
        Line2D([0], [0], marker="o", color="none", markerfacecolor=COLORS["reg_diag_eb"], ms=4.5, label="NoW (n = 35)"),
        Line2D([0], [0], marker="o", color="none", markerfacecolor=COLORS["sandwich"], ms=4.5, label="ESRC (n = 50)"),
        Line2D([0], [0], marker="o", color="none", markerfacecolor="#606060", ms=4.1, label="Global EB (3 par.)"),
        Line2D([0], [0], marker="^", color="none", markerfacecolor="#606060", ms=4.6, label="Region EB (9 par.)"),
    ]
    ax_b.set_xlim(0.0, 6.8)
    ax_b.set_ylim(-0.07, 1.10)
    ax_b.set_xticks([0, 1, 2, 3, 4, 5, 6])
    ax_b.set_yticks([0.0, 0.2, 0.4, 0.6, 0.8, 1.0])
    ax_b.set_xlabel("EB spatial length scale ℓ (cm)")
    ax_b.set_ylabel("EB correlation weight ρ")
    ax_b.legend(handles=leg_b, loc="lower right", fontsize=5.3, handletextpad=0.35, labelspacing=0.25)
    add_panel_label(ax_b, "b", x_pt=-28, y_pt=10)

    write_csv("fig1b_eb_cross_cohort.csv",
              ["cohort", "model", "ell_cm", "rho"],
              [{"cohort": c, "model": k, "ell_cm": e, "rho": r} for c, k, e, r, _, _ in pts_b])

    # ── Panel c: Stress test v2 (dot + ±1 SD errorbar, zero truncation) ──
    regimes = ["R1_short_range_t5", "R2_occlusion_patch", "R3_prior_shift_bias"]
    reg_labels = ["R1: Short-range\n+ Student-t(5)", "R2: Local occlusion\n+ region shift", "R3: Heavy-tail prior\n+ 2D offset"]
    m_keys_c = ["naive", "reg_diag_eb", "gls_eb_reg", "oracle"]
    m_marks = ["o", "s", "^", "D"]
    x_c = np.arange(len(regimes))
    offsets_c = [-0.24, -0.08, 0.08, 0.24]

    ax_c.axhline(0.90, color="#444444", lw=0.75, ls="--", zorder=1)
    ax_c.text(2.42, 0.908, "Nominal 0.90", fontsize=5.3, color="#333333", ha="right", va="bottom")

    rows_c = []
    for mk, mkr, off in zip(m_keys_c, m_marks, offsets_c):
        means = np.array([sv["regimes"][rg]["summary"]["methods"][mk]["raw"]["cov90_outer_mean"]["mean"] for rg in regimes])
        sds = np.array([sv["regimes"][rg]["summary"]["methods"][mk]["raw"]["cov90_outer_mean"]["sd"] for rg in regimes])
        ax_c.errorbar(
            x_c + off, means, yerr=sds, fmt=mkr, color=COLORS[mk],
            ms=4.8, mec="#1E1E1E", mew=0.4, elinewidth=1.05, capsize=2.0, capthick=0.9,
            label=DISPLAY[mk], zorder=3,
        )
        for rg, mn, sd in zip(regimes, means, sds):
            rows_c.append({"regime": rg, "method": mk, "raw_cov90_mean": mn, "raw_cov90_sd": sd})

    # Highlight RegDiag EB collapse explicitly without crossing markers
    ax_c.annotate("Collapse when\nρ = 0 only", xy=(0.0 - 0.08, 0.785), xytext=(0.45, 0.730),
                  fontsize=5.2, color=COLORS["reg_diag_eb"], ha="center", va="center",
                  arrowprops=dict(arrowstyle="->", lw=0.7, color=COLORS["reg_diag_eb"]))

    ax_c.set_xlim(-0.5, 2.5)
    ax_c.set_ylim(0.69, 0.96)
    ax_c.set_yticks([0.70, 0.75, 0.80, 0.85, 0.90, 0.95])
    ax_c.set_xticks(x_c)
    ax_c.set_xticklabels(reg_labels, fontsize=5.7)
    ax_c.set_ylabel("Uncalibrated 90% coverage\n(mean ± 1 SD, 3 seeds)")
    ax_c.legend(loc="lower center", bbox_to_anchor=(0.5, 1.01), ncol=4,
                fontsize=5.3, columnspacing=0.65, handletextpad=0.25)
    add_panel_label(ax_c, "c", x_pt=-28, y_pt=18)
    write_csv("fig1c_stress_v2_cancellation.csv",
              ["regime", "method", "raw_cov90_mean", "raw_cov90_sd"], rows_c)

    # ── Panel d: GNM Prior Dominance Index (open vs closed mouth, R1) ──
    pdi_keys = [
        ("eyes", "Eyes\n(verts)"),
        ("hockey_mask", "Mask\n(verts)"),
        ("tongue", "Tongue\n(verts)"),
        ("teeth", "Teeth\n(verts)"),
        ("params_head_0_169", "Head\n(0–169)"),
        ("params_eyes_170_172", "Eyes\n(170–172)"),
        ("params_teeth_173_252", "Teeth\n(173–252)"),
    ]
    r1_gls = sv["regimes"]["R1_short_range_t5"]["summary"]["methods"]["gls_eb_reg"]
    open_m = [r1_gls["pdi_open"][k]["mean"] for k, _ in pdi_keys]
    open_sd = [r1_gls["pdi_open"][k]["sd"] for k, _ in pdi_keys]
    clos_m = [r1_gls["pdi_closed"][k]["mean"] for k, _ in pdi_keys]
    clos_sd = [r1_gls["pdi_closed"][k]["sd"] for k, _ in pdi_keys]

    x_d = np.arange(len(pdi_keys))
    bd = 0.36
    ax_d.axvline(3.5, color="#B0B0B0", lw=0.7, ls=":")
    ax_d.bar(x_d - bd / 2, open_m, width=bd * 0.92, color=COLORS["gls_eb_reg"],
             edgecolor="#222222", linewidth=0.35, label="Open mouth",
             yerr=open_sd, error_kw={"elinewidth": 0.6, "capsize": 1.4, "capthick": 0.6, "ecolor": "#222222"})
    ax_d.bar(x_d + bd / 2, clos_m, width=bd * 0.92, color=COLORS["gls_eb_global"],
             edgecolor="#222222", linewidth=0.35, label="Closed mouth",
             yerr=clos_sd, error_kw={"elinewidth": 0.6, "capsize": 1.4, "capthick": 0.6, "ecolor": "#222222"})

    ax_d.text(1.5, 1.07, "Vertex space", ha="center", va="bottom", fontsize=5.5, color="#505050")
    ax_d.text(5.0, 1.07, "ID parameter subspace", ha="center", va="bottom", fontsize=5.5, color="#505050")
    ax_d.text(6 - bd / 2, open_m[-1] + open_sd[-1] + 0.03, "0.78", ha="center", va="bottom",
              fontsize=5.3, color=COLORS["gls_eb_reg"])
    ax_d.text(6 + bd / 2, clos_m[-1] + clos_sd[-1] + 0.03, "1.00", ha="center", va="bottom",
              fontsize=5.3, color=COLORS["gls_eb_global"])

    ax_d.set_ylim(0.0, 1.18)
    ax_d.set_yticks([0.0, 0.2, 0.4, 0.6, 0.8, 1.0])
    ax_d.set_xticks(x_d)
    ax_d.set_xticklabels([lbl for _, lbl in pdi_keys], fontsize=5.4)
    ax_d.set_ylabel("Prior dominance index (PDI)")
    ax_d.legend(loc="lower center", bbox_to_anchor=(0.5, 1.01), ncol=2,
                fontsize=5.5, handlelength=1.1, columnspacing=1.2)
    add_panel_label(ax_d, "d", x_pt=-28, y_pt=18)

    write_csv(
        "fig1d_pdi_open_closed.csv",
        ["group", "pdi_open_mean", "pdi_open_sd", "pdi_closed_mean", "pdi_closed_sd"],
        [{"group": k, "pdi_open_mean": om, "pdi_open_sd": osd, "pdi_closed_mean": cm, "pdi_closed_sd": csd}
         for (k, _), om, osd, cm, csd in zip(pdi_keys, open_m, open_sd, clos_m, clos_sd)],
    )

    save_and_align(fig, "fig1_correlation_anatomy")


# ══════════════════════════════════════════════════════════════════════════════
# FIGURE 2: Dual-Cohort 3D Accuracy & Three-Way Bias Decomposition
# ══════════════════════════════════════════════════════════════════════════════
def make_fig2() -> None:
    nw = load_json("now_3d_audit_summary.json")
    nd = load_json("now_diag_and_ebfix.json")
    es = load_json("esrc_3d_audit_summary.json")

    fig = plt.figure(figsize=(COL2_MM * MM_TO_IN, 138.0 * MM_TO_IN))
    gs = GridSpec(
        2, 2, figure=fig,
        left=0.108, right=0.972, bottom=0.102, top=0.880,
        wspace=0.31, hspace=0.52,
    )
    ax_a = fig.add_subplot(gs[0, 0])
    ax_b = fig.add_subplot(gs[0, 1])
    ax_c = fig.add_subplot(gs[1, 0])
    ax_d = fig.add_subplot(gs[1, 1])

    m_order = ["gnm_style", "temp_ml", "naive", "reg_diag_eb", "gls_eb_reg", "gls_eb_global"]
    y_pos = np.arange(len(m_order))

    # ── Panel a: Metrical S2M mean & median (NoW vs ESRC) ──
    rows_a = []
    for i, mk in enumerate(m_order):
        nw_tb = nw["methods"][mk]["track_b"]["metrical"]
        es_tb = es["methods"][mk]["track_b"]["metrical"]
        ax_a.plot([nw_tb["median_mm"], nw_tb["mean_mm"]], [i + 0.16, i + 0.16],
                  color=COLORS["gls_eb_global"], lw=1.4, solid_capstyle="round")
        ax_a.scatter([nw_tb["median_mm"]], [i + 0.16], color=COLORS["gls_eb_global"], s=19, zorder=3, marker="o")
        ax_a.scatter([nw_tb["mean_mm"]], [i + 0.16], facecolors="white", edgecolors=COLORS["gls_eb_global"],
                     lw=0.9, s=21, zorder=3, marker="o")

        ax_a.plot([es_tb["median_mm"], es_tb["mean_mm"]], [i - 0.16, i - 0.16],
                  color=COLORS["reg_diag_eb"], lw=1.4, solid_capstyle="round")
        ax_a.scatter([es_tb["median_mm"]], [i - 0.16], color=COLORS["reg_diag_eb"], s=19, zorder=3, marker="s")
        ax_a.scatter([es_tb["mean_mm"]], [i - 0.16], facecolors="white", edgecolors=COLORS["reg_diag_eb"],
                     lw=0.9, s=21, zorder=3, marker="s")

        rows_a.append({
            "method": mk,
            "now_s2m_med_mm": nw_tb["median_mm"], "now_s2m_mean_mm": nw_tb["mean_mm"],
            "esrc_s2m_med_mm": es_tb["median_mm"], "esrc_s2m_mean_mm": es_tb["mean_mm"],
        })

    ax_a.set_yticks(y_pos)
    ax_a.set_yticklabels([DISPLAY[m] for m in m_order], fontsize=5.9)
    ax_a.set_xlim(0.95, 2.42)
    ax_a.set_xticks([1.0, 1.4, 1.8, 2.2])
    ax_a.set_xlabel("Metrical scan-to-mesh error (mm)")
    leg_a = [
        Line2D([0], [0], color=COLORS["gls_eb_global"], marker="o", ms=3.5, lw=1.1, label="NoW (N = 20)"),
        Line2D([0], [0], color=COLORS["reg_diag_eb"], marker="s", ms=3.5, lw=1.1, label="ESRC (N = 133)"),
        Line2D([0], [0], color="#444444", marker="o", ms=3.4, lw=0, label="Filled = median"),
        Line2D([0], [0], color="#444444", marker="o", mfc="white", ms=3.6, lw=0, label="Open = mean"),
    ]
    ax_a.legend(handles=leg_a, loc="lower center", bbox_to_anchor=(0.5, 1.02),
                ncol=2, fontsize=5.3, labelspacing=0.25, columnspacing=1.0, handletextpad=0.35)
    add_panel_label(ax_a, "a", x_pt=-48, y_pt=26)
    write_csv("fig2a_metrical_s2m.csv",
              ["method", "now_s2m_med_mm", "now_s2m_mean_mm", "esrc_s2m_med_mm", "esrc_s2m_mean_mm"], rows_a)

    # ── Panel b: 6-distance MSE = Bias² + Within-subject variance ──
    rows_b = []
    bh = 0.34
    for i, mk in enumerate(m_order):
        nw_bv = nw["methods"][mk]["track_a"]["bias_variance"]
        es_bv = es["methods"][mk]["track_a"]["bias_variance"]
        nw_tot = nw_bv["mean_bias2_mm2"] + nw_bv["mean_within_var_mm2"]
        es_tot = es_bv["mean_bias2_mm2"] + es_bv["mean_within_var_mm2"]
        ax_b.barh(i + bh / 2 + 0.02, nw_bv["mean_bias2_mm2"], height=bh, color=COLORS["alert"],
                  edgecolor="white", lw=0.3)
        ax_b.barh(i + bh / 2 + 0.02, nw_bv["mean_within_var_mm2"], left=nw_bv["mean_bias2_mm2"],
                  height=bh, color=COLORS["gls_eb_global"], edgecolor="white", lw=0.3)

        ax_b.barh(i - bh / 2 - 0.02, es_bv["mean_bias2_mm2"], height=bh, color=COLORS["bias_light"],
                  edgecolor="white", lw=0.3)
        ax_b.barh(i - bh / 2 - 0.02, es_bv["mean_within_var_mm2"], left=es_bv["mean_bias2_mm2"],
                  height=bh, color=COLORS["reg_diag_eb"], edgecolor="white", lw=0.3)

        if mk in ("gls_eb_global", "gnm_style"):
            ax_b.text(nw_tot + 0.55, i + bh / 2 + 0.02, f"{nw_bv['bias_share']*100:.0f}%",
                      fontsize=5.2, va="center", ha="left", color=COLORS["alert"])
            ax_b.text(es_tot + 0.55, i - bh / 2 - 0.02, f"{es_bv['bias_share']*100:.0f}%",
                      fontsize=5.2, va="center", ha="left", color="#8A3D3C")

        rows_b.append({
            "method": mk,
            "now_bias2": nw_bv["mean_bias2_mm2"], "now_var": nw_bv["mean_within_var_mm2"],
            "now_bias_share": nw_bv["bias_share"],
            "esrc_bias2": es_bv["mean_bias2_mm2"], "esrc_var": es_bv["mean_within_var_mm2"],
            "esrc_bias_share": es_bv["bias_share"],
        })

    ax_b.set_yticks(y_pos)
    ax_b.set_yticklabels([DISPLAY[m] for m in m_order], fontsize=5.9)
    ax_b.set_xlim(0.0, 32.8)
    ax_b.set_xticks([0, 10, 20, 30])
    ax_b.set_xlabel("Mean 6-distance MSE (mm²)")
    leg_b = [
        Patch(facecolor=COLORS["alert"], label="NoW bias²"),
        Patch(facecolor=COLORS["gls_eb_global"], label="NoW within var."),
        Patch(facecolor=COLORS["bias_light"], label="ESRC bias²"),
        Patch(facecolor=COLORS["reg_diag_eb"], label="ESRC within var."),
    ]
    ax_b.legend(handles=leg_b, loc="lower center", bbox_to_anchor=(0.5, 1.02),
                ncol=2, fontsize=5.3, labelspacing=0.25, columnspacing=0.9, handlelength=1.1)
    add_panel_label(ax_b, "b", x_pt=-48, y_pt=26)
    write_csv("fig2b_mse_decomp.csv",
              ["method", "now_bias2", "now_var", "now_bias_share", "esrc_bias2", "esrc_var", "esrc_bias_share"], rows_b)

    # ── Panel c: 3-way additive signed bias decomposition (GLS-EB global) ──
    meas_keys = ["outer_eye_dist", "inner_eye_dist", "mouth_width", "nose_height", "eye_mouth_L", "eye_mouth_R"]
    nw_dec = nd["part_a"]["methods"]["gls_eb_global"]["decomp_vs_oracle_reg"]["per_measurement"]
    es_dec = es["bias_decomposition"]["methods"]["gls_eb_global"]["per_measurement"]

    x_c = np.arange(len(meas_keys))
    wc = 0.34
    ax_c.axhline(0.0, color="#666666", lw=0.65)
    rows_c = []
    for i, mk in enumerate(meas_keys):
        for cohort, src, off, kmap in [
            ("NoW", nw_dec[mk], -wc / 2 - 0.02, ("scale_bias_mm", "shape_glr_bias_mm", "convention_gap_mm", "total_bias_mm")),
            ("ESRC", es_dec[mk], +wc / 2 + 0.02, ("scale_mm", "shape_glr_mm", "convention_mm", "total_mm")),
        ]:
            sc, sh, cv, tot = src[kmap[0]], src[kmap[1]], src[kmap[2]], src[kmap[3]]
            pos_base, neg_base = 0.0, 0.0
            for val, col in [(cv, COLORS["conv_col"]), (sh, COLORS["shape_col"]), (sc, COLORS["scale_col"])]:
                if val >= 0:
                    ax_c.bar(i + off, val, width=wc, bottom=pos_base, color=col,
                             edgecolor="white", lw=0.25, zorder=2,
                             alpha=1.0 if cohort == "NoW" else 0.72)
                    pos_base += val
                else:
                    ax_c.bar(i + off, val, width=wc, bottom=neg_base, color=col,
                             edgecolor="white", lw=0.25, zorder=2,
                             alpha=1.0 if cohort == "NoW" else 0.72)
                    neg_base += val
            ax_c.scatter([i + off], [tot], marker="D", s=11, color="#1A1A1A",
                         edgecolors="white", lw=0.3, zorder=4)
            rows_c.append({
                "measurement": mk, "cohort": cohort,
                "scale_mm": sc, "shape_glr_mm": sh, "convention_mm": cv, "total_mm": tot,
            })

    ax_c.text(2 + wc / 2 + 0.02, 7.25, "+6.23\nFLAME", ha="center", va="bottom",
              fontsize=5.2, color=COLORS["conv_col"])
    ax_c.text(0.05, -5.85, "−3.50 / −3.51", ha="center", va="top", fontsize=5.1, color=COLORS["conv_col"])
    ax_c.set_ylim(-7.1, 9.6)
    ax_c.set_yticks([-6, -3, 0, 3, 6, 9])
    ax_c.set_xticks(x_c)
    ax_c.set_xticklabels([MEAS_LABELS[m] for m in meas_keys], fontsize=5.3, rotation=28,
                         ha="right", rotation_mode="anchor")
    ax_c.set_ylabel("Signed bias (mm)\nLeft = NoW, Right = ESRC")
    leg_c = [
        Patch(facecolor=COLORS["conv_col"], label="Convention gap"),
        Patch(facecolor=COLORS["shape_col"], label="Shape/GLR bias"),
        Patch(facecolor=COLORS["scale_col"], label="Scale bias"),
        Line2D([0], [0], marker="D", color="none", markerfacecolor="#1A1A1A", ms=3.5, label="Total bias"),
    ]
    ax_c.legend(handles=leg_c, loc="lower center", bbox_to_anchor=(0.5, 1.02),
                ncol=2, fontsize=5.3, columnspacing=0.9, handlelength=1.0, labelspacing=0.25)
    add_panel_label(ax_c, "c", x_pt=-48, y_pt=26)
    write_csv("fig2c_bias_decomp_3way.csv",
              ["measurement", "cohort", "scale_mm", "shape_glr_mm", "convention_mm", "total_mm"], rows_c)

    # ── Panel d: RMSE before vs after convention alignment (oracle_reg25) ──
    m_d = ["gnm_style", "naive", "reg_diag_eb", "gls_eb_global", "gls_eb_reg"]
    x_d = np.arange(len(m_d))
    wd = 0.19
    rows_d = []
    configs_d = [
        ("NoW raw", "#8CB3DC", lambda m: nw["methods"][m]["track_a"]["overall"]["rmse_mm"], True),
        ("NoW aligned", COLORS["gls_eb_global"], lambda m: nd["part_a"]["methods"][m]["eval_vs_oracle_reg"]["overall"]["rmse_mm"], False),
        ("ESRC raw", "#99D0D6", lambda m: es["methods"][m]["track_a"]["overall"]["rmse_mm"], True),
        ("ESRC aligned", COLORS["reg_diag_eb"], lambda m: es["bias_decomposition"]["methods"][m]["vs_oracle_rmse_mm"], False),
    ]
    for j, (lbl, col, fn, is_raw) in enumerate(configs_d):
        vals = [fn(m) for m in m_d]
        ax_d.bar(x_d + (j - 1.5) * wd, vals, width=wd * 0.9, color=col,
                 edgecolor="#222222", lw=0.35, label=lbl)
        for m, v in zip(m_d, vals):
            rows_d.append({"method": m, "series": lbl, "rmse_mm": v})

    ax_d.annotate("2.14", xy=(4 + 1.5 * wd, 2.20), xytext=(4 + 1.55 * wd, 4.55),
                  ha="center", va="bottom", fontsize=5.2, color=COLORS["reg_diag_eb"],
                  fontweight="bold", arrowprops=dict(arrowstyle="->", lw=0.6, color=COLORS["reg_diag_eb"]))
    ax_d.set_xlim(-0.5, 4.62)
    ax_d.set_ylim(0.0, 6.2)
    ax_d.set_yticks([0, 1, 2, 3, 4, 5, 6])
    ax_d.set_xticks(x_d)
    ax_d.set_xticklabels([DISPLAY[m].replace(" (", "\n(") for m in m_d], fontsize=5.5)
    ax_d.set_ylabel("Mean 6-distance RMSE (mm)")
    ax_d.legend(loc="lower center", bbox_to_anchor=(0.5, 1.02),
                ncol=2, fontsize=5.3, columnspacing=0.9, handlelength=1.3, labelspacing=0.25)
    add_panel_label(ax_d, "d", x_pt=-48, y_pt=26)
    write_csv("fig2d_raw_vs_aligned_rmse.csv", ["method", "series", "rmse_mm"], rows_d)

    save_and_align(fig, "fig2_3d_accuracy_bias")


# ══════════════════════════════════════════════════════════════════════════════
# FIGURE 3: Parametric Covariance Failure vs Zero-Leakage LOSO Conformal
# ══════════════════════════════════════════════════════════════════════════════
def make_fig3() -> None:
    nw = load_json("now_3d_audit_summary.json")
    nc = load_json("now_conformal_and_glssand.json")
    es = load_json("esrc_3d_audit_summary.json")

    fig = plt.figure(figsize=(COL2_MM * MM_TO_IN, 138.0 * MM_TO_IN))
    gs = GridSpec(
        2, 2, figure=fig,
        left=0.105, right=0.972, bottom=0.095, top=0.892,
        wspace=0.29, hspace=0.52,
    )
    ax_a = fig.add_subplot(gs[0, 0])
    ax_b = fig.add_subplot(gs[0, 1])
    ax_c = fig.add_subplot(gs[1, 0])
    ax_d = fig.add_subplot(gs[1, 1])

    # ── Panel a: Raw90 coverage vs NLL ──
    ax_a.axhline(0.90, color="#333333", lw=0.75, ls="--", zorder=1)
    ax_a.text(28.7, 0.918, "Nominal 0.90", fontsize=5.2, color="#333333", ha="right")

    p2 = nc["part_2_gls_sandwich"]["methods"]
    pts_a = [
        ("Naive", nw["methods"]["naive"]["track_a"]["overall"]["nll"],
         nw["methods"]["naive"]["track_a"]["overall"]["raw_cov90"], "NoW", "raw", COLORS["naive"], "o", False),
        ("GLS-EB (global)", p2["gls_eb_global"]["raw_gt"]["overall"]["nll"],
         p2["gls_eb_global"]["raw_gt"]["overall"]["raw_cov90"], "NoW", "raw", COLORS["gls_eb_global"], "o", False),
        ("Sandwich-EB", nw["methods"]["sandwich_eb"]["track_a"]["overall"]["nll"],
         nw["methods"]["sandwich_eb"]["track_a"]["overall"]["raw_cov90"], "NoW", "raw", COLORS["sandwich"], "o", False),
        ("GLS + Emp-LW", p2["gls_global_sand_emp_lw"]["raw_gt"]["overall"]["nll"],
         p2["gls_global_sand_emp_lw"]["raw_gt"]["overall"]["raw_cov90"], "NoW", "raw", COLORS["emp_lw"], "D", False),
        ("GLS + Diag-S", p2["gls_global_sand_diag_s"]["raw_gt"]["overall"]["nll"],
         p2["gls_global_sand_diag_s"]["raw_gt"]["overall"]["raw_cov90"], "NoW", "raw", COLORS["alert"], "^", True),
        ("GLS-EB (global)", p2["gls_eb_global"]["raw_oracle_reg25"]["overall"]["nll"],
         p2["gls_eb_global"]["raw_oracle_reg25"]["overall"]["raw_cov90"], "NoW", "aligned", COLORS["gls_eb_global"], "s", False),
        ("GLS + Emp-LW", p2["gls_global_sand_emp_lw"]["raw_oracle_reg25"]["overall"]["nll"],
         p2["gls_global_sand_emp_lw"]["raw_oracle_reg25"]["overall"]["raw_cov90"], "NoW", "aligned", COLORS["emp_lw"], "s", False),
        ("GLS + Diag-S", p2["gls_global_sand_diag_s"]["raw_oracle_reg25"]["overall"]["nll"],
         p2["gls_global_sand_diag_s"]["raw_oracle_reg25"]["overall"]["raw_cov90"], "NoW", "aligned", COLORS["alert"], "^", False),
        ("Naive", es["methods"]["naive"]["track_a"]["overall"]["nll"],
         es["methods"]["naive"]["track_a"]["overall"]["raw_cov90"], "ESRC", "raw", COLORS["naive"], "v", True),
        ("GLS-EB (global)", es["methods"]["gls_eb_global"]["track_a"]["overall"]["nll"],
         es["methods"]["gls_eb_global"]["track_a"]["overall"]["raw_cov90"], "ESRC", "raw", COLORS["gls_eb_global"], "v", True),
        ("GLS + Emp-LW", es["methods"]["gls_global_sand_emp_lw"]["track_a"]["overall"]["nll"],
         es["methods"]["gls_global_sand_emp_lw"]["track_a"]["overall"]["raw_cov90"], "ESRC", "raw", COLORS["emp_lw"], "v", True),
    ]
    for lbl, nll, cov, cohort, tgt, col, mk, hol in pts_a:
        ax_a.scatter([nll], [cov], s=30, marker=mk,
                     facecolors="white" if hol else col, edgecolors=col, linewidths=0.95, zorder=3)

    ax_a.text(3.8, 0.992, "Diag-S aligned\n(0.98, over-cov.)", fontsize=5.1, color=COLORS["alert"], va="center", ha="left")
    ax_a.text(4.0, 0.855, "Diag-S raw (0.88,\n6.1× nugget artifact)", fontsize=5.1, color=COLORS["alert"], va="top", ha="left")
    ax_a.text(3.6, 0.725, "Emp-LW aligned", fontsize=5.1, color=COLORS["emp_lw"], va="center", ha="left")
    ax_a.text(6.6, 0.485, "Emp-LW raw\n(NoW/ESRC)", fontsize=5.1, color=COLORS["emp_lw"], va="center", ha="left")
    ax_a.text(9.0, 0.375, "GLS-EB aligned", fontsize=5.1, color=COLORS["gls_eb_global"], va="center", ha="left")
    ax_a.text(12.6, 0.258, "Naive", fontsize=5.1, color=COLORS["naive"], va="center", ha="left")
    ax_a.text(22.9, 0.265, "GLS-EB raw", fontsize=5.1, color=COLORS["gls_eb_global"], va="bottom", ha="center")

    ax_a.set_xlim(1.0, 29.5)
    ax_a.set_ylim(0.10, 1.07)
    ax_a.set_xticks([5, 10, 15, 20, 25])
    ax_a.set_yticks([0.2, 0.4, 0.6, 0.8, 1.0])
    ax_a.set_xlabel("Gaussian NLL (lower is better)")
    ax_a.set_ylabel("Uncalibrated 90% coverage")
    leg_a = [
        Line2D([0], [0], marker="o", color="none", mfc="#505050", mec="#505050", ms=4.0, label="NoW raw"),
        Line2D([0], [0], marker="s", color="none", mfc="#505050", mec="#505050", ms=4.0, label="NoW aligned"),
        Line2D([0], [0], marker="v", color="none", mfc="white", mec="#505050", ms=4.3, label="ESRC raw"),
    ]
    ax_a.legend(handles=leg_a, loc="lower center", bbox_to_anchor=(0.5, 1.02),
                ncol=3, fontsize=5.3, columnspacing=0.9, handletextpad=0.3)
    add_panel_label(ax_a, "a", x_pt=-48, y_pt=18)
    write_csv("fig3a_raw_cov_vs_nll.csv",
              ["method", "cohort", "target", "nll", "raw_cov90"],
              [{"method": l, "cohort": c, "target": t, "nll": n, "raw_cov90": cv} for l, n, cv, c, t, *_ in pts_a])

    # ── Panel b: Hero LOSO conformal width vs coverage (oracle_reg25, sym_norm) ──
    m_b = ["gnm_style", "naive", "sandwich_eb", "reg_diag_eb", "gls_eb_global", "gls_eb_reg"]
    ax_b.axhline(0.90, color="#333333", lw=0.75, ls="--", zorder=1)
    ax_b.text(13.65, 0.9022, "Nominal 0.90", fontsize=5.2, color="#333333", ha="right")

    rows_b = []
    for mk in m_b:
        nc_m = nc["part_1_conformal"]["targets"]["oracle_reg25"][mk]["sym_norm"]
        es_m = es["methods"][mk]["conformal_orc"]["sym_norm"]
        ax_b.scatter([nc_m["width90_mm"]], [nc_m["cov90"]], s=34, color=COLORS[mk],
                     marker="o", edgecolors="#222222", lw=0.4, zorder=3)
        ax_b.scatter([es_m["width90_mm"]], [es_m["cov90"]], s=34, color=COLORS[mk],
                     marker="s", edgecolors="#222222", lw=0.4, zorder=3)
        ax_b.plot([nc_m["width90_mm"], es_m["width90_mm"]], [nc_m["cov90"], es_m["cov90"]],
                  color=COLORS[mk], lw=0.75, alpha=0.45, zorder=2)
        rows_b.append({"method": mk, "now_cov": nc_m["cov90"], "now_w": nc_m["width90_mm"],
                       "esrc_cov": es_m["cov90"], "esrc_w": es_m["width90_mm"]})

    ax_b.text(7.55, 0.9022, "GLS-EB (reg)\n7.55 mm", fontsize=5.1, color=COLORS["gls_eb_reg"], ha="center", va="bottom")
    ax_b.text(8.14, 0.8878, "GLS-EB\n(global)", fontsize=5.1, color=COLORS["gls_eb_global"], ha="center", va="top")
    ax_b.text(8.78, 0.9012, "RegDiag EB", fontsize=5.0, color=COLORS["reg_diag_eb"], ha="center", va="bottom")
    ax_b.text(10.22, 0.9018, "Naive (ESRC)", fontsize=5.0, color=COLORS["naive"], ha="center", va="bottom")
    ax_b.text(11.40, 0.8915, "Sandwich /\nNaive (NoW)", fontsize=5.0, color=COLORS["sandwich"], ha="center", va="top")
    ax_b.text(12.95, 0.8925, "GNM-style", fontsize=5.1, color="#666666", ha="center", va="top")

    ax_b.set_xlim(6.9, 13.8)
    ax_b.set_ylim(0.879, 0.910)
    ax_b.set_xticks([7, 8, 9, 10, 11, 12, 13])
    ax_b.set_yticks([0.88, 0.89, 0.90, 0.91])
    ax_b.set_xlabel("LOSO 90% prediction interval width (mm)")
    ax_b.set_ylabel("Empirical LOSO coverage")
    leg_b = [
        Line2D([0], [0], marker="o", color="none", mfc="#505050", ms=4.2, label="NoW 20-fold LOSO"),
        Line2D([0], [0], marker="s", color="none", mfc="#505050", ms=4.2, label="ESRC 133-fold LOSO"),
    ]
    ax_b.legend(handles=leg_b, loc="lower center", bbox_to_anchor=(0.5, 1.02),
                ncol=2, fontsize=5.3, columnspacing=1.0, handletextpad=0.3)
    add_panel_label(ax_b, "b", x_pt=-48, y_pt=18)
    write_csv("fig3b_loso_conformal_aligned.csv",
              ["method", "now_cov", "now_w", "esrc_cov", "esrc_w"], rows_b)

    # ── Panel c: Conformal-variant ablation for GLS-EB (global) ──
    v_keys = ["sym_norm", "sym_abs", "shift_sym_norm_loo", "asym_norm", "sym_norm_subj_wt"]
    v_lbls = ["sym\nnorm", "sym\nabs", "shift sym\nnorm (LOO)", "asym\nnorm", "sym norm\n(subj wt)"]
    x_c = np.arange(len(v_keys))
    wc = 0.20

    es_gt_w = [es["methods"]["gls_eb_global"]["conformal_gt"][k]["width90_mm"] for k in v_keys]
    nw_gt_w = [nc["part_1_conformal"]["targets"]["gt_meas"]["gls_eb_global"][k]["width90_mm"] for k in v_keys]
    es_orc_w = [es["methods"]["gls_eb_global"]["conformal_orc"][k]["width90_mm"] for k in v_keys]
    nw_orc_w = [nc["part_1_conformal"]["targets"]["oracle_reg25"]["gls_eb_global"][k]["width90_mm"] for k in v_keys]

    ax_c.bar(x_c - 1.5 * wc, nw_gt_w, width=wc * 0.9, color="#8CB3DC", edgecolor="#222222", lw=0.35, label="NoW raw GT")
    ax_c.bar(x_c - 0.5 * wc, es_gt_w, width=wc * 0.9, color="#99D0D6", edgecolor="#222222", lw=0.35, label="ESRC raw GT")
    ax_c.bar(x_c + 0.5 * wc, nw_orc_w, width=wc * 0.9, color=COLORS["gls_eb_global"], edgecolor="#222222", lw=0.35, label="NoW aligned")
    ax_c.bar(x_c + 1.5 * wc, es_orc_w, width=wc * 0.9, color=COLORS["reg_diag_eb"], edgecolor="#222222", lw=0.35, label="ESRC aligned")

    ax_c.annotate("−6.0% to −8.4%\n(abs < norm)", xy=(1 - 0.5 * wc, max(es_gt_w[1], nw_gt_w[1]) + 0.2),
                  xytext=(1.0, 15.6), ha="center", va="bottom", fontsize=5.1, color="#333333",
                  arrowprops=dict(arrowstyle="->", lw=0.65, color="#555555"))

    ax_c.set_ylim(0.0, 18.2)
    ax_c.set_yticks([0, 4, 8, 12, 16])
    ax_c.set_xticks(x_c)
    ax_c.set_xticklabels(v_lbls, fontsize=5.5)
    ax_c.set_ylabel("Mean 90% interval width (mm)")
    ax_c.legend(loc="lower center", bbox_to_anchor=(0.5, 1.02),
                ncol=2, fontsize=5.2, columnspacing=0.9, handlelength=1.1, labelspacing=0.25)
    add_panel_label(ax_c, "c", x_pt=-48, y_pt=26)

    rows_c = [{
        "variant": k,
        "now_gt_w": nc["part_1_conformal"]["targets"]["gt_meas"]["gls_eb_global"][k]["width90_mm"],
        "now_gt_cov": nc["part_1_conformal"]["targets"]["gt_meas"]["gls_eb_global"][k]["cov90"],
        "esrc_gt_w": es["methods"]["gls_eb_global"]["conformal_gt"][k]["width90_mm"],
        "esrc_gt_cov": es["methods"]["gls_eb_global"]["conformal_gt"][k]["cov90"],
        "now_orc_w": nc["part_1_conformal"]["targets"]["oracle_reg25"]["gls_eb_global"][k]["width90_mm"],
        "now_orc_cov": nc["part_1_conformal"]["targets"]["oracle_reg25"]["gls_eb_global"][k]["cov90"],
        "esrc_orc_w": es["methods"]["gls_eb_global"]["conformal_orc"][k]["width90_mm"],
        "esrc_orc_cov": es["methods"]["gls_eb_global"]["conformal_orc"][k]["cov90"],
    } for k in v_keys]
    write_csv("fig3c_conformal_variants_gls_global.csv", list(rows_c[0].keys()), rows_c)

    # ── Panel d: Subject-level coverage heterogeneity (mean ± 1 SD & min–max) ──
    specs_d = [
        ("GNM-style", "gnm_style", "sym_norm"),
        ("Naive", "naive", "sym_norm"),
        ("RegDiag EB", "reg_diag_eb", "sym_norm"),
        ("GLS-EB (reg)", "gls_eb_reg", "sym_norm"),
        ("GLS-EB (global)", "gls_eb_global", "sym_norm"),
        ("GLS-EB (subj wt)", "gls_eb_global", "sym_norm_subj_wt"),
    ]
    ax_d.axvline(0.90, color="#333333", lw=0.75, ls="--", zorder=1)
    rows_d = []
    for i, (lbl, mk, vk) in enumerate(specs_d):
        nw_s = nc["part_1_conformal"]["targets"]["gt_meas"][mk][vk]
        es_s = es["methods"][mk]["conformal_gt"][vk]
        col = COLORS["gls_eb_global"] if "GLS-EB (global)" in lbl or "subj wt" in lbl else COLORS[mk]
        ax_d.plot([nw_s["subj_cov_min"], nw_s["subj_cov_max"]], [i + 0.16, i + 0.16],
                  color=col, lw=0.7, alpha=0.65)
        ax_d.plot([nw_s["subj_cov_mean"] - nw_s["subj_cov_std"],
                   min(1.0, nw_s["subj_cov_mean"] + nw_s["subj_cov_std"])],
                  [i + 0.16, i + 0.16], color=col, lw=2.3, solid_capstyle="butt")
        ax_d.scatter([nw_s["subj_cov_mean"]], [i + 0.16], color="white", edgecolors=col,
                     lw=0.9, s=18, marker="o", zorder=3)
        ax_d.plot([es_s["subj_cov_min"], es_s["subj_cov_max"]], [i - 0.16, i - 0.16],
                  color=col, lw=0.7, alpha=0.45)
        ax_d.plot([es_s["subj_cov_mean"] - es_s["subj_cov_std"],
                   min(1.0, es_s["subj_cov_mean"] + es_s["subj_cov_std"])],
                  [i - 0.16, i - 0.16], color=col, lw=2.3, alpha=0.65, solid_capstyle="butt")
        ax_d.scatter([es_s["subj_cov_mean"]], [i - 0.16], color="white", edgecolors=col,
                     lw=0.9, s=18, marker="s", zorder=3)
        rows_d.append({
            "label": lbl, "method": mk, "variant": vk,
            "now_mean": nw_s["subj_cov_mean"], "now_sd": nw_s["subj_cov_std"],
            "now_min": nw_s["subj_cov_min"], "now_max": nw_s["subj_cov_max"],
            "esrc_mean": es_s["subj_cov_mean"], "esrc_sd": es_s["subj_cov_std"],
            "esrc_min": es_s["subj_cov_min"], "esrc_max": es_s["subj_cov_max"],
        })

    ax_d.set_yticks(np.arange(len(specs_d)))
    ax_d.set_yticklabels([s[0] for s in specs_d], fontsize=5.7)
    ax_d.set_xlim(0.15, 1.05)
    ax_d.set_xticks([0.2, 0.4, 0.6, 0.8, 1.0])
    ax_d.set_xlabel("Subject-level empirical 90% coverage (raw GT)")
    leg_d = [
        Line2D([0], [0], color="#444444", marker="o", mfc="white", ms=3.6, lw=0.8, label="NoW (N = 20)"),
        Line2D([0], [0], color="#444444", marker="s", mfc="white", ms=3.6, lw=0.8, alpha=0.7, label="ESRC (N = 133)"),
        Line2D([0], [0], color="#444444", lw=2.2, label="Mean ± 1 SD"),
        Line2D([0], [0], color="#444444", lw=0.7, label="Min–max"),
    ]
    ax_d.legend(handles=leg_d, loc="lower center", bbox_to_anchor=(0.5, 1.02),
                ncol=2, fontsize=5.2, columnspacing=0.9, labelspacing=0.25)
    add_panel_label(ax_d, "d", x_pt=-48, y_pt=26)
    write_csv("fig3d_subject_cov_spread.csv", list(rows_d[0].keys()), rows_d)

    save_and_align(fig, "fig3_uncertainty_conformal")


# ══════════════════════════════════════════════════════════════════════════════
# FIGURE 4: Cross-Cohort Transfer, Regimes, Repeatability & Boundaries
# ══════════════════════════════════════════════════════════════════════════════
def make_fig4() -> None:
    rv = load_json("real_audit_vit_large.json")
    le = load_json("real_e2_lfw.json")
    nw = load_json("now_3d_audit_summary.json")
    nc = load_json("now_conformal_and_glssand.json")
    es = load_json("esrc_3d_audit_summary.json")

    fig = plt.figure(figsize=(COL2_MM * MM_TO_IN, 134.0 * MM_TO_IN))
    gs = GridSpec(
        2, 2, figure=fig,
        left=0.098, right=0.972, bottom=0.095, top=0.885,
        wspace=0.29, hspace=0.52,
    )
    ax_a = fig.add_subplot(gs[0, 0])
    ax_b = fig.add_subplot(gs[0, 1])
    ax_c = fig.add_subplot(gs[1, 0])
    ax_d = fig.add_subplot(gs[1, 1])

    # ── Panel a: Zero-shot cross-cohort transfer (diverging bars from nominal 0.90) ──
    m_tr = ["gnm_style", "naive", "reg_diag_eb", "gls_eb_global", "gls_eb_reg"]
    x_a = np.arange(len(m_tr))
    wa = 0.20
    tr_orc = es["cross_dataset_transfer"]["oracle_reg25"]
    tr_gt = es["cross_dataset_transfer"]["gt_meas_raw"]

    en_orc_sym = np.array([tr_orc[m]["esrc_to_now"]["sym_norm"]["cov90"] for m in m_tr])
    en_gt_shf = np.array([tr_gt[m]["esrc_to_now"]["shift_sym_norm"]["cov90"] for m in m_tr])
    ne_orc_sym = np.array([tr_orc[m]["now_to_esrc"]["sym_norm"]["cov90"] for m in m_tr])
    ne_gt_shf = np.array([tr_gt[m]["now_to_esrc"]["shift_sym_norm"]["cov90"] for m in m_tr])

    ax_a.axhline(0.90, color="#222222", lw=0.85, ls="--", zorder=2)
    ax_a.bar(x_a - 1.5 * wa, en_orc_sym - 0.90, bottom=0.90, width=wa * 0.9, color=COLORS["gls_eb_global"],
             edgecolor="#222222", lw=0.35, label="E→N sym_norm (aligned)")
    ax_a.bar(x_a - 0.5 * wa, en_gt_shf - 0.90, bottom=0.90, width=wa * 0.9, color=COLORS["alert"],
             edgecolor="#222222", lw=0.35, label="E→N shift_sym (raw GT)")
    ax_a.bar(x_a + 0.5 * wa, ne_orc_sym - 0.90, bottom=0.90, width=wa * 0.9, color=COLORS["reg_diag_eb"],
             edgecolor="#222222", lw=0.35, label="N→E sym_norm (aligned)")
    ax_a.bar(x_a + 1.5 * wa, ne_gt_shf - 0.90, bottom=0.90, width=wa * 0.9, color=COLORS["bias_light"],
             edgecolor="#222222", lw=0.35, label="N→E shift_sym (raw GT)")

    ax_a.set_ylim(0.75, 0.96)
    ax_a.set_yticks([0.75, 0.80, 0.85, 0.90, 0.95])
    ax_a.set_xticks(x_a)
    ax_a.set_xticklabels([DISPLAY[m].replace(" (", "\n(") for m in m_tr], fontsize=5.4)
    ax_a.set_ylabel("Zero-shot 90% coverage\n(bars relative to nominal 0.90)")
    ax_a.legend(loc="lower center", bbox_to_anchor=(0.5, 1.02),
                ncol=2, fontsize=5.1, columnspacing=0.65, handlelength=1.0, labelspacing=0.25)
    add_panel_label(ax_a, "a", x_pt=-38, y_pt=26)

    rows_a = []
    for m in m_tr:
        for tgt_name, tr in [("oracle_reg25", tr_orc), ("gt_meas_raw", tr_gt)]:
            for dname in ("esrc_to_now", "now_to_esrc"):
                for vk in ("sym_norm", "shift_sym_norm"):
                    rec = tr[m][dname][vk]
                    rows_a.append({"method": m, "target": tgt_name, "direction": dname,
                                   "variant": vk, "cov90": rec["cov90"], "width90_mm": rec["width90_mm"]})
    write_csv("fig4a_cross_cohort_transfer.csv",
              ["method", "target", "direction", "variant", "cov90", "width90_mm"], rows_a)

    # ── Panel b: Stratified LOSO coverage (diverging bars relative to nominal 0.90) ──
    strata = [
        ("ESRC\nFG2018", "esrc", "fg2018_hq"),
        ("ESRC\nIndoors", "esrc", "free_indoors"),
        ("ESRC\nOutdoors", "esrc", "free_outdoors"),
        ("NoW\nNeutral", "now", "multiview_neutral"),
        ("NoW\nExpr.", "now", "multiview_expressions"),
        ("NoW\nOccl.", "now", "multiview_occlusions"),
        ("NoW\nSelfie", "now", "selfie"),
    ]
    x_b = np.arange(len(strata))
    wb = 0.25
    ax_b.axvline(2.5, color="#B0B0B0", lw=0.7, ls=":")
    ax_b.axhline(0.90, color="#222222", lw=0.85, ls="--", zorder=2)

    def get_stratum(src, key, method, variant):
        if src == "esrc":
            return es["methods"][method]["conformal_gt"][variant]["per_regime"][key]["cov90"]
        return nc["part_1_conformal"]["targets"]["gt_meas"][method][variant]["per_challenge"][key]["cov90"]

    v_nv = np.array([get_stratum(s, k, "naive", "sym_norm") for _, s, k in strata])
    v_gn = np.array([get_stratum(s, k, "gls_eb_global", "sym_norm") for _, s, k in strata])
    v_ga = np.array([get_stratum(s, k, "gls_eb_global", "sym_abs") for _, s, k in strata])

    ax_b.bar(x_b - wb, v_nv - 0.90, bottom=0.90, width=wb * 0.9, color=COLORS["naive"], edgecolor="#222222", lw=0.35, label="Naive (sym_norm)")
    ax_b.bar(x_b, v_gn - 0.90, bottom=0.90, width=wb * 0.9, color=COLORS["gls_eb_global"], edgecolor="#222222", lw=0.35, label="GLS-EB (sym_norm)")
    ax_b.bar(x_b + wb, v_ga - 0.90, bottom=0.90, width=wb * 0.9, color=COLORS["reg_diag_eb"], edgecolor="#222222", lw=0.35, label="GLS-EB (sym_abs)")

    ax_b.set_ylim(0.83, 0.98)
    ax_b.set_yticks([0.85, 0.90, 0.95])
    ax_b.set_xticks(x_b)
    ax_b.set_xticklabels([lbl for lbl, _, _ in strata], fontsize=5.2)
    ax_b.set_ylabel("Stratified LOSO coverage\n(bars relative to nominal 0.90)")
    ax_b.legend(loc="lower center", bbox_to_anchor=(0.5, 1.02),
                ncol=2, fontsize=5.1, columnspacing=0.8, handlelength=1.0, labelspacing=0.25)
    add_panel_label(ax_b, "b", x_pt=-38, y_pt=26)

    write_csv(
        "fig4b_regime_challenge_cov.csv",
        ["stratum", "cohort", "naive_sym_norm", "gls_global_sym_norm", "gls_global_sym_abs"],
        [{"stratum": k, "cohort": s, "naive_sym_norm": vn, "gls_global_sym_norm": vgn, "gls_global_sym_abs": vga}
         for (_, s, k), vn, vgn, vga in zip(strata, v_nv, v_gn, v_ga)],
    )

    # ── Panel c: LFW multi-image repeatability (vit_large vs edge_xxs, zero 3D labels) ──
    m_c = ["gnm_style", "temp_ml", "naive", "reg_diag_eb", "gls_eb_reg", "gls_eb_global"]
    x_c = np.arange(len(m_c))
    wc = 0.34
    vit_rep = [rv["lfw_e2"]["methods"][m]["rep_rmse_outer_mm"] for m in m_c]
    edg_rep = [le["lfw_e2"]["methods"][m]["rep_rmse_outer_mm"] for m in m_c]

    ax_c.bar(x_c - wc / 2, vit_rep, width=wc * 0.92, color=COLORS["gls_eb_global"],
             edgecolor="#222222", lw=0.35, label="GLR vit_large")
    ax_c.bar(x_c + wc / 2, edg_rep, width=wc * 0.92, color=COLORS["gls_indomain"],
             edgecolor="#222222", lw=0.35, label="GLR edge_xxs")

    ax_c.text(5 - wc / 2, vit_rep[-1] + 0.14, "2.17", ha="center", va="bottom",
              fontsize=5.2, fontweight="bold", color=COLORS["gls_eb_global"])
    ax_c.text(3.3, 4.35, "vit_large ID ICC ≥ 0.50:\nNaive 3/253 → GLS 12–13/253",
              fontsize=5.2, color="#222222", ha="center", va="top",
              bbox=dict(boxstyle="round,pad=0.3", facecolor="#F4F7FB", edgecolor="#C5D3E4", lw=0.6))

    ax_c.set_ylim(0.0, 5.2)
    ax_c.set_yticks([0, 1, 2, 3, 4, 5])
    ax_c.set_xticks(x_c)
    ax_c.set_xticklabels([DISPLAY[m].replace(" (", "\n(") for m in m_c], fontsize=5.4)
    ax_c.set_ylabel("LFW repeatability RMSE (mm)")
    ax_c.legend(loc="lower center", bbox_to_anchor=(0.5, 1.02),
                ncol=2, fontsize=5.4, handlelength=1.1, columnspacing=1.2)
    add_panel_label(ax_c, "c", x_pt=-38, y_pt=18)
    write_csv("fig4c_lfw_repeatability.csv",
              ["method", "vit_large_rep_rmse_mm", "edge_xxs_rep_rmse_mm"],
              [{"method": m, "vit_large_rep_rmse_mm": vr, "edge_xxs_rep_rmse_mm": er}
               for m, vr, er in zip(m_c, vit_rep, edg_rep)])

    # ── Panel d: Track C per-vertex ranking boundary (Spearman norm vs AUSE) ──
    m_d = ["gnm_style", "temp_ml", "naive", "reg_diag_eb", "gls_eb_reg", "gls_eb_global", "sandwich_eb"]
    rows_d = []
    for mk in m_d:
        ntc = nw["methods"][mk]["track_c"]
        etc = es["methods"][mk]["track_c"]
        ax_d.scatter([ntc["ause_norm_med"]], [ntc["spearman_norm_med"]], s=32,
                     color=COLORS[mk], marker="o", edgecolors="#222222", lw=0.4, zorder=3)
        ax_d.scatter([etc["ause_norm_med"]], [etc["spearman_norm_med"]], s=32,
                     color=COLORS[mk], marker="s", edgecolors="#222222", lw=0.4, zorder=3)
        rows_d.append({
            "method": mk,
            "now_sp_norm": ntc["spearman_norm_med"], "now_ause": ntc["ause_norm_med"],
            "esrc_sp_norm": etc["spearman_norm_med"], "esrc_ause": etc["ause_norm_med"],
        })

    emp_tc = es["methods"]["gls_global_sand_emp_lw"]["track_c"]
    ax_d.scatter([emp_tc["ause_norm_med"]], [emp_tc["spearman_norm_med"]], s=34,
                 color=COLORS["emp_lw"], marker="D", edgecolors="#222222", lw=0.4, zorder=3)
    rows_d.append({"method": "gls_global_sand_emp_lw", "now_sp_norm": "", "now_ause": "",
                   "esrc_sp_norm": emp_tc["spearman_norm_med"], "esrc_ause": emp_tc["ause_norm_med"]})

    ax_d.text(0.425, 0.149, "All methods show weak\nper-vertex ranking (Sp_norm ≤ 0.126)",
              fontsize=5.3, color="#444444", ha="center", va="top")
    ax_d.set_xlim(0.355, 0.495)
    ax_d.set_ylim(0.03, 0.16)
    ax_d.set_xticks([0.36, 0.40, 0.44, 0.48])
    ax_d.set_yticks([0.04, 0.08, 0.12, 0.16])
    ax_d.set_xlabel("Track C normalized AUSE (lower is better)")
    ax_d.set_ylabel("Per-vertex Spearman (Sp_norm)")
    leg_d = [
        Line2D([0], [0], marker="o", color="none", mfc="#505050", ms=4.2, label="NoW (N = 20)"),
        Line2D([0], [0], marker="s", color="none", mfc="#505050", ms=4.2, label="ESRC (N = 133)"),
        Line2D([0], [0], marker="D", color="none", mfc=COLORS["emp_lw"], ms=4.2, label="ESRC Emp-LW"),
    ]
    ax_d.legend(handles=leg_d, loc="lower center", bbox_to_anchor=(0.5, 1.02),
                ncol=3, fontsize=5.2, columnspacing=0.75, handletextpad=0.25)
    add_panel_label(ax_d, "d", x_pt=-38, y_pt=18)
    write_csv("fig4d_track_c_boundary.csv",
              ["method", "now_sp_norm", "now_ause", "esrc_sp_norm", "esrc_ause"], rows_d)

    save_and_align(fig, "fig4_generalization_boundaries")


def main() -> None:
    for fn, name in [(make_fig1, "Fig 1"), (make_fig2, "Fig 2"), (make_fig3, "Fig 3"), (make_fig4, "Fig 4")]:
        fn()
        print(f"[OK] {name} rendered and passed alignment gate.")


if __name__ == "__main__":
    main()
