#!/usr/bin/env python3
"""Programmatically verify key manuscript numbers against results/*.json."""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
RESULTS = ROOT / "results"
MD = (ROOT / "paper" / "manuscript.md").read_text(encoding="utf-8")
TEX = (ROOT / "paper" / "manuscript.tex").read_text(encoding="utf-8")


def load(name: str) -> dict:
    return json.loads((RESULTS / name).read_text(encoding="utf-8"))


def main() -> None:
    rv = load("real_audit_vit_large.json")
    nw = load("now_3d_audit_summary.json")
    nd = load("now_diag_and_ebfix.json")
    nc = load("now_conformal_and_glssand.json")
    es = load("esrc_3d_audit_summary.json")

    checks = [
        ("FFHQ nose ho rho", f"{rv['v3_ffhq']['bayes_holdout_nose']['se_p']['rho']:.2f}"),
        ("FFHQ nose ho ell", f"{rv['v3_ffhq']['bayes_holdout_nose']['se_p']['ell_cm']:.2f}"),
        ("FFHQ global rho", f"{rv['ffhq_eb']['eb_global']['rho']:.3f}"),
        ("FFHQ global ell", f"{rv['ffhq_eb']['eb_global']['ell_cm']:.2f}"),
        ("NoW global rho", f"{nw['now_in_domain_eb']['eb_global']['rho']:.3f}"),
        ("NoW global ell", f"{nw['now_in_domain_eb']['eb_global']['ell_cm']:.2f}"),
        ("ESRC global rho", f"{es['esrc_in_domain_eb']['eb_global']['rho']:.3f}"),
        ("ESRC global ell", f"{es['esrc_in_domain_eb']['eb_global']['ell_cm']:.2f}"),
        ("NoW gls_global rmse", f"{nw['methods']['gls_eb_global']['track_a']['overall']['rmse_mm']:.2f}"),
        ("NoW naive rmse", f"{nw['methods']['naive']['track_a']['overall']['rmse_mm']:.2f}"),
        ("NoW gnm rmse", f"{nw['methods']['gnm_style']['track_a']['overall']['rmse_mm']:.2f}"),
        ("NoW gls_global aligned rmse", f"{nd['part_a']['methods']['gls_eb_global']['eval_vs_oracle_reg']['overall']['rmse_mm']:.2f}"),
        ("NoW naive aligned rmse", f"{nd['part_a']['methods']['naive']['eval_vs_oracle_reg']['overall']['rmse_mm']:.2f}"),
        ("NoW outer_eye conv gap", f"{nd['part_a']['methods']['gls_eb_global']['decomp_vs_oracle_reg']['per_measurement']['outer_eye_dist']['convention_gap_mm']:.2f}".replace("-", "")),
        ("NoW emp_lw raw90", f"{nc['part_2_gls_sandwich']['methods']['gls_global_sand_emp_lw']['raw_gt']['overall']['raw_cov90']:.3f}"),
        ("NoW emp_lw orc raw90", f"{nc['part_2_gls_sandwich']['methods']['gls_global_sand_emp_lw']['raw_oracle_reg25']['overall']['raw_cov90']:.3f}"),
        ("NoW diag_s raw90", f"{nc['part_2_gls_sandwich']['methods']['gls_global_sand_diag_s']['raw_gt']['overall']['raw_cov90']:.3f}"),
        ("NoW diag_s orc raw90", f"{nc['part_2_gls_sandwich']['methods']['gls_global_sand_diag_s']['raw_oracle_reg25']['overall']['raw_cov90']:.3f}"),
        ("ESRC gls_global rmse", f"{es['methods']['gls_eb_global']['track_a']['overall']['rmse_mm']:.2f}"),
        ("ESRC gls_reg aligned rmse", f"{es['bias_decomposition']['methods']['gls_eb_reg']['vs_oracle_rmse_mm']:.2f}"),
        ("ESRC naive aligned rmse", f"{es['bias_decomposition']['methods']['naive']['vs_oracle_rmse_mm']:.2f}"),
        ("ESRC mouth conv gap", f"{es['bias_decomposition']['methods']['gls_eb_global']['per_measurement']['mouth_width']['convention_mm']:.2f}"),
        ("ESRC emp_lw raw90", f"{es['methods']['gls_global_sand_emp_lw']['track_a']['overall']['raw_cov90']:.3f}"),
        ("ESRC reg_ms s2m_m med", f"{es['methods']['gls_eb_esrc_global']['track_b']['metrical']['median_mm']:.2f}"),
        ("ESRC E->N gls_global orc symN cov", f"{es['cross_dataset_transfer']['oracle_reg25']['gls_eb_global']['esrc_to_now']['sym_norm']['cov90']:.3f}"),
        ("ESRC E->N gls_reg orc symN w", f"{es['cross_dataset_transfer']['oracle_reg25']['gls_eb_reg']['esrc_to_now']['sym_norm']['width90_mm']:.2f}"),
        ("ESRC free_outdoors gls_global cov", f"{es['methods']['gls_eb_global']['conformal_gt']['sym_norm']['per_regime']['free_outdoors']['cov90']:.3f}"),
        ("LFW vit_large gls_global repRMSE", f"{rv['lfw_e2']['methods']['gls_eb_global']['rep_rmse_outer_mm']:.2f}"),
    ]

    fails = 0
    for label, val in checks:
        in_md = val in MD
        in_tex = val in TEX
        if not (in_md and in_tex):
            fails += 1
            print(f"[MISS] {label}: {val!r} (md={in_md}, tex={in_tex})")
        else:
            print(f"[OK]   {label}: {val}")

    # Check buggy yaw is NEVER cited
    for forbidden in ("ge30", "by_yaw_abs"):
        if forbidden in MD or forbidden in TEX:
            fails += 1
            print(f"[FORBIDDEN] Found {forbidden!r} in manuscript!")

    print(f"\nVerified {len(checks)} key numbers; failures={fails}")
    sys.exit(1 if fails else 0)


if __name__ == "__main__":
    main()
