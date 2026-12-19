#!/usr/bin/env python3
"""Standalone verifier for all published GeoPCE CE tables.

Runs cleanly from any clone of https://github.com/YonganZhang/GeoPCE or extracted
GeoPCE_CE_Source_Data.zip using only Python standard library, NumPy, and pandas.
Resolves `ce_source_data/` relative to this script's location (no hardcoded paths).

Usage:
    python3 scripts/ce/verify_ce_source_data.py
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path

import numpy as np
import pandas as pd


def resolve_data_dir() -> Path:
    here = Path(__file__).resolve()
    for cand in (
        here.parents[2] / "ce_source_data",
        here.parents[1] / "ce_source_data",
        Path.cwd() / "ce_source_data",
    ):
        if (cand / "SHA256SUMS.txt").is_file():
            return cand
    raise FileNotFoundError("Could not locate ce_source_data/SHA256SUMS.txt relative to script or cwd.")


def verify_checksums(data_dir: Path) -> int:
    lines = [ln.strip() for ln in (data_dir / "SHA256SUMS.txt").read_text(encoding="utf-8").splitlines() if ln.strip()]
    for ln in lines:
        expected, name = ln.split(None, 1)
        p = data_dir / name.strip()
        assert p.is_file(), f"Missing checksummed file: {p}"
        actual = hashlib.sha256(p.read_bytes()).hexdigest()
        assert actual == expected, f"SHA-256 mismatch for {name}: {actual} != {expected}"
    if len(lines) != 28 or len({line.split(None, 1)[1] for line in lines}) != 28:
        raise ValueError("Expected 28 unique files in the v06 release")
    return len(lines)


def verify_table1(data_dir: Path) -> None:
    t1 = pd.read_csv(data_dir / "table1_dual_perspective_with_ci.csv").set_index("strategy")
    p8 = pd.read_csv(data_dir / "panel8_per_reservoir_matrix.csv")
    assert len(p8) == 8

    # Recompute exact 20,000-resample paired bootstrap CIs (n = 8 reservoirs)
    rng = np.random.default_rng(20261217)
    idx = rng.integers(0, len(p8), size=(20000, len(p8)))
    preset_raw = p8["preset"].to_numpy()
    preset_sym = np.maximum(preset_raw, 0.0)
    for strat in t1.index:
        vals = p8[strat].to_numpy()
        sym = np.maximum(vals, 0.0)
        assert abs(vals.mean() - t1.loc[strat, "mean_NPV_USD"]) < 1e-6
        assert abs(sym.mean() - t1.loc[strat, "sym_nondev_mean_NPV_USD"]) < 1e-6
        d_raw = (vals - preset_raw)[idx].mean(axis=1)
        d_sym = (sym - preset_sym)[idx].mean(axis=1)
        assert abs(np.percentile(d_raw, 2.5) - t1.loc[strat, "delta_preset_ci_lo"]) < 1e-6
        assert abs(np.percentile(d_raw, 97.5) - t1.loc[strat, "delta_preset_ci_hi"]) < 1e-6
        assert abs(np.percentile(d_sym, 2.5) - t1.loc[strat, "sym_nondev_delta_ci_lo"]) < 1e-6
        assert abs(np.percentile(d_sym, 97.5) - t1.loc[strat, "sym_nondev_delta_ci_hi"]) < 1e-6

    # Verify headline ratios, invariant medians, LOO bounds, and fallback reconciliation
    assert round(t1.loc["geopce_3", "ratio_vs_preset"], 2) == 2.01
    assert round(t1.loc["geopce_7", "ratio_vs_preset"], 2) == 2.05
    assert round(t1.loc["geopce_3", "sym_nondev_ratio_vs_preset"], 2) == 1.50
    assert round(t1.loc["geopce_7", "sym_nondev_ratio_vs_preset"], 2) == 1.52
    assert round(float(np.median(p8["geopce_3"]) / np.median(preset_raw)), 2) == 2.25
    assert round(float(np.median(p8["geopce_7"]) / np.median(preset_raw)), 2) == 2.32
    assert round(t1.loc["geopce_3", "loo_ratio_min"], 2) == 1.47
    assert round(t1.loc["geopce_7", "loo_ratio_min"], 2) == 1.50

    mk = pd.read_csv(data_dir / "matched_k_selection_ablation.csv")
    p8_k0 = mk[(mk["cohort"] == "panel8") & (mk["K"] == 0)].iloc[0]
    fb_0455 = float(p8.loc[p8["case"] == 455, "surr_static"].iloc[0])
    fb_0539 = float(p8.loc[p8["case"] == 539, "surr_static"].iloc[0])
    assert abs(p8_k0["cohort_zero_mean_NPV_USD"] + (fb_0455 + fb_0539) / 8.0 - t1.loc["surr_static", "mean_NPV_USD"]) < 1e-6


def verify_gate_and_calibration(data_dir: Path) -> None:
    cal = pd.read_csv(data_dir / "val123_calibration_residuals.csv")
    sub_cal = cal[cal["variant"] == "geopce_v31-1"] if "variant" in cal.columns else cal
    assert len(sub_cal) == 123
    err_t = np.sort(np.maximum(sub_cal["errT"].to_numpy(), 0.0))
    err_p = np.sort(np.maximum(sub_cal["errP"].to_numpy(), 0.0))
    k95 = math.ceil(124 * 0.975)  # 121
    k90 = math.ceil(124 * 0.950)  # 118
    assert abs(err_t[k95 - 1] - 6.730316) < 1e-4 and abs(err_p[k95 - 1] - 0.368982) < 1e-4
    assert abs(err_t[k90 - 1] - 3.661270) < 1e-4 and abs(err_p[k90 - 1] - 0.222454) < 1e-4

    # Verify frozen legacy empirical margin provenance
    leg = json.loads((data_dir / "legacy_empirical_margin_provenance.json").read_text(encoding="utf-8"))
    assert abs(leg["drawdown_c"] - 5.73036) < 1e-4 and abs(leg["injector_mpa"] - 0.76578) < 1e-4

    # Deterministic per-plan replay across all 31 reservoirs × 77 plans × 3 budgets (7,161 rows):
    # Independently recompute Eq. (9) safety envelope pass0, Eq. (10) priority S_j,
    # alternating admitted/unadmitted query positions, and combined-admitted-pool winners from scratch.
    gpa = pd.read_csv(data_dir / "gate_geopce_joint95_per_plan_audit.csv")
    assert len(gpa) == 31 * 77 * 3
    dT_m, dP_m = float(err_t[k95 - 1]), float(err_p[k95 - 1])
    mismatches = 0
    for (case, pct), grp in gpa.groupby(["case", "percent"]):
        slackT = 10.0 - dT_m - grp["drop"].to_numpy()
        slackP = 35.0 - dP_m - grp["peak"].to_numpy()
        valid = (grp["min_temp"].to_numpy() >= 100.0) & (grp["min_prod"].to_numpy() >= 8.0)
        recomp_pass0 = valid & (slackT >= 0.0) & (slackP >= 0.0)
        assert bool((recomp_pass0 == grp["pass0"].to_numpy()).all()), f"Eq.(9) pass0 mismatch on case={case}"
        z = np.minimum(slackT / (grp["sd_drop"].to_numpy() + 0.1), slackP / (grp["sd_peak"].to_numpy() + 0.05))
        pct_rank = grp["value"].rank(pct=True).to_numpy()
        recomp_pri = 1.0 / (1.0 + np.abs(z)) + 0.25 * pct_rank
        assert float(np.max(np.abs(recomp_pri - grp["priority"].to_numpy()))) < 1e-6, f"Eq.(10) priority mismatch on case={case}"
        # Recompute exact alternating query order (pools[0]=pass0, pools[1]=non-pass0, empty pool skipped)
        tmp = grp.assign(_valid=valid, _pass0=recomp_pass0, _pri=recomp_pri)
        pools = [
            tmp[tmp["_valid"] & (tmp["_pass0"] == ok)].sort_values(["_pri", "candidate"], ascending=[False, True]).index.tolist()
            for ok in (True, False)
        ]
        recomp_pos = {idx: 999 for idx in grp.index}
        for j in range(len(grp)):
            pool = pools[j % 2] or pools[1 - j % 2]
            if not pool:
                break
            recomp_pos[pool.pop(0)] = j + 1
        assert all(recomp_pos[idx] == int(grp.loc[idx, "position"]) for idx in grp.index), f"Query order mismatch on case={case}"

        queried = grp["position"] <= int(pct) * len(grp) // 100
        assert queried.eq(grp["queried"]).all(), f"Wrong query budget on case={case}, pct={pct}"
        physical = (grp.obsD <= 10) & (grp.obsP <= 35) & (grp.obsT >= 100) & (grp.obsB >= 8)
        assert physical.eq(grp.safe).all(), f"Physical limit mismatch on case={case}"
        admitted = (grp["queried"] & grp["safe"]) | ((~grp["queried"]) & grp["pass0"])
        assert bool((admitted == grp["admitted"]).all()), f"Admitted mismatch on case={case}, pct={pct}"
        adm_grp = grp[admitted]
        assert grp["selected_winner"].sum() == int(len(adm_grp) > 0)
        if len(adm_grp) > 0:
            scores = np.where(adm_grp["queried"], adm_grp["NPV"], adm_grp["value"])
            best_cand = int(adm_grp.iloc[int(np.argmax(scores))]["candidate"])
            rec_cand = int(grp.loc[grp["selected_winner"], "candidate"].iloc[0])
            if best_cand != rec_cand:
                mismatches += 1
    assert mismatches == 0, f"Winner replay mismatches: {mismatches}"

    p28 = gpa[gpa["cohort"] == "prospective28"]
    w3 = p28[(p28["percent"] == 5) & (p28["selected_winner"])]
    w7 = p28[(p28["percent"] == 10) & (p28["selected_winner"])]
    assert len(w3) == 28 and int(w3["queried"].sum()) == 27 and int(w3["safe"].sum()) == 28
    assert len(w7) == 28 and int(w7["queried"].sum()) == 28 and int(w7["safe"].sum()) == 28


def verify_mass_orc_forge(data_dir: Path) -> None:
    mc = pd.read_csv(data_dir / "mass_conservation_28case_unified.csv").set_index("variant")
    assert round(mc.loc["geopce_v31-0", "min_flow_MAE"], 2) == 3.75
    assert round(mc.loc["geopce_v31-1", "min_flow_MAE"], 2) == 0.13
    assert round(mc.loc["geopce_v31-1", "rho_mean"], 3) == 0.941
    assert round(mc.loc["geopce_v31-1", "top_choice_regret_mean_USD"] / 1e3, 1) == 21.5

    sw = pd.read_csv(data_dir / "orc_31reservoir_full_13rate_sweep.csv")
    mono, rev = 0, 0
    for _, g in sw.groupby("case"):
        nets = g.sort_values("multiplier")["net_MW_mean"].to_numpy()
        if np.all(np.diff(nets) >= -1e-9):
            mono += 1
        if nets[-1] < nets.max() - 1e-4:
            rev += 1
    assert mono == 13 and rev == 18 and float(sw["injection_MW_mean"].max()) == 0.0

    br = pd.read_csv(data_dir / "orc_factor_decomposition_bridge.csv").set_index("cohort")
    assert round(br.loc["all31", "same_net_boundary_gross_conversion_share_pct"], 1) == 82.9
    assert round(br.loc["all31", "same_net_boundary_added_surface_aux_share_pct"], 1) == 17.1

    fg = pd.read_csv(data_dir / "utah_forge_paired_zeroshot_and_physics.csv")
    assert round(float(fg["drop"].min()), 2) == 14.78
    assert round(float(np.abs(fg["drop"] - fg["max_drawdown_c"]).mean()), 2) == 12.92
    assert round(float(np.abs(fg["peak"] - fg["max_injector_bhp_mpa"]).mean()), 2) == 3.96
    safe_fg = fg[fg["safe"]]
    assert [round(float(x), 2) for x in safe_fg["multiplier"]] == [0.7, 0.75, 0.8]
    assert round(float(safe_fg["NPV"].max()) / 1e6, 2) == -2.48
    assert round(float(safe_fg["power_npv"].max()) / 1e6, 2) == -1.42


def main() -> None:
    if not __debug__:
        raise RuntimeError("Verification requires assertions. Run Python without -O.")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, help="Directory containing SHA256SUMS.txt")
    data_dir = parser.parse_args().data_dir or resolve_data_dir()
    n_files = verify_checksums(data_dir)
    verify_table1(data_dir)
    verify_gate_and_calibration(data_dir)
    verify_mass_orc_forge(data_dir)
    print(f"ALL VERIFICATIONS PASSED ({n_files}/{n_files} SHA-256 files, Table 1 dual CIs, 7,161-row gate replay, mass closure, 31-case ORC sweep, Utah FORGE parity).")


if __name__ == "__main__":
    main()
