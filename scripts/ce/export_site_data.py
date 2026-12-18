#!/usr/bin/env python3
"""Export verified Communications Engineering v06 Source Data into docs/assets/ce_site_data.json.

Powers the zero-404 static GitHub Pages interactive explorer AND serves as the
authoritative reference payload for the live L4 CoolProp/GeoPCE inference backend.
"""
from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

ROOT = Path("/mnt/data/yongan-admin-2/projects/pcno-subsurface-ai")
SRC = ROOT / "_outputs" / "experiments" / "v06_20261218_ce_source_data"
OUT_JSON = ROOT / "submission_kit" / "open_science_staging" / "gh_push" / "docs" / "assets" / "ce_site_data.json"


def main() -> None:
    # 1. Table 1 dual-perspective strategies
    t1 = pd.read_csv(SRC / "table1_dual_perspective_with_ci.csv")
    strategies = []
    label_map = {
        "preset": ("Preset multi-stage scheduling", "经验分段预设调控"),
        "surr_static": ("Surrogate-only static planning", "纯代理静态规划"),
        "surr_feedback": ("Surrogate-only feedback control", "纯代理动态反馈调控"),
        "surr_open": ("Surrogate-only open-loop planning", "纯代理多期开环规划"),
        "geopce_3": ("Physics-verified planning (3 sims)", "物理协同智能规划（3 次）"),
        "geopce_7": ("Physics-verified planning (7 sims)", "物理协同智能规划（7 次）"),
        "grid_oracle_77": ("77-plan static grid upper bound", "77 方案静态网格上界基准"),
    }
    for _, r in t1.iterrows():
        en, zh = label_map.get(r["strategy"], (r["strategy"], r["strategy"]))
        strategies.append({
            "id": str(r["strategy"]),
            "name_en": en,
            "name_zh": zh,
            "surrogate_evals": int(r["surrogate_evals"]),
            "physical_sims": int(r["physical_sims"]),
            "wall_clock_s": round(float(r["est_wall_clock_s"]), 1),
            "dispatch_kUSD": round(float(r["mean_NPV_USD"]) / 1000.0, 1),
            "dispatch_ratio": round(float(r["ratio_vs_preset"]), 2),
            "dispatch_delta_kUSD": round(float(r["delta_vs_preset_USD"]) / 1000.0, 1),
            "dispatch_ci": [round(float(r["delta_preset_ci_lo"]) / 1000.0, 1), round(float(r["delta_preset_ci_hi"]) / 1000.0, 1)],
            "preinv_kUSD": round(float(r["sym_nondev_mean_NPV_USD"]) / 1000.0, 1),
            "preinv_ratio": round(float(r["sym_nondev_ratio_vs_preset"]), 2),
            "preinv_delta_kUSD": round(float(r["sym_nondev_delta_vs_preset_USD"]) / 1000.0, 1),
            "preinv_ci": [round(float(r["sym_nondev_delta_ci_lo"]) / 1000.0, 1), round(float(r["sym_nondev_delta_ci_hi"]) / 1000.0, 1)],
        })

    # 2. Panel-8 per-reservoir matrix
    p8 = pd.read_csv(SRC / "panel8_per_reservoir_matrix.csv")
    panel8 = []
    for _, r in p8.iterrows():
        panel8.append({
            "case": f"Case {int(r['case']):04d}",
            "case_id": int(r["case"]),
            "preset": round(float(r["preset"]) / 1000.0, 1),
            "surr_static": round(float(r["surr_static"]) / 1000.0, 1),
            "surr_feedback": round(float(r["surr_feedback"]) / 1000.0, 1),
            "surr_open": round(float(r["surr_open"]) / 1000.0, 1),
            "geopce_3": round(float(r["geopce_3"]) / 1000.0, 1),
            "geopce_7": round(float(r["geopce_7"]) / 1000.0, 1),
            "grid_oracle_77": round(float(r["grid_oracle_77"]) / 1000.0, 1),
        })

    # 3. Real-fluid 31-reservoir 13-rate ORC sweeps (representative + all 31)
    orc_df = pd.read_csv(SRC / "orc_31reservoir_full_13rate_sweep.csv")
    orc_cases = {}
    for case_id, grp in orc_df.groupby("case"):
        grp = grp.sort_values("multiplier")
        net = grp["net_MW_mean"].tolist()
        mults = grp["multiplier"].tolist()
        best_idx = int(max(range(len(net)), key=lambda i: net[i]))
        drop_kw = round((net[-1] - net[best_idx]) * 1000.0, 1)
        orc_cases[f"{int(case_id):04d}"] = {
            "case": f"Case {int(case_id):04d}",
            "pattern": str(grp["pattern"].iloc[0]),
            "cohort": str(grp["cohort"].iloc[0]),
            "reverses": bool(net[-1] < net[best_idx] - 1e-9),
            "peak_mult": round(float(mults[best_idx]), 2),
            "reversal_drop_kW": drop_kw,
            "multipliers": [round(float(x), 2) for x in mults],
            "potential_MW": [round(float(x), 3) for x in grp["potential_MW_mean"]],
            "admitted_MW": [round(float(x), 3) for x in grp["admitted_MW_mean"]],
            "r245fa_net_MW": [round(float(x), 4) for x in net],
            "carnot_net_MW": [round(float(x), 4) for x in grp["old_net_MW_mean"]],
            "lift_MW": [round(float(x), 4) for x in grp["lift_MW_mean"]],
            "cooling_MW": [round(float(x), 4) for x in grp["cooling_MW_mean"]],
            "feed_MW": [round(float(x), 4) for x in grp["feed_pump_MW_mean"]],
        }

    # 4. Mass conservation 28-case unified summary
    mc = pd.read_csv(SRC / "mass_conservation_28case_unified.csv")
    mass_conservation = []
    for _, r in mc.iterrows():
        mass_conservation.append({
            "variant": str(r["variant"]),
            "min_flow_MAE": round(float(r["min_flow_MAE"]), 3),
            "annual_total_MAE": round(float(r["annual_total_MAE"]), 3),
            "rho_mean": round(float(r["rho_mean"]), 3),
            "rho_median": round(float(r["rho_median"]), 3),
            "regret_kUSD": round(float(r["top_choice_regret_mean_USD"]) / 1000.0, 1),
            "false_infeasible_28": int(r["false_infeasible_28"]),
        })

    # 5. Utah FORGE 13-rate paired zero-shot & full-physics sweep
    uf = pd.read_csv(SRC / "utah_forge_paired_zeroshot_and_physics.csv").sort_values("multiplier")
    utah_forge = {
        "multipliers": [round(float(x), 2) for x in uf["multiplier"]],
        "zeroshot_drop_C": [round(float(x), 2) for x in uf["drop"]],
        "physics_drop_C": [round(float(x), 2) for x in uf["max_drawdown_c"]],
        "physics_safe": [bool(x) for x in uf["safe"]],
        "physics_npv_kUSD": [round(float(x) / 1000.0, 1) for x in uf["NPV"]],
    }

    # 6. Safety-envelope 9-configuration comparison (28 prospective reservoirs)
    g9 = pd.read_csv(SRC / "gate_28case_all9.csv")
    gate_configs = g9.to_dict(orient="records")

    payload = {
        "meta": {
            "paper": "Lifecycle power planning for multi-well geothermal systems with a physics-guided agent",
            "journal": "Communications Engineering",
            "source_archive": "v06_20261218_ce_source_data",
            "n_blind_reservoirs_3d": 115,
            "n_prospective_blind": 28,
            "n_orc_blind": 31,
            "n_reversing_orc": sum(1 for v in orc_cases.values() if v["reverses"]),
        },
        "strategies": strategies,
        "panel8": panel8,
        "mass_conservation": mass_conservation,
        "orc_cases": orc_cases,
        "utah_forge": utah_forge,
        "gate_configs": gate_configs,
    }
    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"Wrote {OUT_JSON} ({OUT_JSON.stat().st_size:,} bytes, {len(orc_cases)} ORC cases)")


if __name__ == "__main__":
    main()
