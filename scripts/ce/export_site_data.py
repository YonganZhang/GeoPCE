#!/usr/bin/env python3
"""Export verified Communications Engineering v06 Source Data into docs/assets/ce_site_data.json.

Rebuild the static GitHub Pages data file using the exact same source tables
and Eq. (9)-(10) math used by the live local L4 server (demo_server.py).
"""
from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
SRC = (
    ROOT / "ce_source_data"
    if (ROOT / "ce_source_data").exists()
    else ROOT / "_outputs" / "experiments" / "v06_20261218_ce_source_data"
)
OUT_JSON = (
    ROOT / "docs" / "assets" / "ce_site_data.json"
    if (ROOT / "docs").exists()
    else ROOT / "submission_kit" / "open_science_staging" / "gh_push" / "docs" / "assets" / "ce_site_data.json"
)

# Verified RTX 5080 (PolyU Job 517) real-weight seed-7 EMA (42,856,021 params, ema_step=2904)
# archive snapshots for static GitHub Pages display (when local demo_server.py is not running).
VERIFIED_OPERATOR_ARCHIVE = {
    "model": "geopce_v31_seed7",
    "parameters": 42856021,
    "ema_step": 2904,
    "checkpoint_sha256": "62d50ae78a03759ed66dfb74050afd67dedb89ca102e79a172785948ec09a006",
    "device_reference": "NVIDIA GeForce RTX 5080 (PolyU Job 517)",
    "samples": [
        {
            "case_id": 675,
            "pattern": "4+1",
            "injection_multiplier": 0.70,
            "pressure_perturbation_MPa": 0.0,
            "field_shape": [1, 80, 80, 5, 21, 2],
            "q_inj_kgs": 17.332761,
            "q_prod_conserved_kgs": 17.028095,
            "pore_storage_accumulation_kgs": 0.304665,
            "mean_rho_shift_kg_m3": 8.138,
            "max_mass_residual_kg_s": 1.79e-06,
            "year20_mean_pressure_MPa": 17.926,
            "year20_mean_temperature_C": 123.964,
            "year20_field_sha256": "39073a5b1e58e2c7",
            "mean_flow_by_producer": [17.028095],
            "warm_gpu_ms": 199.6,
        },
        {
            "case_id": 675,
            "pattern": "4+1",
            "injection_multiplier": 1.00,
            "pressure_perturbation_MPa": 0.0,
            "field_shape": [1, 80, 80, 5, 21, 2],
            "q_inj_kgs": 24.761086,
            "q_prod_conserved_kgs": 24.457523,
            "pore_storage_accumulation_kgs": 0.303564,
            "mean_rho_shift_kg_m3": 8.108,
            "max_mass_residual_kg_s": 1.90e-06,
            "year20_mean_pressure_MPa": 17.926,
            "year20_mean_temperature_C": 123.999,
            "year20_field_sha256": "c192b17398c63ae7",
            "year20_blind_MAE_MPa_C": [0.0194, 0.8797],
            "mean_flow_by_producer": [24.457523],
            "warm_gpu_ms": 199.6,
        },
        {
            "case_id": 675,
            "pattern": "4+1",
            "injection_multiplier": 1.30,
            "pressure_perturbation_MPa": 0.0,
            "field_shape": [1, 80, 80, 5, 21, 2],
            "q_inj_kgs": 32.189412,
            "q_prod_conserved_kgs": 31.886542,
            "pore_storage_accumulation_kgs": 0.302870,
            "mean_rho_shift_kg_m3": 8.090,
            "max_mass_residual_kg_s": 2.93e-06,
            "year20_mean_pressure_MPa": 17.927,
            "year20_mean_temperature_C": 124.021,
            "year20_field_sha256": "7fa2d16e2cf1e155",
            "mean_flow_by_producer": [31.886543],
            "warm_gpu_ms": 197.4,
        },
        {
            "case_id": 62,
            "pattern": "2+2",
            "injection_multiplier": 1.00,
            "pressure_perturbation_MPa": 0.0,
            "field_shape": [1, 80, 80, 5, 21, 2],
            "q_inj_kgs": 26.292815,
            "q_prod_conserved_kgs": 25.611845,
            "pore_storage_accumulation_kgs": 0.680971,
            "mean_rho_shift_kg_m3": 12.029,
            "max_mass_residual_kg_s": 1.91e-06,
            "year20_mean_pressure_MPa": 21.598,
            "year20_mean_temperature_C": 166.943,
            "year20_field_sha256": "78979df5469a7695",
            "mean_flow_by_producer": [10.738626, 14.873219],
            "warm_gpu_ms": 201.4,
        },
    ],
}


def compute_plan_verify_bundle(orc_cases: dict) -> dict:
    """Precompute exact Eq. (9)-(10) verification trajectories for featured blind reservoirs."""
    cal = pd.read_csv(SRC / "val123_calibration_residuals.csv")
    errors = cal.loc[cal.variant == "geopce_v31-1", ["errT", "errP"]].to_numpy()
    ordered = np.sort(errors, axis=0).clip(min=0)
    legacy = json.loads((SRC / "legacy_empirical_margin_provenance.json").read_text())
    margins = {
        "joint95": [round(float(ordered[math.ceil(124 * 0.975) - 1, 0]), 4),
                    round(float(ordered[math.ceil(124 * 0.975) - 1, 1]), 4)],
        "joint90": [round(float(ordered[math.ceil(124 * 0.95) - 1, 0]), 4),
                    round(float(ordered[math.ceil(124 * 0.95) - 1, 1]), 4)],
        "empirical": [round(float(legacy["drawdown_c"]), 4),
                      round(float(legacy["injector_mpa"]), 4)],
    }

    plans_all = pd.read_csv(SRC / "gate_geopce_joint95_per_plan_audit.csv")
    base_df = plans_all[plans_all.percent == 0].copy()

    featured_ids = [419, 839, 995, 455, 539, 675, 1143, 490]
    case_tags = {
        419: ("False-rejection recovery (+$1,205k at K=3)", "过度保守弃选挽回（K=3 挽回 120.5 万美元）"),
        839: ("Thermal-violation interception (blocks Plan 76)", "越限方案精准拦截（拦截 76 号热突破方案）"),
        995: ("Severe drawdown violation protection", "高风险热突破防护（拦截 12.65 °C 越限）"),
        455: ("High-permeability five-spot benchmark", "高渗五点井网基准算例"),
        539: ("Balanced five-spot benchmark", "中等渗透率五点井网算例"),
        675: ("Blind 4+1 live-operator showcase", "盲测 4+1 实时算子对照算例"),
        1143: ("Deep 2+2 multi-producer formation", "深层 2+2 多生产井储层"),
        490: ("2+2 representative panel formation", "2+2 代表性面板储层"),
    }

    precomputed: dict[str, dict] = {}
    for env_name, (mt, mp) in margins.items():
        df = base_df.copy()
        valid = (df.min_temp >= 100) & (df.min_prod >= 8)
        dt = 10.0 - mt - df["drop"]
        dp = 35.0 - mp - df.peak
        df["initial"] = valid & (dt >= 0) & (dp >= 0)
        z = np.minimum(dt / (df.sd_drop + 0.1), dp / (df.sd_peak + 0.05))
        df["rank_score"] = 1.0 / (1.0 + z.abs()) + 0.25 * df.groupby("case").value.rank(pct=True)
        df["order_live"] = 999
        order = df[valid].sort_values(["rank_score", "candidate"], ascending=[False, True])
        for _, grp in order.groupby("case"):
            pools = [grp.index[grp.initial == allowed].tolist() for allowed in (True, False)]
            queue = [(pools[i % 2] or pools[1 - i % 2]).pop(0) for i in range(len(grp))]
            df.loc[queue, "order_live"] = np.arange(1, len(queue) + 1)
        df["physical"] = (df.obsD <= 10) & (df.obsP <= 35) & (df.obsT >= 100) & (df.obsB >= 8)

        for cid in featured_ids:
            sub = df[df["case"] == cid].sort_values("order_live")
            safe = sub[sub.physical]
            oracle = round(float(safe.NPV.max()) / 1000.0, 1) if len(safe) else None
            for k in (0, 3, 7):
                query = sub.order_live <= k
                admitted = sub.initial.where(~query, sub.physical)
                pool = sub.assign(live_score=sub.value.where(~query, sub.NPV))[admitted]
                winner = None
                if len(pool):
                    row = pool.sort_values(["live_score", "candidate"], ascending=[False, True]).iloc[0]
                    winner = {
                        "candidate": int(row.candidate),
                        "verified_online": bool(query.loc[row.name]),
                        "physically_safe": bool(row.physical),
                        "true_npv_kUSD": round(float(row.NPV) / 1000.0, 1),
                        "pred_npv_kUSD": round(float(row.value) / 1000.0, 1),
                        "obs_drawdown_C": round(float(row.obsD), 2),
                        "obs_bhp_MPa": round(float(row.obsP), 2),
                    }
                key = f"{cid}_{env_name}_{k}"
                precomputed[key] = {
                    "case_id": cid,
                    "envelope": env_name,
                    "K": k,
                    "delta_T_C": mt,
                    "delta_P_MPa": mp,
                    "initial_admitted_count": int(sub.initial.sum()),
                    "final_admitted_count": int(admitted.sum()),
                    "queried_candidates": [int(x) for x in sub[query].candidate.tolist()],
                    "intercepted_unsafe": int((query & ~sub.physical & sub.initial).sum()),
                    "intercepted_candidates": [int(x) for x in sub[query & ~sub.physical & sub.initial].candidate.tolist()],
                    "remaining_unsafe_admitted": int((admitted & ~sub.physical).sum()),
                    "oracle_best_kUSD": oracle,
                    "winner": winner,
                }

    featured_meta = []
    for cid in featured_ids:
        oc = orc_cases.get(f"{cid:04d}", {})
        featured_meta.append({
            "case_id": cid,
            "label": f"Case {cid:04d}",
            "pattern": oc.get("pattern", "4+1"),
            "tag_en": case_tags[cid][0],
            "tag_zh": case_tags[cid][1],
        })

    all_case_ids = sorted(int(x) for x in base_df["case"].unique())
    return {
        "margins": margins,
        "featured_cases": featured_meta,
        "all_case_ids": all_case_ids,
        "precomputed": precomputed,
    }


def export_inputs():
    from demo_server import run_input_file
    from input_files import samples

    bundle = samples(OUT_JSON.parent / "samples")
    results = {}
    for entry in bundle["manifest"]:
        name = entry["filename"]
        result = run_input_file(dict(filename=name, format=entry["format"], content=bundle["files"][name]))
        result["precomputed"] = True
        # Exclude transient latency and avoid presenting archived results as live requests.
        for key in ("orc", "plan", "operator", None):
            part = result.get(key) if key else result
            if part and "engine" in part:
                part.pop("elapsed_ms", None)
                part["engine"] = part["engine"].replace(" (live)", "").replace("live selection", "selection")
        results[name] = result
    return dict(bundle, results=results)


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

    # 3. Real-fluid 31-reservoir 13-rate ORC sweeps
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

    # 7. Exact Eq. (9)-(10) Plan Verification Explorer precomputed bundle
    plan_verify = compute_plan_verify_bundle(orc_cases)

    payload = {
        "meta": {
            "paper": "Lifecycle power planning for multi-well geothermal systems with a physics-guided agent",
            "journal": "Communications Engineering",
            "source_archive": "v06_20261218_ce_source_data",
            "n_blind_reservoirs_3d": 115,
            "n_prospective_blind": 28,
            "n_orc_blind": 31,
            "n_reversing_orc": sum(1 for v in orc_cases.values() if v["reverses"]),
            "plan_rows": 7161,
        },
        "strategies": strategies,
        "panel8": panel8,
        "mass_conservation": mass_conservation,
        "orc_cases": orc_cases,
        "utah_forge": utah_forge,
        "gate_configs": gate_configs,
        "plan_verify": plan_verify,
        "operator_probe_archive": VERIFIED_OPERATOR_ARCHIVE,
        "sample_inputs": export_inputs(),
    }
    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    tmp = OUT_JSON.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(payload, indent=2, allow_nan=False), encoding="utf-8")
    tmp.replace(OUT_JSON)
    print(f"Wrote {OUT_JSON} ({OUT_JSON.stat().st_size:,} bytes, {len(orc_cases)} ORC cases, {len(plan_verify['precomputed'])} plan-verify presets)")


if __name__ == "__main__":
    main()
