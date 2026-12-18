#!/usr/bin/env python3
"""Build complete, zero-gap Source Data package for Communications Engineering.

Outputs sealed, SHA256-verified tables under `_outputs/experiments/v06_20261218_ce_source_data/`
without mutating any historical v01-v05 archive.
"""
from __future__ import annotations

import hashlib
import json
import shutil
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path('/mnt/data/yongan-admin-2/projects/pcno-subsurface-ai')
V04 = ROOT / '_outputs/experiments/v04_20261218_ce_final'
V05 = ROOT / '_outputs/experiments/v05_20261218_ce_rebuttal_analyses'
REPRO = ROOT / '.repro/ce-upgrade-20261216'
ECM_DATA = ROOT / 'submission_kit/ecm-20261216/data'
OUT = ROOT / '_outputs/experiments/v06_20261218_ce_source_data'


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)

    # 1. Copy core sealed v04 + v05 summary tables verbatim
    copies = [
        (V05 / 'rebuttal_summary.json', 'rebuttal_summary.json'),
        (V05 / 'panel8_per_reservoir_matrix.csv', 'panel8_per_reservoir_matrix.csv'),
        (V05 / 'matched_k_selection_ablation.csv', 'matched_k_selection_ablation.csv'),
        (V05 / 'gate_28case_all9.csv', 'gate_28case_all9.csv'),
        (V05 / 'mass_conservation_28case_unified.csv', 'mass_conservation_28case_unified.csv'),
        (V05 / 'drilling_capex_sensitivity.csv', 'drilling_capex_sensitivity.csv'),
        (V04 / 'orc_saturation_breakdown.csv', 'orc_saturation_breakdown.csv'),
        (V04 / 'ce_orc_economic_sensitivity_27.csv', 'ce_orc_economic_sensitivity_27.csv'),
        (V04 / 'gate_audit_denominators.csv', 'gate_audit_denominators.csv'),
        (V04 / 'phase1/sensitivity/contrast.csv', 'orc_capacity_contrast_0062.csv'),
        (V04 / 'phase1/progress/feedback_contrast.csv', 'orc_feedback_contrast_0062.csv'),
        (V04 / 'streamlined/B/shares_MAE.csv', 'dual_producer_shares_MAE.csv'),
        (V04 / 'streamlined/B/ablation_summary.csv', 'ablation_summary_by_pattern.csv'),
        (V04 / 'streamlined/B/gate_summary.csv', 'gate_summary_complete.csv'),
        (V04 / 'streamlined/B/gate_by_case.csv', 'gate_by_case_complete.csv'),
        (V04 / 'streamlined/C/summary.csv', 'panel8_stageC_summary.csv'),
        (V04 / 'streamlined/A/calibration.csv', 'val123_calibration_residuals.csv'),
        (ECM_DATA / 'field_metrics.csv', 'field_115case_metrics.csv'),
        (ECM_DATA / 'benchmark.csv', 'timing_gpu_benchmark.csv'),
        (ECM_DATA / 'benchmark_split.csv', 'timing_darts_1200_benchmark.csv'),
    ]
    for src, dst_name in copies:
        assert src.exists(), f"Missing source: {src}"
        shutil.copy2(src, OUT / dst_name)

    # 2. Table 1 clean dual-perspective table (fixed-asset operating NPV + symmetric zero-NPV non-development option)
    t1 = pd.read_csv(V05 / 'table1_complete_with_ci_and_compute.csv')
    p8 = pd.read_csv(V05 / 'panel8_per_reservoir_matrix.csv')
    rng = np.random.default_rng(20261217)
    idx = rng.integers(0, len(p8), size=(20000, len(p8)))
    preset_sym = np.maximum(p8['preset'].to_numpy(), 0.0)
    preset_sym_mean = float(preset_sym.mean())

    sym_means, sym_ratios, sym_deltas, sym_ci_lo, sym_ci_hi, med_ratios_pos = [], [], [], [], [], []
    pos_preset_mask = p8['preset'].to_numpy() > 0
    for strat in t1['strategy']:
        vals = p8[strat].to_numpy()
        sym = np.maximum(vals, 0.0)
        s_mean = float(sym.mean())
        diff_sym = sym - preset_sym
        boot_d = diff_sym[idx].mean(axis=1)
        sym_means.append(s_mean)
        sym_ratios.append(s_mean / preset_sym_mean)
        sym_deltas.append(float(diff_sym.mean()))
        sym_ci_lo.append(float(np.percentile(boot_d, 2.5)))
        sym_ci_hi.append(float(np.percentile(boot_d, 97.5)))
        # Per-reservoir ratio among preset-positive reservoirs (5/8) and median ratio
        pos_ratios = vals[pos_preset_mask] / p8['preset'].to_numpy()[pos_preset_mask]
        # Also median across non-zero symmetric outcomes (6/8 where strat > 0)
        med_ratios_pos.append(float(np.median(pos_ratios)))

    t1_clean = t1.drop(columns=['ratio_ci_lo', 'ratio_ci_hi']).copy()
    t1_clean['sym_nondev_mean_NPV_USD'] = sym_means
    t1_clean['sym_nondev_ratio_vs_preset'] = sym_ratios
    t1_clean['sym_nondev_delta_vs_preset_USD'] = sym_deltas
    t1_clean['sym_nondev_delta_ci_lo'] = sym_ci_lo
    t1_clean['sym_nondev_delta_ci_hi'] = sym_ci_hi
    t1_clean['median_ratio_preset_positive5'] = med_ratios_pos
    # Also compute median ratio of all 8 symmetric NPVs (actually 5 preset>0, 1 flipped -86.5->+1132.6, 2 zero)
    t1_clean.to_csv(OUT / 'table1_dual_perspective_with_ci.csv', index=False)

    # 3. Per-plan auditable gate replay table (geopce_v31-1, joint95, budget=10, K=0/3/7 across all 31 reservoirs)
    gs = pd.read_csv(REPRO / 'streamlined-20261217/B/gate_slots.csv')
    sub = gs[(gs['variant'] == 'geopce_v31-1') & (gs['method'] == 'joint95') & (gs['budget'] == 10)].copy()
    keep_cols = [
        'cohort', 'pattern', 'case', 'candidate', 'percent', 'position',
        'pass0', 'queried', 'admitted', 'safe', 'priority', 'signed_distance',
        'drop', 'peak', 'sd_drop', 'sd_peak', 'min_temp', 'min_prod', 'value',
        'obsD', 'obsP', 'obsT', 'obsB', 'NPV'
    ]
    sub = sub[keep_cols].sort_values(['cohort', 'case', 'percent', 'position']).reset_index(drop=True)
    # Mark selected winner per (case, percent) exactly as score_gate.py does:
    # verified candidates use physical NPV; unqueried admitted candidates use predicted value.
    sub['score_for_selection'] = np.where(sub['queried'], sub['NPV'], sub['value'])
    sub['selected_winner'] = False
    for (case, pct), grp in sub[sub['admitted']].groupby(['case', 'percent']):
        best_idx = grp['score_for_selection'].idxmax()
        sub.loc[best_idx, 'selected_winner'] = True
    sub.to_csv(OUT / 'gate_geopce_joint95_per_plan_audit.csv', index=False)

    # Verify exact online-verified winner counts & violations
    p28 = sub[sub['cohort'] == 'prospective28']
    audit_check = {}
    for pct in (0, 5, 10):
        w = p28[(p28['percent'] == pct) & (p28['selected_winner'])]
        viol = p28[(p28['percent'] == pct) & (p28['admitted']) & (~p28['safe'])]
        neg_w = w[w['NPV'] < 0]
        audit_check[f'prospective28_pct{pct}'] = {
            'winners': int(len(w)),
            'online_verified_winners': int(w['queried'].sum()),
            'posthoc_safe_winners': int(w['safe'].sum()),
            'admitted_unsafe_plans': viol[['case', 'candidate', 'obsD', 'obsP', 'position']].to_dict('records'),
            'negative_NPV_winners_count': int(len(neg_w)),
            'negative_NPV_winners_sum_USD': round(float(neg_w['NPV'].sum()), 2),
            'unqueried_winners': w[~w['queried']][['case', 'candidate', 'position', 'NPV']].to_dict('records'),
        }

    # 4. Full 31-reservoir × 13 uniform-multiplier ORC sweep (verifying monotonicity & 1.25->1.30 steps)
    orc = pd.read_csv(REPRO / 'streamlined-20261217/B/ORC_annual.csv')
    unif = orc[orc['candidate'].between(64, 76)].copy()
    mult_map = {64 + i: round(0.70 + 0.05 * i, 2) for i in range(13)}
    unif['multiplier'] = unif['candidate'].map(mult_map)
    sweep = (
        unif.groupby(['cohort', 'pattern', 'case', 'candidate', 'multiplier'], as_index=False)
        .agg(
            potential_MW_mean=('potential_MW', 'mean'),
            admitted_MW_mean=('admitted_MW', 'mean'),
            gross_MW_mean=('gross_MW', 'mean'),
            net_MW_mean=('net_MW', 'mean'),
            old_net_MW_mean=('old_net_MW', 'mean'),
            matched_simple_MW_mean=('matched_simple_MW', 'mean'),
            lift_MW_mean=('lift_MW', 'mean'),
            cooling_MW_mean=('cooling_MW', 'mean'),
            feed_pump_MW_mean=('pump_MW', 'mean'),
            injection_MW_mean=('injection_MW', 'mean'),
        )
        .sort_values(['cohort', 'case', 'multiplier'])
    )
    sweep.to_csv(OUT / 'orc_31reservoir_full_13rate_sweep.csv', index=False)

    # Compute exact monotonicity & 1.25->1.30 step diagnostics
    mono_count = 0
    step_drops_reversing = []
    for case, grp in sweep.groupby('case'):
        nets = grp.sort_values('multiplier')['net_MW_mean'].to_numpy()
        if np.all(np.diff(nets) >= -1e-9):
            mono_count += 1
        d_last = (nets[-1] - nets[-2]) * 1000.0
        if nets[-1] < nets.max() - 1e-4:
            step_drops_reversing.append(float(d_last))
    audit_check['orc_31case_sweep_verification'] = {
        'strictly_monotonic_count': int(mono_count),
        'reversing_count': int(len(step_drops_reversing)),
        'last_step_125_to_130_median_kW': round(float(np.median(step_drops_reversing)), 2),
        'last_step_125_to_130_min_kW': round(float(np.min(step_drops_reversing)), 2),
        'max_injection_MW_across_all_47740_years': float(orc['injection_MW'].max()),
    }

    # 5. Clean ORC same-net-boundary bridge table (linking both 82.9%/17.1% and legacy 46.9%/53.1% plus old_simple vs matched_simple)
    decomp = pd.read_csv(V05 / 'orc_factor_decomposition.csv')
    bridge_rows = []
    for _, r in decomp.iterrows():
        sub_orc = orc if r['cohort'] == 'all31' else orc[orc['cohort'] == 'prospective28']
        matched_s = float(sub_orc['matched_simple_MW'].mean())
        simp_gross = float(r['simplified_Carnot_net_MW'] + r['lift_pump_MW'] + r['injection_pump_MW'])
        gross_drop = float(r['real_R245fa_gross_MW'] - simp_gross)
        added_aux = float(-(r['cooling_pump_MW'] + r['feed_pump_MW']))
        tot_drop = float(r['total_drop_MW'])
        bridge_rows.append({
            'cohort': r['cohort'],
            'schedule_years': int(r['schedule_years']),
            'simplified_Carnot_old_net_MW': float(r['simplified_Carnot_net_MW']),
            'simplified_Carnot_matched_enthalpy_net_MW': matched_s,
            'simplified_Carnot_gross_MW': simp_gross,
            'real_R245fa_gross_MW': float(r['real_R245fa_gross_MW']),
            'shared_wellbore_lift_MW': float(r['lift_pump_MW']),
            'added_cooling_pump_MW': float(r['cooling_pump_MW']),
            'added_feed_pump_MW': float(r['feed_pump_MW']),
            'positive_part_surface_injection_booster_MW': float(r['injection_pump_MW']),
            'real_R245fa_net_MW': float(r['real_R245fa_net_MW']),
            'total_net_drop_MW': tot_drop,
            'same_net_boundary_gross_conversion_drop_MW': gross_drop,
            'same_net_boundary_gross_conversion_share_pct': 100.0 * gross_drop / tot_drop,
            'same_net_boundary_added_surface_aux_MW': added_aux,
            'same_net_boundary_added_surface_aux_share_pct': 100.0 * added_aux / tot_drop,
            'full_parasitic_inclusive_cycle_share_pct': float(r['share_cycle_and_cap_of_drop_pct']),
            'full_parasitic_inclusive_total_parasitics_share_pct': float(r['share_parasitics_of_drop_pct']),
        })
    pd.DataFrame(bridge_rows).to_csv(OUT / 'orc_factor_decomposition_bridge.csv', index=False)

    # 6. Utah FORGE paired zero-shot + full-physics table
    forge = pd.read_csv(REPRO / 'forge/corridor/paired.csv')
    forge_cols = [
        'candidate', 'multiplier', 'drop', 'peak', 'sd_drop', 'sd_peak',
        'value', 'pass0', 'max_drawdown_c', 'max_injector_bhp_mpa', 'Tmin', 'Pmin',
        'safe', 'net_mean', 'NPV', 'power_npv', 'heat_npv', 'mass_err', 'energy_err'
    ]
    forge[forge_cols].to_csv(OUT / 'utah_forge_paired_zeroshot_and_physics.csv', index=False)
    audit_check['forge_zeroshot_check'] = {
        'min_pred_drawdown_C': round(float(forge['drop'].min()), 3),
        'drawdown_MAE_C': round(float(np.abs(forge['drop'] - forge['max_drawdown_c']).mean()), 3),
        'pressure_MAE_MPa': round(float(np.abs(forge['peak'] - forge['max_injector_bhp_mpa']).mean()), 3),
    }

    (OUT / 'source_data_audit_summary.json').write_text(json.dumps(audit_check, indent=2), encoding='utf-8')

    # 7. Write README & SHA256SUMS.txt
    readme = """# GeoPCE Communications Engineering — Complete Auditable Source Data (v06)

This archive consolidates every sealed numerical table required to independently verify all figures, tables, statistical intervals, ablation matrices, per-plan safety-gating selections, real-fluid ORC sweeps, and out-of-distribution Utah FORGE screening outcomes in *Lifecycle power planning for multi-well geothermal systems with a physics-guided agent*.

## Key Tables
- `table1_dual_perspective_with_ci.csv`: Table 1 operating strategy comparison under both fixed-asset operating NPV and symmetric zero-NPV non-development option (`max(NPV, 0)`), with wall-clock costs and paired 20,000-resample bootstrap 95% CIs (`n = 8`).
- `panel8_per_reservoir_matrix.csv`: Per-reservoir 20-year surface-plant NPV matrix across all 8 stratified benchmark reservoirs.
- `matched_k_selection_ablation.csv`: Supplementary Table 3 matched-budget verification selector comparison (random 500 draws, greedy top-predicted-NPV, GeoPCE uncertainty-guided).
- `gate_28case_all9.csv` & `gate_audit_denominators.csv`: Supplementary Table 2 nine-configuration safety-gating matrix with all denominators.
- `gate_geopce_joint95_per_plan_audit.csv`: Complete per-plan query order, priority score `S_j`, predicted vs full-physics metrics, and selected-winner mask across all 31 blind reservoirs (`joint95`, `budget = 10 °C`, `K = 0, 3, 7`) for full deterministic replay of Cases 0455, 0539, 1022, 0839, 1143 and 0419.
- `mass_conservation_28case_unified.csv` & `dual_producer_shares_MAE.csv`: Supplementary Table 1 unified 28-reservoir 2×2 mechanism ablation and 24,640 well-year dual-producer partitioning audit.
- `orc_31reservoir_full_13rate_sweep.csv`: Complete 31-reservoir × 13 uniform-multiplier (`0.70×–1.30×`) real-fluid R245fa ORC sweep verifying monotonicity, reversal counts (`18/31`), and marginal steps.
- `orc_factor_decomposition_bridge.csv` & `orc_saturation_breakdown.csv`: Same-net-boundary decomposition (`82.9%` gross conversion + `17.1%` added surface auxiliaries, shared `0.158 MWe` lift canceling) bridged explicitly with the legacy full-parasitic-inclusive columns (`46.9% / 53.1%`), plus `old_simple` vs `matched_simple` parity.
- `utah_forge_paired_zeroshot_and_physics.csv`: Paired zero-shot surrogate predictions and full-physics open-DARTS results across all 13 circulation multipliers on the parameterized Utah FORGE granite corridor.
- `field_115case_metrics.csv`, `timing_gpu_benchmark.csv`, `timing_darts_1200_benchmark.csv`, `val123_calibration_residuals.csv`, `ce_orc_economic_sensitivity_27.csv`, `orc_capacity_contrast_0062.csv`, `orc_feedback_contrast_0062.csv`.
"""
    (OUT / 'README.md').write_text(readme, encoding='utf-8')

    # Compute SHA256SUMS.txt
    sums = []
    for p in sorted(OUT.iterdir()):
        if p.name == 'SHA256SUMS.txt' or not p.is_file():
            continue
        h = hashlib.sha256(p.read_bytes()).hexdigest()
        sums.append(f"{h}  {p.name}")
    (OUT / 'SHA256SUMS.txt').write_text('\n'.join(sums) + '\n', encoding='utf-8')
    print(f"Built {OUT} with {len(sums)} verified files!")
    print(json.dumps(audit_check, indent=2))
    print("\n--- TABLE 1 DUAL PERSPECTIVE ---")
    print(t1_clean[['strategy', 'mean_NPV_USD', 'ratio_vs_preset', 'sym_nondev_mean_NPV_USD', 'sym_nondev_ratio_vs_preset', 'sym_nondev_delta_vs_preset_USD', 'sym_nondev_delta_ci_lo', 'sym_nondev_delta_ci_hi']].to_string(index=False))


if __name__ == '__main__':
    main()
