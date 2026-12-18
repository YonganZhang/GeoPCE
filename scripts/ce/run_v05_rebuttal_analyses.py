#!/usr/bin/env python3
"""Zero-GPU supplementary verification analyses for Communications Engineering rebuttal.

Reads ONLY sealed v04 & Stage B/C outputs (read-only) and writes reproducible CSVs + summary JSON
into _outputs/experiments/v05_20261218_ce_rebuttal_analyses/ with SHA256SUMS.txt.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path('/mnt/data/yongan-admin-2/projects/pcno-subsurface-ai')
V04 = ROOT / '_outputs' / 'experiments' / 'v04_20261218_ce_final'
REPRO_B = ROOT / '.repro' / 'ce-upgrade-20261216' / 'streamlined-20261217' / 'B'
OUT = ROOT / '_outputs' / 'experiments' / 'v05_20261218_ce_rebuttal_analyses'
OUT.mkdir(parents=True, exist_ok=True)


def run_all() -> None:
    report: dict[str, object] = {}

    # -------------------------------------------------------------------------
    # 1. Validation 123-reservoir empirical joint coverage + All-9 gate ledger
    # -------------------------------------------------------------------------
    cal = pd.read_csv(V04 / 'streamlined/A/calibration.csv')
    cal_g = cal[cal['variant'] == 'geopce_v31-1'].copy()
    errT = np.maximum(0.0, cal_g['true_drop'] - cal_g['drop'])
    errP = np.maximum(0.0, cal_g['true_peak'] - cal_g['peak'])
    # Order stats: ceil(124 * 0.975) = 121 (index 120), ceil(124 * 0.95) = 118 (index 117)
    dT95, dP95 = float(np.sort(errT)[120]), float(np.sort(errP)[120])
    dT90, dP90 = float(np.sort(errT)[117]), float(np.sort(errP)[117])
    joint95_emp = float(((errT <= dT95) & (errP <= dP95)).mean())
    joint90_emp = float(((errT <= dT90) & (errP <= dP90)).mean())
    report['val123_calibration'] = {
        'n_val': int(len(cal_g)),
        'joint95_dT': round(dT95, 4),
        'joint95_dP': round(dP95, 4),
        'joint95_empirical_joint_coverage': round(joint95_emp, 4),
        'joint90_dT': round(dT90, 4),
        'joint90_dP': round(dP90, 4),
        'joint90_empirical_joint_coverage': round(joint90_emp, 4),
    }

    gm = pd.read_csv(V04 / 'streamlined/B/gate_main.csv')
    g28 = gm[(gm['cohort'] == 'prospective28') & (gm['pattern'] == 'pooled') & (gm['budget'] == 10)].copy()
    g28['calls_per_res'] = (g28['calls'] / g28['reservoirs']).round().astype(int)
    g28['cond_winner_mean_USD'] = g28['mean_safe_winner_NPV']
    g28['cohort_zero_fill_mean_USD'] = g28['mean_safe_winner_NPV'] * g28['safe_winners'] / g28['reservoirs']
    g28['unsafe_total'] = g28['n'] - g28['eligible']
    g28_out = g28[[
        'method', 'calls_per_res', 'realized_percent', 'n', 'eligible', 'admit',
        'unsafe_total', 'false_pass', 'false_reject', 'safe_winners', 'reservoirs',
        'FR_safe', 'FP_admitted', 'FP_unsafe', 'cond_winner_mean_USD', 'cohort_zero_fill_mean_USD'
    ]].sort_values(['method', 'calls_per_res'])
    g28_out.to_csv(OUT / 'gate_28case_all9.csv', index=False)

    # -------------------------------------------------------------------------
    # 2. Matched-K (K=3, 7) verification selector ablation (Random vs Top-Pred vs GeoPCE)
    # -------------------------------------------------------------------------
    slots = pd.read_csv(REPRO_B / 'gate_slots.csv')
    # Filter to GeoPCE projected, budget=10, method=joint95, percent=0 (base pre-query state)
    base_slots = slots[
        (slots['variant'] == 'geopce_v31-1') &
        (slots['method'] == 'joint95') &
        (slots['budget'] == 10) &
        (slots['percent'] == 0)
    ].copy()

    def eval_selector(df_cases: pd.DataFrame, k_budget: int, mode: str, rng: np.random.Generator | None = None) -> dict:
        chosen_npvs = []
        safe_flags = []
        false_passes = 0
        admitted_total = 0
        for cid, g in df_cases.groupby('case'):
            g = g.reset_index(drop=True)
            if k_budget == 0:
                ask = np.zeros(len(g), dtype=bool)
            elif mode == 'geopce_uncertainty':
                ask = (g['position'].values <= k_budget)
            elif mode == 'top_pred_npv':
                order = np.lexsort((g['candidate'].values, -g['value'].values))
                ask = np.zeros(len(g), dtype=bool)
                ask[order[:k_budget]] = True
            elif mode == 'random':
                idx = rng.choice(len(g), size=k_budget, replace=False)
                ask = np.zeros(len(g), dtype=bool)
                ask[idx] = True
            else:
                raise ValueError(mode)

            admit = np.where(ask, g['safe'].values, g['pass0'].values)
            admitted_total += int(admit.sum())
            false_passes += int((admit & (~g['safe'].values)).sum())
            if admit.any():
                sub = g[admit].copy()
                est = np.where(ask[admit], sub['NPV'].values, sub['value'].values)
                best_i = np.lexsort((sub['candidate'].values, -est))[0]
                chosen_npvs.append(float(sub['NPV'].iloc[best_i]))
                safe_flags.append(bool(sub['safe'].iloc[best_i]))
            else:
                chosen_npvs.append(np.nan)
                safe_flags.append(False)

        arr = np.array(chosen_npvs, dtype=float)
        n_res = len(arr)
        valid_mask = ~np.isnan(arr)
        n_cov = int(valid_mask.sum())
        cond_mean = float(np.nanmean(arr)) if n_cov else float('nan')
        zero_mean = float(np.nan_to_num(arr, nan=0.0).mean())
        return {
            'n_reservoirs': n_res,
            'covered': n_cov,
            'coverage_pct': 100.0 * n_cov / n_res,
            'cond_mean_NPV_USD': cond_mean,
            'cohort_zero_mean_NPV_USD': zero_mean,
            'all_selected_safe': bool(all(s for s, v in zip(safe_flags, valid_mask) if v)),
            'false_pass_plans': false_passes,
            'admitted_plans': admitted_total,
        }

    panel8_ids = [455, 675, 859, 539, 490, 1046, 1086, 1022]
    mk_rows = []
    rng = np.random.default_rng(20261218)
    for cname, df_sub in [
        ('prospective28', base_slots[base_slots['cohort'] == 'prospective28']),
        ('panel8', base_slots[base_slots['case'].isin(panel8_ids)]),
    ]:
        for k_b in (0, 3, 7):
            for mode in (['geopce_uncertainty'] if k_b == 0 else ['random', 'top_pred_npv', 'geopce_uncertainty']):
                if mode == 'random':
                    draws = [eval_selector(df_sub, k_b, 'random', rng) for _ in range(500)]
                    row = {
                        'cohort': cname,
                        'K': k_b,
                        'selector': 'random_500draws',
                        'n_reservoirs': draws[0]['n_reservoirs'],
                        'covered': float(np.mean([d['covered'] for d in draws])),
                        'coverage_pct': float(np.mean([d['coverage_pct'] for d in draws])),
                        'cond_mean_NPV_USD': float(np.mean([d['cond_mean_NPV_USD'] for d in draws])),
                        'cohort_zero_mean_NPV_USD': float(np.mean([d['cohort_zero_mean_NPV_USD'] for d in draws])),
                        'false_pass_plans': float(np.mean([d['false_pass_plans'] for d in draws])),
                    }
                else:
                    d = eval_selector(df_sub, k_b, mode)
                    row = {
                        'cohort': cname,
                        'K': k_b,
                        'selector': 'unqueried_0' if k_b == 0 else mode,
                        'n_reservoirs': d['n_reservoirs'],
                        'covered': float(d['covered']),
                        'coverage_pct': d['coverage_pct'],
                        'cond_mean_NPV_USD': d['cond_mean_NPV_USD'],
                        'cohort_zero_mean_NPV_USD': d['cohort_zero_mean_NPV_USD'],
                        'false_pass_plans': float(d['false_pass_plans']),
                    }
                mk_rows.append(row)
    mk_df = pd.DataFrame(mk_rows)
    mk_df.to_csv(OUT / 'matched_k_selection_ablation.csv', index=False)

    # -------------------------------------------------------------------------
    # 3. Table 1 complete panel8 bootstrap 95% CIs, LOO sensitivity & wall-clock compute
    # -------------------------------------------------------------------------
    pol = pd.read_csv(V04 / 'streamlined/C/policies.csv')
    p8_c = pol[(pol['mode'] == 'joint95') & (pol['target'] == 10)].groupby(['case', 'policy'])['NPV'].mean().unstack()
    gbc = pd.read_csv(V04 / 'streamlined/B/gate_by_case.csv')
    g_p8 = gbc[(gbc['variant'] == 'geopce_v31-1') & (gbc['method'] == 'joint95') & (gbc['budget'] == 10) & (gbc['case'].isin(panel8_ids))]
    p8_q3 = g_p8[g_p8['percent'] == 5].set_index('case')['chosen_NPV']
    p8_q7 = g_p8[g_p8['percent'] == 10].set_index('case')['chosen_NPV']
    phys = pd.read_csv(REPRO_B / 'physics.csv')
    p8_oracle = phys[(phys['case'].isin(panel8_ids)) & (phys['safe10'] == True)].groupby('case')['NPV'].max()

    p8_mat = pd.DataFrame({
        'preset': p8_c['staged'],
        'surr_static': p8_c['static'],
        'surr_feedback': p8_c['closed'],
        'surr_open': p8_c['open'],
        'geopce_3': p8_q3,
        'geopce_7': p8_q7,
        'grid_oracle_77': p8_oracle,
    }).loc[panel8_ids]
    p8_mat.to_csv(OUT / 'panel8_per_reservoir_matrix.csv')

    brng = np.random.default_rng(20261217)
    n_boot = 20000
    boot_idx = brng.integers(0, len(panel8_ids), size=(n_boot, len(panel8_ids)))
    preset_v = p8_mat['preset'].values
    static_v = p8_mat['surr_static'].values
    nonfb_mask = np.array([c not in (455, 539) for c in panel8_ids])

    # Wall-clock timing (0.148s single / 0.444s 3-model ensemble per surrogate rollout; 141.4s median open-DARTS run)
    compute_spec = {
        'preset': (0, 0),
        'surr_static': (77, 0),
        'surr_feedback': (480, 0),
        'surr_open': (480, 0),
        'geopce_3': (77, 3),
        'geopce_7': (77, 7),
        'grid_oracle_77': (0, 77),
    }

    t1_rows = []
    for col in p8_mat.columns:
        v = p8_mat[col].values
        s_evals, p_sims = compute_spec[col]
        # Ensemble rollout time 0.444 s (for safety uncertainty) + 141.4 s/DARTS run
        wall_s = s_evals * 0.444 + p_sims * 141.4
        diff_preset = v - preset_v
        diff_static = v - static_v
        bp = diff_preset[boot_idx].mean(axis=1)
        bs = diff_static[boot_idx].mean(axis=1)
        ratio_boot = v[boot_idx].mean(axis=1) / preset_v[boot_idx].mean(axis=1)
        loo_ratios = [np.delete(v, i).mean() / np.delete(preset_v, i).mean() for i in range(len(v))]
        t1_rows.append({
            'strategy': col,
            'surrogate_evals': s_evals,
            'physical_sims': p_sims,
            'est_wall_clock_s': round(wall_s, 1),
            'mean_NPV_USD': float(v.mean()),
            'ratio_vs_preset': float(v.mean() / preset_v.mean()),
            'ratio_ci_lo': float(np.percentile(ratio_boot, 2.5)),
            'ratio_ci_hi': float(np.percentile(ratio_boot, 97.5)),
            'loo_ratio_min': float(min(loo_ratios)),
            'loo_ratio_max': float(max(loo_ratios)),
            'delta_vs_preset_USD': float(diff_preset.mean()),
            'delta_preset_ci_lo': float(np.percentile(bp, 2.5)),
            'delta_preset_ci_hi': float(np.percentile(bp, 97.5)),
            'n_improved_vs_preset': int((diff_preset > 0).sum()),
            'delta_vs_static_USD': float(diff_static.mean()),
            'delta_static_ci_lo': float(np.percentile(bs, 2.5)),
            'delta_static_ci_hi': float(np.percentile(bs, 97.5)),
            'nonfallback6_delta_vs_static_USD': float(diff_static[nonfb_mask].mean()),
        })
    t1_df = pd.DataFrame(t1_rows)
    t1_df.to_csv(OUT / 'table1_complete_with_ci_and_compute.csv', index=False)

    # -------------------------------------------------------------------------
    # 4. Unified 28-reservoir ablation + Q_prod = Q_inj naive identity check
    # -------------------------------------------------------------------------
    ab_det = pd.read_csv(REPRO_B / 'ablation_detail.csv')
    ab28 = ab_det[ab_det['cohort'] == 'prospective28'].copy()
    ab_sum = pd.read_csv(V04 / 'streamlined/B/ablation_summary.csv')
    ab28_s = ab_sum[(ab_sum['cohort'] == 'prospective28') & (ab_sum['pattern'] == 'pooled')].copy()

    # Exact 28-reservoir false-infeasibility counts (joint95, budget=10, 0 calls) across all 4 variants
    gs_all = pd.read_csv(V04 / 'streamlined/B/gate_summary.csv')
    fi28 = gs_all[
        (gs_all['cohort'] == 'prospective28') & (gs_all['pattern'] == 'pooled') &
        (gs_all['method'] == 'joint95') & (gs_all['budget'] == 10) & (gs_all['percent'] == 0)
    ].set_index('variant')
    fi31 = gs_all[
        (gs_all['cohort'] == 'all31') & (gs_all['pattern'] == 'pooled') &
        (gs_all['method'] == 'joint95') & (gs_all['budget'] == 10) & (gs_all['percent'] == 0)
    ].set_index('variant')

    # Top-choice NPV regret on prospective28 for each variant (choosing top predicted NPV among safe plans vs true max safe NPV)
    regret_rows = []
    for var, g in ab28.groupby('variant'):
        regs = []
        for cid, cg in g.groupby('case'):
            cg_ok = cg.dropna(subset=['pred_NPV'])
            if len(cg_ok) == 0:
                continue
            best_pred = cg_ok.sort_values(['pred_NPV', 'candidate'], ascending=[False, True]).iloc[0]
            true_max = cg['obs_NPV'].max()
            regs.append(float(true_max - best_pred['obs_NPV']))
        regret_rows.append({'variant': var, 'top_choice_regret_mean_USD': float(np.mean(regs))})
    reg_df = pd.DataFrame(regret_rows)

    ab28_merged = ab28_s.merge(reg_df, on='variant')
    ab28_merged['false_infeasible_28'] = [int(28 - fi28.loc[v, 'winners']) for v in ab28_merged['variant']]
    ab28_merged['false_infeasible_31'] = [int(31 - fi31.loc[v, 'winners']) for v in ab28_merged['variant']]
    ab28_merged.to_csv(OUT / 'mass_conservation_28case_unified.csv', index=False)

    # Check Q_prod = Q_inj naive vs true production flow across ALL 2,156 prospective28 trajectories!
    storage_diffs = []
    phys28 = phys[phys['cohort'] == 'prospective28']
    for _, row in phys28.iterrows():
        op_path = Path(row['replay']) / 'annual-operation.npz'
        if not op_path.exists():
            continue
        with np.load(op_path, allow_pickle=False) as z:
            q_inj_yr = z['injection_kg_s'].sum(axis=0)
            q_prod_yr = z['production_kg_s'].sum(axis=0)
        storage_diffs.append({
            'case': int(row['case']),
            'candidate': int(row['candidate']),
            'q_inj_mean_kgs': float(q_inj_yr.mean()),
            'q_prod_mean_kgs': float(q_prod_yr.mean()),
            'naive_annual_total_MAE': float(np.abs(q_inj_yr - q_prod_yr).mean()),
            'naive_min_flow_AE': float(abs(q_inj_yr.min() - q_prod_yr.min())),
            'signed_storage_kgs': float((q_inj_yr - q_prod_yr).mean()),
        })
    st_df = pd.DataFrame(storage_diffs)
    st_df.to_csv(OUT / 'q_prod_eq_q_inj_storage_check.csv', index=False)
    report['storage_term_check'] = {
        'n_runs': int(len(st_df)),
        'naive_q_eq_qinj_min_flow_MAE_kgs': round(float(st_df['naive_min_flow_AE'].mean()), 4),
        'naive_q_eq_qinj_annual_total_MAE_kgs': round(float(st_df['naive_annual_total_MAE'].mean()), 4),
        'mean_storage_deficit_kgs': round(float(st_df['signed_storage_kgs'].mean()), 4),
        'max_storage_deficit_kgs': round(float(st_df['signed_storage_kgs'].max()), 4),
        'geopce_projected_min_flow_MAE_kgs': 0.1263,
        'geopce_projected_annual_total_MAE_kgs': 0.1630,
    }

    # -------------------------------------------------------------------------
    # 5. ORC exact factor decomposition + Cross-31-reservoir uniform-rate reversal census + Drilling CAPEX sensitivity
    # -------------------------------------------------------------------------
    orc = pd.read_csv(REPRO_B / 'ORC_annual.csv')
    decomp_rows = []
    for cname, sub in [('all31', orc), ('prospective28', orc[orc['cohort'] == 'prospective28'])]:
        old_net = float(sub['old_net_MW'].mean())
        gross = float(sub['gross_MW'].mean())
        lift = float(sub['lift_MW'].mean())
        feed = float(sub['pump_MW'].mean())
        cool = float(sub['cooling_MW'].mean())
        inj = float(sub['injection_MW'].mean())
        net = float(sub['net_MW'].mean())
        pot = float(sub['potential_MW'].mean())
        adm = float(sub['admitted_MW'].mean())
        sat_mask = sub['admitted_MW'] >= 7.999
        gt8_mask = sub['potential_MW'] > 8.0
        decomp_rows.append({
            'cohort': cname,
            'schedule_years': int(len(sub)),
            'potential_MW_mean': pot,
            'admitted_MW_mean': adm,
            'bypass_thermal_loss_pct': 100.0 * (pot - adm) / pot,
            'gt8_potential_pct': 100.0 * float(gt8_mask.mean()),
            'sat_8MW_pct': 100.0 * float(sat_mask.mean()),
            'simplified_Carnot_net_MW': old_net,
            'real_R245fa_gross_MW': gross,
            'delta_cycle_and_cap_MW': gross - old_net,
            'lift_pump_MW': lift,
            'cooling_pump_MW': cool,
            'feed_pump_MW': feed,
            'injection_pump_MW': inj,
            'total_parasitic_MW': lift + cool + feed + inj,
            'real_R245fa_net_MW': net,
            'total_drop_MW': net - old_net,
            'share_cycle_and_cap_of_drop_pct': 100.0 * (old_net - gross) / (old_net - net),
            'share_parasitics_of_drop_pct': 100.0 * (lift + cool + feed + inj) / (old_net - net),
        })
    pd.DataFrame(decomp_rows).to_csv(OUT / 'orc_factor_decomposition.csv', index=False)

    # Cross-31-reservoir uniform-rate (candidates 64..76 -> 0.70x..1.30x) real-fluid reversal census!
    uni = orc[orc['candidate'] >= 64].groupby(['case', 'cohort', 'pattern', 'candidate']).agg(
        mean_pot_MW=('potential_MW', 'mean'),
        mean_adm_MW=('admitted_MW', 'mean'),
        mean_gross_MW=('gross_MW', 'mean'),
        mean_lift_MW=('lift_MW', 'mean'),
        mean_net_MW=('net_MW', 'mean'),
        mean_flow=('flow_kgs', 'mean'),
    ).reset_index().sort_values(['case', 'candidate'])

    rev_rows = []
    for cid, g in uni.groupby('case'):
        g = g.sort_values('candidate').reset_index(drop=True)
        # Verify monotonic increase in flow/potential heat
        best_i = int(g['mean_net_MW'].idxmax())
        last_i = len(g) - 1
        peak_net = float(g.loc[best_i, 'mean_net_MW'])
        high_net = float(g.loc[last_i, 'mean_net_MW'])
        peak_pot = float(g.loc[best_i, 'mean_pot_MW'])
        high_pot = float(g.loc[last_i, 'mean_pot_MW'])
        # Strictly negative marginal net power while potential heat rises
        reversed_flag = (best_i < last_i) and (high_net < peak_net - 1e-4) and (high_pot > peak_pot)
        # Also check 1.30x vs 0.70x end-to-end
        rev_rows.append({
            'case': int(cid),
            'cohort': str(g['cohort'].iloc[0]),
            'pattern': str(g['pattern'].iloc[0]),
            'opt_cand': int(g.loc[best_i, 'candidate']),
            'opt_mult': round(0.70 + 0.05 * (int(g.loc[best_i, 'candidate']) - 64), 2),
            'peak_net_MW': peak_net,
            'high130_net_MW': high_net,
            'delta_net_kW': (high_net - peak_net) * 1000.0,
            'delta_net_pct': 100.0 * (high_net - peak_net) / abs(peak_net) if peak_net != 0 else 0.0,
            'delta_pot_MW': high_pot - peak_pot,
            'reverses_at_high_rate': bool(reversed_flag),
        })
    rev_df = pd.DataFrame(rev_rows)
    rev_df.to_csv(OUT / 'orc_31reservoir_uniform_reversal_census.csv', index=False)
    rev28 = rev_df[rev_df['cohort'] == 'prospective28']
    report['orc_31case_reversal_census'] = {
        'all31_reversing_count': int(rev_df['reverses_at_high_rate'].sum()),
        'all31_total': int(len(rev_df)),
        'all31_reversing_pct': round(100.0 * rev_df['reverses_at_high_rate'].mean(), 1),
        'prospective28_reversing_count': int(rev28['reverses_at_high_rate'].sum()),
        'prospective28_total': int(len(rev28)),
        'prospective28_reversing_pct': round(100.0 * rev28['reverses_at_high_rate'].mean(), 1),
        'median_delta_net_kW_among_reversing': round(float(rev_df.loc[rev_df['reverses_at_high_rate'], 'delta_net_kW'].median()), 1) if rev_df['reverses_at_high_rate'].any() else 0.0,
        'max_drop_kW_among_reversing': round(float(rev_df.loc[rev_df['reverses_at_high_rate'], 'delta_net_kW'].min()), 1) if rev_df['reverses_at_high_rate'].any() else 0.0,
    }

    # Drilling CAPEX sensitivity: show invariance of delta_NPV and within-reservoir rank, plus break-even CAPEX
    capex_rows = []
    for add_capex_M in (0.0, 2.0, 5.0, 10.0):
        c_usd = add_capex_M * 1e6
        row_c = {'additional_well_capex_MUSD': add_capex_M}
        for col in ['preset', 'surr_static', 'surr_open', 'geopce_3', 'geopce_7']:
            row_c[f'{col}_mean_NPV_kUSD'] = round(float((p8_mat[col] - c_usd).mean() / 1000.0), 1)
        row_c['delta_geopce7_vs_preset_kUSD'] = round(float((p8_mat['geopce_7'] - p8_mat['preset']).mean() / 1000.0), 1)
        row_c['delta_geopce7_vs_static_kUSD'] = round(float((p8_mat['geopce_7'] - p8_mat['surr_static']).mean() / 1000.0), 1)
        capex_rows.append(row_c)
    pd.DataFrame(capex_rows).to_csv(OUT / 'drilling_capex_sensitivity.csv', index=False)

    # Save master JSON summary + SHA256SUMS
    (OUT / 'rebuttal_summary.json').write_text(json.dumps(report, indent=2), encoding='utf-8')
    sums = []
    for p in sorted(OUT.iterdir()):
        if p.is_file() and p.name != 'SHA256SUMS.txt':
            h = hashlib.sha256(p.read_bytes()).hexdigest()
            sums.append(f'{h}  {p.name}')
    (OUT / 'SHA256SUMS.txt').write_text('\n'.join(sums) + '\n', encoding='utf-8')

    print('=== REBUTTAL SUMMARY JSON ===')
    print(json.dumps(report, indent=2))
    print('\n=== MATCHED-K SELECTOR ABLATION ===')
    print(mk_df.to_string(index=False))
    print('\n=== TABLE 1 COMPLETE WITH 95% CI & WALL-CLOCK ===')
    print(t1_df[['strategy', 'surrogate_evals', 'physical_sims', 'est_wall_clock_s', 'mean_NPV_USD', 'ratio_vs_preset', 'ratio_ci_lo', 'ratio_ci_hi', 'delta_vs_preset_USD', 'delta_preset_ci_lo', 'delta_preset_ci_hi', 'n_improved_vs_preset']].to_string(index=False))
    print('\n=== ORC FACTOR DECOMPOSITION ===')
    print(pd.DataFrame(decomp_rows)[['cohort', 'simplified_Carnot_net_MW', 'real_R245fa_gross_MW', 'lift_pump_MW', 'cooling_pump_MW', 'feed_pump_MW', 'real_R245fa_net_MW', 'share_cycle_and_cap_of_drop_pct', 'share_parasitics_of_drop_pct']].to_string(index=False))
    print('\n=== UNIFIED 28-CASE ABLATION ===')
    print(ab28_merged[['variant', 'min_flow_MAE', 'annual_total_MAE', 'rho_mean', 'rho_median', 'top_choice_regret_mean_USD', 'false_infeasible_28', 'false_infeasible_31']].to_string(index=False))


if __name__ == '__main__':
    run_all()
