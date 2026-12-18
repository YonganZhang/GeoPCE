# GeoPCE Communications Engineering — Complete Auditable Source Data (v06)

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
