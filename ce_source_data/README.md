# GeoPCE — Complete Auditable Source Data (v06)

This archive contains **28 SHA-256 checksummed files** (`24` CSV tables, `3` JSON records, and this `README.md`) enabling independent clean-environment verification of all quantitative tables, bootstrap confidence intervals, per-plan deterministic safety-constrained planning replays, real-fluid CoolProp R245fa ORC sweeps, mass-conservation ablations, and Utah FORGE screening outcomes in *Lifecycle power planning for multi-well geothermal systems with a physics-guided agent*.

Run `python3 scripts/ce/verify_ce_source_data.py` from any clone of https://github.com/YonganZhang/GeoPCE or extracted `GeoPCE_CE_Source_Data.zip` (requires only Python stdlib, NumPy, and pandas).

## Scope Note
- All numerical tables underlying Table 1, Supplementary Tables 1–3, Figs. 1–5 summary statistics, Supplementary Figs. 1–5, and the Utah FORGE paired sweep are provided directly here.
- Raw multi-gigabyte 3D `open-DARTS` pressure/temperature arrays are omitted for archival compactness and are regenerable from the released geological descriptors (`GeoPCE_Benchmark_Artifacts.zip`) and `open-DARTS` simulation workflow.
- `legacy_empirical_margin_provenance.json` archives the frozen prior empirical baseline (`5.730 °C`, `0.766 MPa`) used as the legacy comparator in Supplementary Table 2, distinct from the current 123-reservoir order-statistic calibration (`val123_calibration_residuals.csv`).
- In `orc_factor_decomposition_bridge.csv`, `same_net_boundary_*` columns (`82.9%` gross conversion + `17.1%` added surface auxiliaries, shared `0.158 MWe` lift canceling) and `full_parasitic_inclusive_*` columns (`46.9% / 53.1%`, reclassifying shared lift into total parasitics) are reported side by side for complete traceability.
