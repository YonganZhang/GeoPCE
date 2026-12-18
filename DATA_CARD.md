# GeoPCE — Dataset & Source Data Card

**Manuscript:** *Lifecycle power planning for multi-well geothermal systems with a physics-guided agent*  
**Target Journal:** *Communications Engineering* (Nature Portfolio)  
**Authors:** Yongan Zhang<sup>1,2</sup>, Junwei Zhang<sup>2,3,*</sup>, Yizheng Li<sup>1,2</sup>, An Gong<sup>4</sup>, Yuntian Chen<sup>2,*</sup> & Zhangxing Chen<sup>2,*</sup>  
**Open Dataset Repository:** [huggingface.co/datasets/ZhangYA9989/GeoPCE-Geothermal-Benchmark](https://huggingface.co/datasets/ZhangYA9989/GeoPCE-Geothermal-Benchmark)

---

## 1. Benchmark Overview

GeoPCE is trained and evaluated on **1,200 heterogeneous 3D single-phase hydrothermal reservoirs** simulated over **20 annual steps** in `open-DARTS` across four multi-well completion patterns (`1+1` doublet, `1+4` five-well, `2+2` staggered dual-producer, and `4+1` five-spot), partitioned strictly by unique geological property fingerprints into:

- **962 training formations** (zero geological overlap with validation/blind splits)
- **123 held-out validation formations** (used strictly prior to blind testing to calibrate one-sided order-statistic safety envelopes)
- **115 held-out blind formations** (3D field accuracy & PDE conservation benchmark)
- **31 multi-well blind formations** (`28` prospective blind + `3` prior benchmark, `77` plans each = `2,387` full-physics 20-year trajectories; `47,740` schedule-years)
- **8 permeability-stratified representative formations** (`4` five-spot + `4` dual-producer, `3` randomized seeds each for Table 1 strategy benchmarking)
- **1 field-parameterized Utah FORGE deep granite corridor** (`13` uniform circulation multipliers paired across zero-shot surrogate and full-physics `open-DARTS`)

---

## 2. Included Source Data Archive (`ce_source_data/`, 28 SHA-256 Verified Files)

| File | Scope |
|---|---|
| `field_115case_metrics.csv` | 115-reservoir blind 3D temperature, pressure, and PDE conservation residual metrics |
| `mass_conservation_28case_unified.csv` | 28-reservoir (`2,156` plans) mechanism comparison crossing Base PCNO / GeoPCE with pore-volume mass conservation |
| `dual_producer_shares_MAE.csv` | 8 dual-producer blind reservoirs (`24,640` well-years) single-well flow and flow-share errors |
| `orc_31reservoir_full_13rate_sweep.csv` | 31-reservoir × 13-rate real-fluid CoolProp R245fa ORC vs. simplified Carnot net power sweep (`403` rows) |
| `orc_capacity_contrast_0062.csv` & `orc_feedback_contrast_0062.csv` | Paired 8 vs. 12 MWth Stodola turbine swallowing area and 6–12 MWth heat-cap mechanism contrasts |
| `ce_orc_economic_sensitivity_27.csv` | 27-scenario economic sensitivity across tariff ($40–$80/MWh), discount rate (3–10%), and pump efficiency (0.60–0.90) |
| `gate_geopce_joint95_per_plan_audit.csv` | Complete `7,161`-row per-plan table enabling from-scratch recomputation of Eqs. (9)–(10) admission, priority score, alternating query order, and winners |
| `gate_28case_all9.csv` & `matched_k_selection_ablation.csv` | 9-configuration safety-envelope comparison and matched-K random vs. greedy vs. uncertainty-guided selection ablation |
| `table1_dual_perspective_with_ci.csv` & `panel8_per_reservoir_matrix.csv` | Table 1 dual-perspective compute, NPV, 20,000-resample paired bootstrap CIs, and LOO ratios |
| `utah_forge_paired_zeroshot_and_physics.csv` | 13-rate paired zero-shot surrogate and full-physics open-DARTS sweep on the Utah FORGE corridor |
| `legacy_empirical_margin_provenance.json` | Provenance record for the frozen prior 123-reservoir empirical margin baseline |
| `SHA256SUMS.txt` | Cryptographic digest manifest across all 28 Source Data files |

## 3. Licensing

- Benchmark datasets & Source Data: **CC-BY-4.0**
- Code & verification scripts: **MIT License**
