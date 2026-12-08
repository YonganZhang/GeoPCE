# GeoPCE Geothermal Reservoir Benchmark — Data Card

**Manuscript:** *A physics-coupled neural operator agent for autonomous lifecycle geothermal resource development*  
**Authors:** **Yongan Zhang**<sup>1,2</sup>, **Junwei Zhang**<sup>2,3,\*</sup>, **Yizheng Li**<sup>1,2</sup>, **Yuntian Chen**<sup>2,\*</sup>, **Zhangxing Chen**<sup>2,\*</sup>  
**Affiliations:**  
<sup>1</sup> State Key Laboratory of Climate Resilience for Coastal Cities, Department of Building Environment and Energy Engineering, The Hong Kong Polytechnic University, Hong Kong, China  
<sup>2</sup> Zhejiang Key Laboratory of Industrial Intelligence and Digital Twin, Eastern Institute of Technology, Ningbo, China  
<sup>3</sup> University of Chinese Academy of Sciences, Beijing, China  
<sup>\*</sup> Corresponding authors · **Funding:** None  
**Dataset License:** Creative Commons Attribution 4.0 International (`CC-BY-4.0`)  
**Public Hosting:** [Hugging Face Benchmark Repository](https://huggingface.co/datasets/ZhangYA9989/GeoPCE-Geothermal-Benchmark) · [GitHub Source Repository](https://github.com/YonganZhang/GeoPCE)

---

## 1. Benchmark Scope & Four Core Scientific Anchors

The **GeoPCE Geothermal Reservoir Benchmark** provides zero-leakage three-dimensional hydrothermal evaluation slices, validation safety-envelope calibrations, `10,000`-plan multi-well design-space logs, and `30` independent twenty-year full-physics `open-DARTS` verification replays supporting four core scientific advances:

1. **Physics-coupled neural operator** (物理耦合神经算子)
2. **Agent-driven multi-well policy optimization** (智能体多井策略优化)
3. **Breakthrough-resistant dynamic control** (抗热突破动态调控)
4. **Geology-adaptive control principles** (地质适配调控规律)

---

## 2. Corpus Provenance & Cryptographic Zero-Leakage Split Protocol

- **Full-Physics Simulator:** Single-phase three-dimensional non-isothermal Darcy porous-media simulations executed in `open-DARTS` on an `80 × 80 × 5` hexahedral finite-volume grid across `20` annual reporting steps (`t ∈ {1, ..., 20}` years).
- **Geological & Operational Diversity (`1,200` Realizations):**
  - Reservoir top depth: `1,700` to `3,400 m`; gross thickness: `150` to `300 m`.
  - Multi-well completion layouts: `1+1` doublets, `1+4` five-well arrays, `2+2` staggered arrays, and `4+1` five-spot arrays.
  - Injection schedules: constant pre-commissioning rates, three-stage stepped schedules, and annually modulated trajectories within `[0.70, 1.30]` of nominal per-injector rates.
- **18-Channel Four-Dimensional Input Tensor $\mathbf{X}$:** Encodes reservoir top depth, cell thickness, rock heat capacity, rock thermal conductivity, initial pore pressure $P_{\mathrm{ini}}(\mathbf{x})$, initial temperature $T_{\mathrm{ini}}(\mathbf{x})$, heterogeneous permeability $k(\mathbf{x})$, porosity $\phi(\mathbf{x})$, Euclidean distance-to-well maps, active injector/producer perforation masks, annual injection flow rates, reinjection temperatures, and producer bottom-hole pressure setpoints.
- **Cryptographic Fingerprint Isolation:** Realizations are grouped strictly by SHA-256 cryptographic digests of their three-dimensional permeability $k(\mathbf{x})$ and porosity $\phi(\mathbf{x})$ fields before partitioning, guaranteeing zero geological overlap across splits:
  - **Training Split:** `962` reservoirs
  - **Validation & Safety-Calibration Split:** `123` held-out reservoirs
  - **Sealed Blind Test Split:** `115` strictly sealed unseen reservoirs

---

## 3. Surface Thermodynamic & Economic Benchmark Specification

All lifecycle evaluations sitting downstream of the parameter-free whole-reservoir pore-volume mass projection ($V_p$) share fixed physical and financial parameters so policy comparisons isolate subsurface physics and multi-well control rather than tariff arbitrage:

| Parameter | Locked Value | Physical / Economic Role |
| :--- | :---: | :--- |
| **ORC Reference Unit Capacity** | `8 MWth` | Surface organic Rankine cycle nominal thermal rating |
| **Ambient Heat-Sink Temperature** | `25 °C` | Condenser cold-end reference temperature |
| **Carnot Efficiency Fraction** | `0.50` | Exergetic conversion factor with quadratic part-load correction |
| **Circulation Pump Efficiency** | `0.75` | Hydraulic-to-electrical parasitic injection & production pump efficiency |
| **Wellbore Fluid Thermodynamics** | `IAPWS-IF97` | Step-wise liquid water-steam integration along wellbore depth |
| **Minimum Wellhead Temperature** | `100 °C` | Single-phase liquid operation floor (`P_wf >= 8 MPa`) |
| **Engineering Redline Ceilings** | `10 °C` / `35 MPa` | Max worst-producer thermal drawdown / max peak injector BHP |
| **Calibrated Safety Margins (`n = 123`)** | `+5.73 °C` / `+0.77 MPa` | Worst-case validation underprediction buffers ($\delta_{\Delta T}, \delta_P$) |
| **Benchmark Energy Tariffs & Discount** | `35` / `60 USD/MWh` · `7%` | Fixed heat / electricity tariffs and annual discount rate |

---

## 4. Archive Directory Schema & File Descriptions

### 4.1 `blind_benchmark/` — 115-Reservoir Blind Evaluation & Cross-Solver Audit
- `blind_geology_115.csv` — Geological descriptors (depth, thickness, mean/percentile permeability, porosity, well layout, schedule class) and SHA-256 geological fingerprints across all `115` sealed blind reservoirs.
- `seed_{7,19,31}_base.tsv` & `seed_{7,19,31}_geopce_v31.tsv` — Per-seed paired blind evaluations for decoupled `Base PCNO` and `GeoPCE` across overall volume (Years `1–20`), near-well cold-viscosity cones, top-decile high-permeability channels, late-time breakthrough windows (Years `15–20`), and scaled 3D mass/energy PDE conservation residuals.
- `table1_blind_summary.csv` — Aggregated three-seed EMA ensemble metrics reproducing **Table 1** of the manuscript (`1.502%` vs. `1.567%` T MRE, `0.137` vs. `0.150 MPa` near-well P RMSE, `−19.9%` mass residual, `−16.1%` energy residual).
- `cmg_external_transfer.tsv` — Zero-shot and 18-parameter affine calibration stress audit across `24` external `CMG-STARS` realizations (porosities down to `1.37%`, randomized well coordinates, distinct two-phase wellbore discretizations), documenting why cross-simulator transfer requires local Peaceman inflow-kernel adaptation rather than scalar output shifting.

### 4.2 `design_space_10000/` — 10,000-Plan Exploration, Phase Grid & Safety Envelope
- `lifecycle_static_schemes_10000.csv` — `10,000` multi-well Latin-hypercube static schedules (`5,000` on channelized `4+1` Blind Case `0675`; `5,000` on buffered tight-zone `2+2` Blind Case `0062`) with predicted drawdown, peak BHP, parasitic pumping ratio, LCOH, LCOE, heat NPV, and power NPV.
- `lifecycle_phase_grid_144.csv` — `144`-point dimensionless regime map spanning convective thermal turnover vs. cold-viscosity hydraulic impedance, paired with `24` `open-DARTS` anchor classifications (`22 / 24` match).
- `validation_safety_calibration_123.json` — Frozen three-seed ensemble residual audit across all `123` held-out validation reservoirs establishing $\delta_{\Delta T} = 5.73\,^\circ\mathrm{C}$ and $\delta_P = 0.77\,\mathrm{MPa}$.

### 4.3 `darts_verification_30/` — Full-Physics Twenty-Year Replay Audits
- `lifecycle_darts_strategy_replays_30.csv` — Individual metrics for all `30` independent twenty-year `open-DARTS` full-physics replay simulations (top `5` candidates × `3` policies [`Optimal Static`, `Preset 3-Stage`, `GeoPCE Agent`] × `2` blind benchmark formations [`Case 0675`, `Case 0062`]), confirming `30 / 30` compliance within `10 °C` drawdown and `35 MPa` BHP ceilings.
- `table2_verified_policies_summary.csv` — Policy-level summary ranges matching **Table 2** of the manuscript.

---

## 5. Cryptographic Integrity Manifest (`SHA-256`)

```text
2b05f7f88ef83cfde047f6cdf63dc73136931aa107f8d1047256b91e1a5fde6e  blind_benchmark/blind_geology_115.csv
94de7e4e1884da7bf03caead7392b4a29ed2ff5889e3df6293a6156ba417c470  blind_benchmark/cmg_external_transfer.tsv
9115fdea86736bbcb8d4ab5ab97ddbe95cb2c6b260de96426d023d5bf31ca670  blind_benchmark/seed_7_base.tsv
a363fd9b5e967d6517465855f16fe70c012fb6499c5b6fe0430846a04cb128e4  blind_benchmark/seed_7_geopce_v31.tsv
7d13ec9fa81ae605780e16bc003df417b1ea0b1b6a61f08dd3000d5d48b7dc2a  blind_benchmark/seed_19_base.tsv
4c6b417e0b1a0745e6f5af26f1806243eb1e9673dc87579d05f67cd4f91f2248  blind_benchmark/seed_19_geopce_v31.tsv
a416536a8076060000f17b7d2d94bc0f3d7015cd42b0a96e449f23620126738c  blind_benchmark/seed_31_base.tsv
ea24b0cb6a25e07984b22342f7e6cdb884a12711da85e05e2285045e37ed2374  blind_benchmark/seed_31_geopce_v31.tsv
4533e43da724e39dd29a6a3db591f25ad4f7cbae5830e35de600df55e67cf5e9  blind_benchmark/table1_blind_summary.csv
bb98750b7d34328f5db286bd8701968cc34e56fbceacb737bfeb8e24e671f69f  darts_verification_30/lifecycle_darts_strategy_replays_30.csv
8e3384227f96aca6af0728f785de185ecca53c15ddef010b0535fddc9794434c  darts_verification_30/table2_verified_policies_summary.csv
6ed0a7332c85392c976b884aaf77e38b26ec4cf2693ffff58d4f2a8d2817c4d2  design_space_10000/lifecycle_phase_grid_144.csv
54be0b91db98ff6a0a8ac52bfa09e0b66d3d132147aefa167a096a4b0584583b  design_space_10000/lifecycle_static_schemes_10000.csv
96369be3b6c553a8836ff742c536af0812bbc2aea578fc0a0e618886cd53e72f  design_space_10000/validation_safety_calibration_123.json
```
