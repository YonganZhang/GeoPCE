<div align="center">

# A physics-coupled neural operator agent for autonomous lifecycle geothermal resource development

**GeoPCE** — Unifying four-dimensional thermo-hydraulic neural forecasting with breakthrough-resistant dynamic control for multi-decade heterogeneous geothermal reservoirs

[![Target Journal](https://img.shields.io/badge/Target%20Journal-Petroleum%20Science-0284c7?style=flat-square)](#citation)
[![Project Website](https://img.shields.io/badge/Project%20Website-yonganzhang.github.io%2FGeoPCE-0d9488?style=flat-square&logo=googlechrome&logoColor=white)](https://yonganzhang.github.io/GeoPCE/)
[![Hugging Face Datasets](https://img.shields.io/badge/Hugging%20Face-GeoPCE--Geothermal--Benchmark-f59e0b?style=flat-square&logo=huggingface&logoColor=white)](https://huggingface.co/datasets/ZhangYA9989/GeoPCE-Geothermal-Benchmark)
[![Code Ocean Capsule](https://img.shields.io/badge/Code%20Ocean%20Capsule-23%2F23%20CPU%20Verified-16a34a?style=flat-square&logo=docker&logoColor=white)](https://github.com/YonganZhang/GeoPCE/tree/main/code_ocean_capsule)
[![License](https://img.shields.io/badge/License-MIT%20%2F%20CC--BY--4.0-334155?style=flat-square)](https://github.com/YonganZhang/GeoPCE/blob/main/LICENSE)
[![Author Homepage](https://img.shields.io/badge/Author%20Homepage-yonganzhang.github.io-1d1d1f?style=flat-square)](https://yonganzhang.github.io/)

**Yongan Zhang**<sup>1,2</sup>, **Junwei Zhang**<sup>2,3,\*</sup>, **Yizheng Li**<sup>1,2</sup>, **Yuntian Chen**<sup>2,\*</sup>, **Zhangxing Chen**<sup>2,\*</sup>

<sub>
<sup>1</sup> State Key Laboratory of Climate Resilience for Coastal Cities, Department of Building Environment and Energy Engineering, The Hong Kong Polytechnic University, Hong Kong, China<br/>
<sup>2</sup> Zhejiang Key Laboratory of Industrial Intelligence and Digital Twin, Eastern Institute of Technology, Ningbo, China<br/>
<sup>3</sup> University of Chinese Academy of Sciences, Beijing, China<br/>
<sup>\*</sup> Corresponding authors &nbsp;·&nbsp; <strong>Funding:</strong> None
</sub>

</div>

---

<p align="center">
  <img src="docs/assets/fig1.png" alt="Fig. 1 — The GeoPCE framework for autonomous lifecycle geothermal development" width="100%" />
</p>

> **Overview — Fig. 1:** **GeoPCE** bridges fast subsurface physics forecasting and adaptive multi-well management across twenty-year production lifecycles: **a**, Three-dimensional heterogeneous geological properties and surface boundary schedules; **b**, Directed thermo-hydraulic coupled neural operator routing pore-scale Darcy velocity and cumulative sweep unidirectionally from pressure to temperature; **c**, Parameter-free whole-reservoir pore-volume mass-conservation flow projection and organic Rankine cycle surface valuation; **d**, Validation-calibrated dynamic control agent executing multi-well rate reallocation within strict engineering limits.

---

## Core Scientific Contributions

<table>
  <tr>
    <td width="50%" valign="top">
      <h3>01 · Physics-coupled neural operator<br/><sub>物理耦合神经算子</sub></h3>
      <p>Embeds directed four-dimensional Darcy advection and parameter-free whole-reservoir pore-volume mass conservation inside the neural operator at <strong>0.21%</strong> parameter overhead. Achieves <strong>1.50%</strong> temperature error, <strong>0.40%</strong> pressure error, <strong>19.9%</strong> lower mass residual, and <strong>16.1%</strong> lower energy residual across <strong>115</strong> sealed blind 3D reservoirs while sustaining over <strong>1,100-fold</strong> acceleration at <strong>~0.18 s</strong> per twenty-year trajectory and restoring <strong>100%</strong> ordinal NPV ranking agreement.</p>
    </td>
    <td width="50%" valign="top">
      <h3>02 · Agent-driven multi-well policy optimization<br/><sub>智能体多井策略优化</sub></h3>
      <p>Replaces blind random sampling and static pre-commissioning schedules with constrained cross-entropy model predictive control across a <strong>10,000-plan</strong> multi-well design space. Links evolving four-dimensional subsurface pressure and temperature fields directly to wellbore thermodynamics, district heating, and organic Rankine cycle power economics in <strong>28–55 s</strong> per twenty-year policy run on a single workstation GPU.</p>
    </td>
  </tr>
  <tr>
    <td width="50%" valign="top">
      <h3>03 · Breakthrough-resistant dynamic control<br/><sub>抗热突破动态调控</sub></h3>
      <p>Calibrates conservative worst-case thermal drawdown margins of <strong>5.73 °C</strong> and bottom-hole pressure margins of <strong>0.77 MPa</strong> across <strong>123</strong> held-out validation reservoirs to eliminate surrogate boundary optimism. Dynamically reallocates up to <strong>76 of 80</strong> injector well-years in channelized formations to cut peak producer cooling by <strong>19.3%</strong> from <strong>3.27 °C to 2.64 °C</strong> while holding all <strong>30</strong> independent <code>open-DARTS</code> verification replays strictly inside <strong>10 °C</strong> drawdown and <strong>35 MPa</strong> pressure ceilings.</p>
    </td>
    <td width="50%" valign="top">
      <h3>04 · Geology-adaptive control principles<br/><sub>地质适配调控规律</sub></h3>
      <p>Establishes physical criteria governing when dynamic well control yields net lifecycle gains across contrasting formations. Pressure-dipole rotation actively suppresses premature cold-front breakthrough in channelized rock, whereas superlinear cold-viscosity pumping drag caps net electrical output in tighter thermally buffered rock—separating heat-optimal <strong>4.30 $/MWh</strong> LCOH from power-optimal <strong>24.03 $/MWh</strong> LCOE frontiers and rendering staged restraint physically optimal with <strong>0 of 40</strong> unnecessary well-year deviations.</p>
    </td>
  </tr>
</table>

---

## Open-Science Resources

| Resource | Access Link | Scope & Verification Status |
| :--- | :--- | :--- |
| **Interactive Project Website** | [yonganzhang.github.io/GeoPCE](https://yonganzhang.github.io/GeoPCE/) | Full interactive visual gallery of Figs. 1–6, architecture flow, benchmark comparisons, and citation tools |
| **GitHub Source Repository** | [github.com/YonganZhang/GeoPCE](https://github.com/YonganZhang/GeoPCE) | Sanitized `GeoPCE` operator modules, physics conservation kernels, invariant tests, and figure pipelines under MIT License |
| **Hugging Face Datasets** | [ZhangYA9989/GeoPCE-Geothermal-Benchmark](https://huggingface.co/datasets/ZhangYA9989/GeoPCE-Geothermal-Benchmark) | Sealed 115-reservoir blind metrics, 123-case safety calibration, 10,000-plan exploration logs, and 30 `open-DARTS` replays under CC-BY-4.0 |
| **Code Ocean Capsule** | [`code_ocean_capsule/`](https://github.com/YonganZhang/GeoPCE/tree/main/code_ocean_capsule) | Lightweight reproducible compute capsule verified offline on CPU across all `23/23` unit and physics-conservation tests via `bash code/run` |
| **Figshare Static Archive** | *Permanent DOI reserved upon peer review* | Immutable archival benchmark snapshot with cryptographic `SHA256SUMS.txt` manifest |

---

## Key Benchmark Results

### 1. Blind 3D Subsurface Forecasting & Physical Conservation

Evaluated across `115` strictly sealed blind three-dimensional heterogeneous reservoirs using matched three-seed exponential moving average ensembles against full-physics single-threaded `open-DARTS` simulations:

| Evaluation Category | Physical Metric / Diagnostic Slice | Base PCNO | GeoPCE | Improvement |
| :--- | :--- | :---: | :---: | :---: |
| **Blind Temperature MRE** | Overall reservoir volume across Years 1–20 | 1.567% | **1.502%** | **−4.1%** |
| **Blind Temperature MRE** | Near-well high-gradient cold-viscosity cone | 3.25% | **3.08%** | **−5.2%** |
| **Blind Temperature MRE** | Late-time breakthrough window across Years 15–20 | 2.59% | **2.49%** | **−3.9%** |
| **Blind Field RMSE** | Near-well pore pressure in MPa | 0.150 | **0.137** | **−8.9%** |
| **Blind Field RMSE** | High-permeability channel temperature in °C | 3.284 | **3.197** | **−2.7%** |
| **Global PDE Conservation** | Scaled 3D mass-conservation residual | 0.001430 | **0.001145** | **−19.9%** |
| **Global PDE Conservation** | Scaled 3D energy-conservation residual | 1.125 × 10⁻⁵ | **9.431 × 10⁻⁶** | **−16.1%** |
| **Runtime & Parameter Overhead** | Model size and twenty-year trajectory runtime | 42.77M / ~0.18 s | **42.86M / ~0.18 s** | **+0.21% params · >1,100× vs. DARTS** |

### 2. Full-Physics Lifecycle Control Verification

Verified across `30` independent twenty-year full-physics `open-DARTS` replay simulations spanning `Optimal Static`, `Preset 3-Stage`, and `GeoPCE Agent` policies under `10 °C` producer cooling and `35 MPa` peak injector pressure limits:

| Blind Benchmark Formation | Control Policy | Max Drawdown (°C) | Peak BHP (MPa) | Verified LCOH ($/MWh) | Verified LCOE ($/MWh) | Power NPV ($M) | Active Reallocations |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Reservoir 1 · Case 0675 · 4+1 Channeling** | Optimal Static | 3.04–3.27 | 18.07–18.09 | 5.21–5.27 | 34.66–35.21 | **1.67–1.73** | — |
| **Reservoir 1 · Case 0675 · 4+1 Channeling** | Preset 3-Stage | 2.64–2.86 | 18.06–18.08 | 5.35–5.41 | 36.14–36.81 | 1.49–1.57 | — |
| **Reservoir 1 · Case 0675 · 4+1 Channeling** | **GeoPCE Agent** | **2.64–2.86 · −19.3% peak** | **18.06–18.08** | 5.35–5.41 | 36.14–36.81 | 1.49–1.57 | **Up to 76 / 80 well-years** |
| **Reservoir 2 · Case 0062 · 2+2 Tight Zones** | Optimal Static | 0.00 | 21.72–21.78 | 4.32 | **24.03** | **3.55** | — |
| **Reservoir 2 · Case 0062 · 2+2 Tight Zones** | Preset 3-Stage | 0.00–1.08 | 21.79–21.89 | **4.30–4.40** | 24.68–25.17 | 3.28–3.39 | — |
| **Reservoir 2 · Case 0062 · 2+2 Tight Zones** | **GeoPCE Agent** | **0.00–1.08** | **21.79–21.89** | **4.30–4.40** | 24.68–25.17 | 3.28–3.39 | **0 / 40 principled restraint** |

---

## Quick 3-Step Reproduction

### Step 1 — Run the Offline CPU Code Ocean Capsule

Execute all `23` physics-conservation, operator-equivalence, and lifecycle-control unit tests together with the bundled blind-reservoir smoke verification offline on CPU:

```bash
cd code_ocean_capsule && bash code/run
```

### Step 2 — Verify Core Repository Invariants

From the repository root with Python 3.10+ and PyTorch installed:

```bash
OMP_NUM_THREADS=1 PYTHONPATH=src pytest -q \
  tests/test_m2_invariants.py \
  tests/test_v31.py \
  tests/test_lifecycle.py
```

### Step 3 — Reproduce Publication Figures & Benchmark Audits

```bash
# Rebuild hybrid-editable Fig. 1 PPTX and locked quantitative figures Figs. 2–6
OMP_NUM_THREADS=1 PYTHONPATH=src python scripts/build_fig1_final_pptx.py
for n in 2 3 4 5 6; do
  OMP_NUM_THREADS=1 PYTHONPATH=src:scripts python scripts/clone_base_fig${n}.py --mode real
done
```

### Repository Layout

```text
GeoPCE/
├── src/geopce/            # Directed Darcy-coupled U-FNO, pore-volume mass closure, CEM-MPC control agent
├── code_ocean_capsule/    # Self-contained offline CPU capsule passing 23/23 tests via code/run
├── scripts/               # Deterministic publication figure pipelines for Figs. 1–6
├── tests/                 # Mass/energy conservation, causal coupling, and safety-envelope invariant tests
├── docs/                  # Interactive Project Website served via GitHub Pages
└── LICENSE                # MIT License for source code and CC-BY-4.0 notice for benchmark artifacts
```

---

## Citation

If you find **GeoPCE** or the **GeoPCE Geothermal Benchmark** useful in your research, please cite our manuscript:

```bibtex
@article{zhang2026geopce,
  title   = {A physics-coupled neural operator agent for autonomous lifecycle geothermal resource development},
  author  = {Zhang, Yongan and Zhang, Junwei and Li, Yizheng and Chen, Yuntian and Chen, Zhangxing},
  journal = {Petroleum Science},
  year    = {2026},
  url     = {https://github.com/YonganZhang/GeoPCE}
}
```
