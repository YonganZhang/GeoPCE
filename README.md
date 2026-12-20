<p align="center">
  <img src="assets/banner_hero.svg" width="100%" alt="GeoPCE: A physics-guided agent for twenty-year geothermal power planning.">
</p>

<p align="center">
  <a href="https://yonganzhang.github.io/GeoPCE/"><img src="https://img.shields.io/badge/Interactive-Project_Portal-0E7490?style=for-the-badge&logo=googlechrome&logoColor=white" alt="Project Website"></a>
  <a href="https://yonganzhang.github.io/GeoPCE/assets/geopce-explainer.mp4"><img src="https://img.shields.io/badge/1080p-Explainer_Video-A63A2B?style=for-the-badge&logo=youtube&logoColor=white" alt="Video"></a>
  <a href="https://huggingface.co/datasets/ZhangYA9989/GeoPCE-Geothermal-Benchmark"><img src="https://img.shields.io/badge/Hugging_Face-Source_Data_%26_Weights-FFD21E?style=for-the-badge&logo=huggingface&logoColor=black" alt="Hugging Face"></a>
  <a href="REPRODUCE.md"><img src="https://img.shields.io/badge/Clean_Verifier-7%2C161_Rows_Pass-176B5B?style=for-the-badge&logo=pytest&logoColor=white" alt="Source Data Verifier"></a>
</p>

<p align="center">
  <img src="https://img.shields.io/badge/Journal-Communications_Engineering-1E293B?style=flat-square" alt="Communications Engineering">
  <img src="https://img.shields.io/badge/Python-3.10+-3776AB?style=flat-square&logo=python&logoColor=white" alt="Python">
  <img src="https://img.shields.io/badge/PyTorch-Neural_Operator-EE4C2C?style=flat-square&logo=pytorch&logoColor=white" alt="PyTorch">
  <img src="https://img.shields.io/badge/CoolProp-R245fa_ORC-0E7490?style=flat-square" alt="CoolProp">
  <img src="https://img.shields.io/badge/License-MIT_%2F_CC--BY--4.0-176B5B?style=flat-square" alt="License">
</p>

<p align="center">
  <strong>English</strong> · <a href="README.zh-CN.md">简体中文</a>
</p>

---

## 🧭 Quick Navigation

<p align="center">
  <a href="#-video-overview">🎬 Video</a> ·
  <a href="#-abstract">📄 Abstract</a> ·
  <a href="#-quick-overview">⚡ Overview</a> ·
  <a href="#-quick-start">🚀 Quick Start</a> ·
  <a href="#-popular-science-qa--animated-flowcharts">🔬 Q&amp;A Flowcharts</a> ·
  <a href="#-results--interactive-proof">📊 Results</a> ·
  <a href="#-faq--troubleshooting">❓ FAQ</a> ·
  <a href="#-repository-structure">🗂️ Structure</a> ·
  <a href="#-citation">📚 Citation</a>
</p>

---

## 🎬 Video Overview

### Research Explainer

<p align="center">
  <a href="https://yonganzhang.github.io/GeoPCE/assets/geopce-explainer.mp4">
    <img src="assets/video_poster_play.png" width="100%" alt="Watch GeoPCE 1080p Communications Engineering Explainer">
  </a>
</p>

---

## 📄 Abstract

Deep geothermal reservoirs offer weather-independent, zero-carbon baseload electricity, yet commercial multi-well development stalls at three cross-system gaps: flow surrogates scramble economic rankings under gentle drawdowns, simplified power formulas miss real-fluid turbine saturation, and surrogate-only search struggles to balance thermal safety with lifecycle return. **GeoPCE** unites a directed thermo-hydraulic neural operator, parameter-free pore-volume mass conservation, a real-fluid `CoolProp` R245fa turbine model, and targeted physical verification across twenty-year horizons. Across blind heterogeneous formations, GeoPCE accelerates three-dimensional forecasting **321× as an ensemble** (**963× per single model**), cuts multi-well flow error **over tenfold** to restore mean value-ranking correlation to **0.941** (`0.934` decoupled), exposes a prevalent **net-power reversal across 58.1% (18/31) of blind formations**, and adds roughly **~$300k per reservoir** over preset multi-stage scheduling—doubling fixed-pattern dispatch value (**2.05×**), lifting symmetric pre-investment mean value to **1.52×**, and raising median value to **2.32×**.

---

## ⚡ Quick Overview

| Icon | Core Contribution |
|---|---|
| 🌊 | **Directed Thermo-Hydraulic Neural Operator**: Routes Darcy velocity and cumulative advective sweep unidirectionally from pressure into upwind thermal fronts (`1.50%` temperature & `0.40%` pressure error across `115` blind reservoirs). |
| ⚖️ | **Near-Well Distortion & Pore-Volume Mass Closure**: Shows how gentle `0.25 MPa` drawdowns collapse raw value rankings near zero (`-0.023 / 0.047`), while parameter-free pore-volume conservation cuts flow error by `~96%` and removes `~95%` of top-choice selection loss. |
| ⚡ | **Multi-Reservoir Net-Power Reversal Law**: Reveals high-flow net-power drops across `58.1%` (`18/31`) of blind formations under real-fluid R245fa ORC saturation (`-51.1%` vs. Carnot; `37.5%` of candidate plans turning NPV-negative), establishing a turbine-area and injection co-design rule. |
| 🛡️ | **Transferable Physics-Verified Planning**: Pairs validation-calibrated quantile safety envelopes with targeted verification of `<10%` (`3–7`) candidates to keep every selected plan within physical operating limits, double benchmark dispatch value (`2.05×`), and flag severe domain shift on Utah FORGE. |

---

## 🚀 Quick Start

```bash
# 1. Clone the repository
git clone https://github.com/YonganZhang/GeoPCE.git && cd GeoPCE

# 2. Verify all 28 SHA-256 checksummed files (24 CSV tables, 3 JSON records and README), Table 1 CIs, and 7,161 Eq.(9)-(10) rows (< 5 s, CPU)
python3 scripts/ce/verify_ce_source_data.py --data-dir ce_source_data

# 3. Run the self-contained Code Ocean reproducibility capsule (23/23 invariant tests + offline smoke)
bash code_ocean_capsule/code/run

# 4. Run the live L4 portal locally (real CoolProp 8.1.0 R245fa + 42.86M seed-7 EMA neural operator)
python3 scripts/ce/demo_server.py
```

Minimal Python example querying the standalone real-fluid `CoolProp` R245fa off-design sliding-pressure ORC module:

```python
import sys
sys.path.insert(0, "scripts/ce")
from core.orc import dispatch

# Evaluate a 158 °C produced brine stream across 8 MWth vs. 12 MWth Stodola turbine ratings
res_8mw  = dispatch([158.0], [65.0], [28.0], cap=8.0,  rating=8.0)
res_12mw = dispatch([158.0], [65.0], [28.0], cap=12.0, rating=12.0)
print(f"8 MWth plant cycle net:  {res_8mw['cycle_MW'][0]:.3f} MWe (admitted {res_8mw['admitted_MW'][0]:.2f} MWth)")
print(f"12 MWth plant cycle net: {res_12mw['cycle_MW'][0]:.3f} MWe (admitted {res_12mw['admitted_MW'][0]:.2f} MWth)")
```

---

## 🔬 Popular-Science Q&A & Animated Flowcharts

### Q1 · How does GeoPCE bridge pore-scale physics to twenty-year grid value?

<p align="center">
  <img src="assets/overview_flow.svg" width="100%" alt="GeoPCE cross-system workflow">
</p>

Pressure equilibrates elliptically across the entire formation while cold water advances directionally along high-permeability streaks. GeoPCE mirrors that physical asymmetry by passing detached Darcy velocity unidirectionally into the thermal head, closing whole-reservoir mass balance via pore-volume density storage, pricing electricity through a real-fluid R245fa turbine, and verifying only the most informative near-limit plans in `open-DARTS`.

### Q2 · Why do accurate 3D surrogates fail valuation, and why can more heat cut net power?

<p align="center">
  <img src="assets/discovery_flow.svg" width="100%" alt="Mass conservation and net-power reversal">
</p>

Under gentle `0.25 MPa` production drawdowns, tiny near-well pressure errors distort local Peaceman inflow by over `20%` and scramble economic rankings until parameter-free pore-volume conservation restores flow accuracy by over an order of magnitude (`ρ > 0.94`). Downstream, once wellhead heat saturates the `8 MWth` plant ceiling while pumping work keeps climbing, `58.1% (18/31)` of blind reservoirs lose net electricity (`-51.1%` vs. Carnot; `37.5%` of candidate plans turning NPV-negative) unless sliding-pressure turbine flow area expands in concert.

### Q3 · How much value does minimal physical verification unlock over surrogate-only search?

<p align="center">
  <img src="assets/results_flow.svg" width="100%" alt="GeoPCE strategy value ladder">
</p>

Expanding zero-simulation surrogate search sixfold (`480` evaluations) barely moves non-fallback reservoir returns (`< USD 400`). Spending just `3` or `7` targeted `open-DARTS` simulations (`4.2%–9.4%` of full-grid compute) recovers falsely rejected formations, keeps every selected plan within physical operating limits, adds roughly `~$300k` per reservoir over preset scheduling, doubles fixed-pattern dispatch value (`2.05×`), raises pre-investment mean value to `1.52×`, and lifts median value to `2.32×`.

---

## 📊 Results & Interactive Proof

| Operating Strategy | Surrogate Evals | Key Physical Sims | Est. Wall-Clock (s) | Dispatch Mean NPV (kUSD) | Dispatch Gain vs. Preset | Pre-Investment Mean NPV (kUSD) | Cohort Median NPV (kUSD) |
|---|---:|---:|---:|---:|---:|---:|---:|
| Preset multi-stage scheduling | 0 | 0 | 0 | 290 | `1.00×` (ref.) | 486 | 423 (`1.00×`) |
| Surrogate-only static planning | 77 | 0 | 34 | 429 | `1.48×` (`+138`) | 577 (`1.19×`) | 601 |
| Rolling feedback control (surrogate) | 480 | 0 | 213 | 464 | `1.60×` (`+174`) | 609 (`1.25×`) | 604 |
| Surrogate-only open-loop planning | 480 | 0 | 213 | 466 | `1.61×` (`+176`) | 611 (`1.26×`) | 604 |
| **Physics-verified planning (3 sims)** | **77** | **3** | **458** | **584** | **`2.01×` (`+293`)** | **728 (`1.50×`)** | **951 (`2.25×`)** |
| **Physics-verified planning (7 sims)** | **77** | **7** | **1,024** | **594** | **`2.05×` (`+304`)** | **739 (`1.52×`)** | **981 (`2.32×`)** |
| 77-plan static grid upper bound | 0 | 77 | 10,888 | 598 | `2.06×` (`+307`) | 742 (`1.53×`) | 995 (`2.35×`) |

*Note: All surrogate-derived strategies share the 77-plan static pre-screening anchor (34 s); rolling feedback and open-loop add 213 s of planning-stage surrogate search (480 evaluations; rolling feedback additionally reads annual open-DARTS temperature states during execution).*

<details>
<summary>📈 Expand Mechanism Comparison: Mass Conservation Closure Across 28 Blind Formations (2,156 Plans)</summary>

| Surrogate Variant | Mass Conservation | Min-Annual Flow MAE (kg/s) | Annual-Mean Flow MAE (kg/s) | Mean NPV Rank ρ | Top-Choice Selection Loss (kUSD) | False Infeasibility (of 28) |
|---|---|---:|---:|---:|---:|---:|
| Decoupled Base PCNO | Disabled | 3.75 | 4.08 | 0.047 | 395.9 | 4 |
| Decoupled Base PCNO | Enabled | 0.12 | 0.16 | 0.934 | 22.9 | 4 |
| GeoPCE coupled operator | Disabled | 3.75 | 3.95 | -0.023 | 523.5 | 2 |
| **GeoPCE coupled operator** | **Enabled** | **0.13** | **0.16** | **0.941** | **21.5** | **2** |

</details>

<details>
<summary>🖼️ Expand Publication Figures (Main Figs. 1–5 &amp; Supplementary Fig. 1 Architecture)</summary>

- **Supplementary Fig. 1 (Architecture + Editable PPTX)**: [`figures/supp_fig1_architecture.png`](figures/supp_fig1_architecture.png) · [`figures/Supplementary_Fig_1_architecture.pptx`](figures/Supplementary_Fig_1_architecture.pptx)
- **Fig. 1 (20-yr 3D Field Fidelity)**: [`figures/fig1_field.png`](figures/fig1_field.png)
- **Fig. 2 (115-Reservoir Benchmark)**: [`figures/fig2_benchmark.png`](figures/fig2_benchmark.png)
- **Fig. 3 (Multi-Well Cold-Front Control)**: [`figures/fig3_control.png`](figures/fig3_control.png)
- **Fig. 4 (Heat Growth vs. Power Saturation)**: [`figures/fig4_distributions.png`](figures/fig4_distributions.png)
- **Fig. 5 (Heating vs. Power Pareto Divergence)**: [`figures/fig5_pareto.png`](figures/fig5_pareto.png)

</details>

---

## ❓ FAQ & Troubleshooting

- **How do I verify all published tables and audits without a GPU?** Run `python3 scripts/ce/verify_ce_source_data.py --data-dir ce_source_data`. It uses only the Python standard library, NumPy, and pandas to verify all 28 SHA-256 checksums, Table 1 bootstrap CIs, all 7,161 Eq. (9)–(10) rows, the 31-reservoir ORC sweep, and Utah FORGE parity in under 5 seconds.
- **How do I test the live CoolProp R245fa solver and trained neural operator interactively?** Install dependencies (`conda env create -f environment.yml`) and run `python3 scripts/ce/demo_server.py`, then open `http://127.0.0.1:8765/`. The local server executes live `CoolProp 8.1.0` R245fa sweeps, exact `7,161`-row Eqs. (9)–(10) verification, and real `42.86M`-parameter `geopce_v31_seed7` EMA forward passes (auto-cached from Hugging Face with SHA-256 checks). The static GitHub Pages site at [`yonganzhang.github.io/GeoPCE`](https://yonganzhang.github.io/GeoPCE/) automatically serves the verified offline `ce_site_data.json` bundle with zero 404 errors.
- **Where are the trained model weights?** All three trained GeoPCE seed checkpoints and benchmark archives are openly hosted on Hugging Face at [`ZhangYA9989/GeoPCE-Geothermal-Benchmark`](https://huggingface.co/datasets/ZhangYA9989/GeoPCE-Geothermal-Benchmark).

---

## 🗂️ Repository Structure

| Path | Contents |
|---|---|
| `src/geopce/` | Directed thermo-hydraulic neural operator (`PCNO_Model_4D`) & pore-volume mass-conservation projection (`V_p`) |
| `scripts/ce/core/orc.py` | Standalone `CoolProp` `HEOS` R245fa off-design sliding-pressure ORC solver |
| `scripts/ce/verify_ce_source_data.py` | Clean-environment zero-hardcoded-path verifier (`28` SHA-256 files & `7,161` Eq. 9–10 rows) |
| `scripts/ce/demo_server.py` | Live `L4` local inference server (`/api/samples`, `/api/run-input-file`, `/api/orc-simulate`, `/api/plan-verify`, `/api/operator-probe`) |
| `scripts/ce/input_files.py` | Standardized `.json` scenario & 20-year `.csv` schedule parser/validator powering the interactive file-upload workbench |
| `docs/assets/samples/` | Six downloadable/uploadable benchmark input files (`01`–`05` `.json` scenarios + `06` 20-year `.csv` schedule) |
| `scripts/ce/live_operator.py` | SHA-256 verified `42.86M` `geopce_v31_seed7` EMA neural-operator & pore-volume closure loader |
| `code_ocean_capsule/` | Self-contained reproducibility capsule (`bash code/run`, `23/23` tests + offline smoke) |
| `ce_source_data/` | Complete 28 SHA-256 checksummed files (24 CSV tables, 3 JSON records and README) in the *Communications Engineering* Source Data archive |
| `docs/` | Bilingual interactive project portal published at `https://yonganzhang.github.io/GeoPCE/` |
| `figures/` | Publication-grade Main Figs. 1–5, Supplementary Figs. 1–5, and editable `Supplementary_Fig_1_architecture.pptx` |
| `tests/` | Core physical & mathematical invariant tests (`pytest`) |

---

## 📄 Paper & Resources

- **Interactive Project Portal**: [https://yonganzhang.github.io/GeoPCE/](https://yonganzhang.github.io/GeoPCE/)
- **1080p Research Explainer Video**: [https://yonganzhang.github.io/GeoPCE/assets/geopce-explainer.mp4](https://yonganzhang.github.io/GeoPCE/assets/geopce-explainer.mp4)
- **Open Dataset & Trained Checkpoints (Hugging Face)**: [https://huggingface.co/datasets/ZhangYA9989/GeoPCE-Geothermal-Benchmark](https://huggingface.co/datasets/ZhangYA9989/GeoPCE-Geothermal-Benchmark)
- **Reproducibility & Data Card**: [`REPRODUCE.md`](REPRODUCE.md) · [`DATA_CARD.md`](DATA_CARD.md)

---

## 📚 Citation

```bibtex
@misc{zhang2026geopce,
  title   = {Lifecycle power planning for multi-well geothermal systems with a physics-guided agent},
  author  = {Zhang, Yongan and Zhang, Junwei and Li, Yizheng and Gong, An and Chen, Yuntian and Chen, Zhangxing},
  year    = {2026},
  note    = {Preprint / Manuscript prepared for Communications Engineering},
  url     = {https://github.com/YonganZhang/GeoPCE}
}
```

## 📜 License

Code and verification scripts are released under the [MIT License](LICENSE) (with upstream reservoir-stencil utilities in `src/geopce/physics.py` retaining their original GPL-3.0 attribution). Benchmark artifacts and Source Data are released under **CC-BY-4.0**.
