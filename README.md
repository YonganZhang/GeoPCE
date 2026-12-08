<p align="center">
  <img src="assets/logo_animated.svg" width="88%" alt="GeoPCE — Physics-Coupled Neural Operator Agent for Autonomous Lifecycle Geothermal Resource Development" />
</p>

<h1 align="center">A physics-coupled neural operator agent for autonomous lifecycle geothermal resource development</h1>

<p align="center">
  <b>Coupling directed 3D Darcy advection, pore-volume mass closure, and safety-calibrated multi-well control across multi-decade heterogeneous geothermal reservoirs</b>
</p>

<p align="center">
  <a href="https://yonganzhang.github.io/"><b>Yongan&nbsp;Zhang</b></a><sup>1,2</sup>,
  <b>Junwei&nbsp;Zhang</b><sup>2,3,*</sup>,
  <b>Yizheng&nbsp;Li</b><sup>1,2</sup>,
  <b>Yuntian&nbsp;Chen</b><sup>2,*</sup>,
  <b>Zhangxing&nbsp;Chen</b><sup>2,*</sup>
</p>

<p align="center">
  <sub>
    <sup>1</sup> State Key Laboratory of Climate Resilience for Coastal Cities, Department of Building Environment and Energy Engineering, The Hong Kong Polytechnic University, Hong Kong, China<br/>
    <sup>2</sup> Zhejiang Key Laboratory of Industrial Intelligence and Digital Twin, Eastern Institute of Technology, Ningbo, China<br/>
    <sup>3</sup> University of Chinese Academy of Sciences, Beijing, China<br/>
    <sup>*</sup> Corresponding authors &nbsp;·&nbsp; <b>Funding:</b> None
  </sub>
</p>

<p align="center">
  <a href="#citation"><img src="assets/badge_journal.svg" alt="Journal: Petroleum Science" /></a>
  <a href="https://yonganzhang.github.io/GeoPCE/"><img src="assets/badge_website.svg" alt="Project Website: Interactive Portal" /></a>
  <a href="https://github.com/YonganZhang/GeoPCE/releases/download/v1.0.0/geopce-explainer.mp4"><img src="assets/badge_video.svg" alt="1080p Explainer: Watch Film (01:52)" /></a>
  <a href="https://huggingface.co/datasets/ZhangYA9989/GeoPCE-Geothermal-Benchmark"><img src="assets/badge_hf.svg" alt="Hugging Face: Dataset (1,200 Runs)" /></a>
  <a href="https://github.com/YonganZhang/GeoPCE/tree/main/code_ocean_capsule"><img src="assets/badge_capsule.svg" alt="Code Ocean: 23/23 CPU Pass" /></a>
  <a href="https://github.com/YonganZhang/GeoPCE/blob/main/LICENSE"><img src="assets/badge_license.svg" alt="License: MIT / CC-BY-4.0" /></a>
</p>

<p align="center">
  <b>1,200 3D <code>open-DARTS</code> realizations</b> &nbsp;·&nbsp; <b>115 sealed blind reservoirs</b> &nbsp;·&nbsp; <b>10,000-plan multi-well space</b> &nbsp;·&nbsp; <b>30 full-physics 20-yr replays</b> &nbsp;·&nbsp; <b>~0.18 s (&gt;1,100&times; vs. <code>open-DARTS</code>)</b>
</p>

<p align="center">
  <img src="assets/overview.svg" width="100%" alt="How GeoPCE Works: 18-channel 4D inputs feed a directed Darcy-coupled U-FNO, whole-reservoir pore-volume mass closure and ORC valuation, and a safety-calibrated CEM-MPC control agent in ~0.18 s." />
</p>

Full-physics three-dimensional hydrothermal simulators (`open-DARTS`) require `123.5–208.7 s` (`206 s` CPU median) per twenty-year trajectory, whereas conventional decoupled neural surrogates omit internal Darcy advection routing, amplify sub-megapascal Peaceman well-flux noise (`>21%` error), and suffer up to `22.36 °C` thermal collapse under unbuffered schedule optimization. **GeoPCE** unifies four core advances in one `~0.18 s` closed loop:

- **Physics-coupled neural operator:** Gradient-detached `P → T` 3D Darcy velocity and sweep routing (`+0.21%` parameters) cuts 3D mass residuals by **19.9%** and energy residuals by **16.1%** vs. `Base PCNO` while restoring **100%** ordinal NPV rank agreement via parameter-free pore-volume ($V_p$) closure.
- **Agent-driven multi-well policy optimization:** Constrained rolling cross-entropy model predictive control (`CEM-MPC`) searches a **10,000-plan** multi-well space in **~0.5 GPU-h** (vs. `~24 CPU-days` in `open-DARTS`) and completes 20-year closed-loop policy search in **28–55 s**.
- **Breakthrough-resistant dynamic control:** Held-out `123`-reservoir validation buffers (`+5.73 °C`, `+0.77 MPa`) block surrogate boundary exploitation, rotating subsurface pressure dipoles across up to **76 / 80** well-years to cut peak cooling by **19.3%** (`3.27 → 2.64 °C`) with **30 / 30** `open-DARTS` replays safe.
- **Geology-adaptive control principles:** Separates channelized formations that reward active dipole rotation (`6.37 $/MWh` median LCOH) from thermally buffered tight rock where cold-viscosity pumping drag splits heat-optimal (**4.30 $/MWh** LCOH) from power-optimal (**24.03 $/MWh** LCOE) operation with **0 / 40** unnecessary adjustments.

<details>
<summary><b>Four Single-Core Scientific Contributions, Failure-Mode Diagnosis &amp; Publication Architecture (Fig. 1)</b></summary>

<br/>

<p align="center">
  <img src="assets/fig1.png" alt="Fig. 1 — End-to-end GeoPCE framework for autonomous lifecycle geothermal development" width="100%" />
</p>

> **Fig. 1 | End-to-end GeoPCE framework.** **a**, 18-channel four-dimensional reservoir inputs on an `80×80×5` grid across `20` annual steps. **b**, Directed thermo-hydraulic coupled neural operator routing gradient-detached Darcy velocity $\mathbf{v}_{\mathrm{D}}$ and cumulative sweep $S_{\mathrm{cum}}$ unidirectionally from pressure to pre-FFT and post-FFT upwind thermal heads. **c**, Parameter-free whole-reservoir pore-volume mass projection ($V_p$) closing surface flow rates for `IAPWS-IF97` wellbore and `8 MWth` organic Rankine cycle valuation. **d**, Safety-calibrated dynamic control agent executing constrained multi-well policy search.

<table>
  <tr>
    <td width="50%" valign="top">
      <h4>01 · Physics-coupled neural operator<br/><sub>物理耦合神经算子</sub></h4>
      <p>Routes gradient-detached 3D Darcy advection and parameter-free whole-reservoir pore-volume mass conservation inside the operator at only <strong>+0.21%</strong> parameter overhead (<code>42.86M</code> vs. <code>42.77M</code> in <code>Base PCNO</code>). Naive bidirectional mixing leaks sharp thermal fronts back into smooth pressure modes and inflates mass residuals by <code>+75%</code>; one-way detached coupling cuts blind mass residuals by <strong>19.9%</strong> and energy residuals by <strong>16.1%</strong> while sustaining <strong>~0.18 s</strong> inference (<strong>&gt;1,100&times;</strong> vs. <code>206 s</code> DARTS median).</p>
    </td>
    <td width="50%" valign="top">
      <h4>02 · Agent-driven multi-well policy optimization<br/><sub>智能体多井策略优化</sub></h4>
      <p>Replaces blind static sampling across a <strong>10,000-plan</strong> multi-well design space—expanding prior <code>1,000</code>-case pre-commissioning checks fivefold in <strong>~0.5 GPU-h</strong> instead of <strong>~24 CPU-days</strong> in <code>open-DARTS</code>. Vectorized GPU rollout integrates 4D field forecasting, <code>IAPWS-IF97</code> wellbore thermodynamics, and <code>8 MWth</code> organic Rankine cycle valuation in <strong>28–55 s</strong> per closed-loop policy run.</p>
    </td>
  </tr>
  <tr>
    <td width="50%" valign="top">
      <h4>03 · Breakthrough-resistant dynamic control<br/><sub>抗热突破动态调控</sub></h4>
      <p>Audits frozen three-seed ensemble residuals across <strong>123</strong> held-out validation reservoirs to lock conservative buffers of <strong>+5.73 &deg;C</strong> for producer drawdown and <strong>+0.77 MPa</strong> for injector bottom-hole pressure, eliminating the <code>22.36 &deg;C</code> full-physics thermal collapse triggered by unbuffered optimization. Rotating pressure dipoles in channelized <code>Case 0675</code> cuts peak cooling by <strong>19.3%</strong> (<strong>3.27 &rarr; 2.64 &deg;C</strong>) across <strong>30 / 30</strong> safe replays.</p>
    </td>
    <td width="50%" valign="top">
      <h4>04 · Geology-adaptive control principles<br/><sub>地质适配调控规律</sub></h4>
      <p>Establishes physical criteria governing when dynamic modulation creates net lifecycle value. Asymmetric channeling rewards active dipole rotation and direct district heating (<code>6.37 $/MWh</code> median LCOH vs. <code>49.25 $/MWh</code> LCOE), whereas deeper thermally buffered tight rock meets superlinear cold-viscosity pumping drag—separating heat-optimal (<strong>4.30 $/MWh</strong> LCOH) from power-optimal (<strong>24.03 $/MWh</strong> LCOE) regimes with <strong>0 / 40</strong> unnecessary deviations.</p>
    </td>
  </tr>
</table>

</details>

---

<a id="q2--watch-the-1080p-story"></a>

## 1080p Narrated Research Film

Click below to watch the `1920×1080` narrated English research film (`01:52`, stereo AAC) covering cold-viscosity subsurface channeling, directed Darcy-coupled forecasting, `115`-reservoir blind validation, and dipole control in `Case 0675`.

<p align="center">
  <a href="https://github.com/YonganZhang/GeoPCE/releases/download/v1.0.0/geopce-explainer.mp4">
    <picture>
      <source media="(prefers-reduced-motion: reduce)" srcset="assets/video_poster.png" />
      <img src="assets/video_preview.gif" width="100%" alt="Click to stream or download the 1080p GeoPCE English explainer film" />
    </picture>
  </a>
</p>

<p align="center">
  <a href="https://github.com/YonganZhang/GeoPCE/releases/download/v1.0.0/geopce-explainer.mp4"><b>Stream / Download 1080p Film (MP4 · 40 MB)</b></a> &nbsp;·&nbsp;
  <a href="https://yonganzhang.github.io/GeoPCE/#overview"><b>Interactive Chapter Player &amp; 6-Figure Lightbox on Project Website</b></a>
</p>

---

<a id="q5--geology-adaptive-control--full-physics-audits"></a>

## Breakthrough-Resistant Dynamic Control (`Case 0675`)

<p align="center">
  <img src="assets/discovery.svg" width="100%" alt="Dynamic evolution of Blind Case 0675 (4+1 channelized reservoir): pressure-dipole rotation modulates 76 of 80 injector well-years to cut peak cooling from 3.27 °C to 2.64 °C (-19.3%) while remaining strictly inside the calibrated 4.27 °C safety envelope." />
</p>

Replaying the top five candidates of `Optimal Static`, `Preset 3-Stage`, and `GeoPCE Agent` across `30` independent twenty-year `open-DARTS` simulations (`10 °C` drawdown and `35 MPa` BHP redlines; `35` / `60 USD/MWh` heat/power tariffs) exposes two distinct physical regimes:

- **Channelized five-spot (`Reservoir 1 · Case 0675`, `4+1`, `51.3–230 mD`):** Throttling the fast-channeling injector `I1` early (`1.06×`) while shifting sweep across buffered quadrants (`76 / 80` active well-years) cuts Year-20 peak cooling from **`3.27 °C` to `2.64 °C` (`−19.3%` vs. `Optimal Static`)** inside the `4.27 °C` calibrated ceiling.
- **Thermally buffered tight rock (`Reservoir 2 · Case 0062`, `2+2`, `276 m` at `~194 °C`, `32.4 mD` tight zones):** Superlinear cold-viscosity pumping drag caps net ORC power, separating heat-optimal (**`4.30 $/MWh`** LCOH) from power-optimal (**`24.03 $/MWh`** LCOE, **`$3.55M`** NPV) schedules and prompting **`0 / 40`** unnecessary well-year deviations.

<details>
<summary><b>Table 2 · Full 30-Replay open-DARTS Policy Audit Across Case 0675 &amp; Case 0062 (click to expand)</b></summary>

<br/>

| Blind Benchmark Formation | Control Policy | Max Drawdown (&deg;C) | Peak BHP (MPa) | Verified LCOH ($/MWh) | Verified LCOE ($/MWh) | Power NPV ($M) | Active Reallocations |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Reservoir 1 · Case 0675 (4+1 Channeling)** | Optimal Static | 3.04–3.27 | 18.07–18.09 | 5.21–5.27 | 34.66–35.21 | **1.67–1.73** | &mdash; |
| **Reservoir 1 · Case 0675 (4+1 Channeling)** | Preset 3-Stage | 2.64–2.86 | 18.06–18.08 | 5.35–5.41 | 36.14–36.81 | 1.49–1.57 | &mdash; |
| **Reservoir 1 · Case 0675 (4+1 Channeling)** | **GeoPCE Agent** | **2.64–2.86 (&minus;19.3% vs. Static peak)** | **18.06–18.08** | 5.35–5.41 | 36.14–36.81 | 1.49–1.57 | **Up to 76 / 80 well-years** |
| **Reservoir 2 · Case 0062 (2+2 Tight Zones)** | Optimal Static | 0.00 | 21.72–21.78 | 4.32 | **24.03** | **3.55** | &mdash; |
| **Reservoir 2 · Case 0062 (2+2 Tight Zones)** | Preset 3-Stage | 0.00–1.08 | 21.79–21.89 | **4.30–4.40** | 24.68–25.17 | 3.28–3.39 | &mdash; |
| **Reservoir 2 · Case 0062 (2+2 Tight Zones)** | **GeoPCE Agent** | **0.00–1.08** | **21.79–21.89** | **4.30–4.40** | 24.68–25.17 | 3.28–3.39 | **0 / 40 principled restraint** |

</details>

---

<a id="q4--115-reservoir-blind-evidence"></a>

## 115-Reservoir Blind Benchmark

<p align="center">
  <img src="assets/results.svg" width="100%" alt="Animated benchmark sweep across 115 sealed blind reservoirs: 1.50% temperature MRE, 0.40% pressure MRE, -19.9% mass PDE residual, -16.1% energy PDE residual, 100% NPV rank agreement, and >1,100x speedup." />
</p>

Evaluated as paired three-seed exponential moving average ensembles across **`115` strictly sealed blind reservoirs** (partitioned by SHA-256 digests of 3D $k(\mathbf{x})$ and $\phi(\mathbf{x})$ fields with zero geological leakage), **GeoPCE** outperforms identical-split `Base PCNO` (`42.77M` params) across every field accuracy, near-well cold-cone, and global 3D PDE conservation slice at invariant **`~0.18 s`** inference latency.

<details>
<summary><b>Table 1 · Extended 115-Reservoir Blind Metrics &amp; Safeguard Ablation Attribution (click to expand)</b></summary>

<br/>

| Evaluation Category | Physical Metric / Diagnostic Slice | Base PCNO | GeoPCE (Ours) | Relative Change (vs. Base PCNO) |
| :--- | :--- | :---: | :---: | :---: |
| **Blind Temperature MRE** | Overall reservoir volume (Years 1–20) | 1.567% | **1.502%** | **&minus;4.1%** |
| **Blind Temperature MRE** | Near-well high-gradient cold-viscosity cone | 3.25% | **3.08%** | **&minus;5.2%** |
| **Blind Temperature MRE** | Late-time breakthrough window (Years 15–20) | 2.59% | **2.49%** | **&minus;3.9%** |
| **Blind Field RMSE** | Overall temperature (&deg;C) / pressure (MPa) | 4.321 / 0.130 | **4.144 / 0.129** | **&minus;4.1% / &minus;0.6%** |
| **Blind Field RMSE** | Near-well pore pressure (MPa) | 0.150 | **0.137** | **&minus;8.9%** |
| **Blind Field RMSE** | Top-decile permeability channel temperature (&deg;C) | 3.284 | **3.197** | **&minus;2.7%** |
| **Global PDE Conservation** | Scaled 3D mass-conservation residual | 0.001430 | **0.001145** | **&minus;19.9%** |
| **Global PDE Conservation** | Scaled 3D energy-conservation residual | 1.125 &times; 10<sup>&minus;5</sup> | **9.431 &times; 10<sup>&minus;6</sup>** | **&minus;16.1%** |
| **Complexity &amp; Runtime** | Parameters / 20-year 4D inference latency | 42.77M / ~0.18 s | **42.86M / ~0.18 s** | **+0.21% params · &gt;1,100&times; vs. DARTS (206 s)** |

<br/>

| Ablated Variant | Observed Failure Mode | GeoPCE Safeguard &amp; Verified Resolution |
| :--- | :--- | :--- |
| **3D U-Net** | Drops global elliptic coupling (`1.06%` val P MRE; `&gt;20×` mass residual) | Global Fourier modes restore basin-wide pressure equilibrium (`0.40%` blind P MRE) |
| **Pure FNO-4D** | Smoothes sharp near-well advection cones (`3.83%` cone T MRE) | Local 3D skip + post-FFT upwind Darcy head sharpens moving cold fronts (`3.08%`) |
| **Bidirectional Mixing** | Sharp thermal fronts corrupt pressure modes (`+75%` mass residual vs. GeoPCE) | Gradient-detached `P -> T` routing deposits `0.0` reverse gradient onto pressure |
| **Unprojected Peaceman** | Local pressure errors distort rates (`&gt;21%` flux error; flips `2/5` NPV ranks) | Parameter-free $V_p$ global mass projection cuts flow error to `0.20–0.36 kg/s` (`100%` rank match) |
| **Unbuffered Surrogate** | Optimizer exploits smoothed cold tails (`22.36 °C` collapse in DARTS replay) | `123`-case validation margins (`+5.73 °C` / `+0.77 MPa`) guarantee `30 / 30` safe replays |

</details>

---

<a id="q6--open-science-capsule--1-click-reproduction"></a>

## Benchmark Landscape & 1-Click Reproduction

<p align="center">
  <img src="assets/tasks.svg" width="100%" alt="GeoPCE research landscape and dataset taxonomy: 1,200 open-DARTS 3D realizations across 1+1, 1+4, 2+2, and 4+1 well arrays, 962/123/115 SHA-256 split, 10,000-plan design space, and 30 full-physics replays." />
</p>

Run the self-contained offline CPU verification capsule (`23 / 23` unit & physics-conservation tests + blind smoke audit) with a single command:

```bash
git clone https://github.com/YonganZhang/GeoPCE.git && cd GeoPCE
cd code_ocean_capsule && bash code/run
```

Browse full schemas, cryptographic `SHA-256` manifests, and interactive portals via the **[Project Website](https://yonganzhang.github.io/GeoPCE/)**, **[Hugging Face Dataset](https://huggingface.co/datasets/ZhangYA9989/GeoPCE-Geothermal-Benchmark)**, **[DATA_CARD.md](DATA_CARD.md)**, and **[REPRODUCE.md](REPRODUCE.md)**.

<details>
<summary><b>Open-Science Portals, Pytest Invariant Suite &amp; Deterministic Figure Rebuild Commands (click to expand)</b></summary>

<br/>

| Artifact | Access | Scope &amp; Verification Status |
| :--- | :--- | :--- |
| **Interactive Project Website** | [GeoPCE Project Portal](https://yonganzhang.github.io/GeoPCE/) | Bilingual (`EN / 中文`) five-layer warm-paper portal with 1080p film, animated flow SVG, benchmark tables, and 6-figure Lightbox |
| **1080p Explainer Video** | [GitHub Release v1.0.0 MP4](https://github.com/YonganZhang/GeoPCE/releases/download/v1.0.0/geopce-explainer.mp4) | `1920×1080 @ 30 fps` narrated English research story (`01:52`, stereo AAC) |
| **Hugging Face Benchmark** | [GeoPCE-Geothermal-Benchmark](https://huggingface.co/datasets/ZhangYA9989/GeoPCE-Geothermal-Benchmark) | Sealed `115`-reservoir blind metrics, `123`-case safety calibration, `10,000`-plan logs, and `30` `open-DARTS` replays (`CC-BY-4.0`) |
| **Code Ocean Compute Capsule** | [Reproducible CPU Capsule](https://github.com/YonganZhang/GeoPCE/tree/main/code_ocean_capsule) | Self-contained offline CPU capsule passing `23/23` unit and physics-conservation tests via `bash code/run` |
| **Protocol &amp; Reproducibility Docs** | [DATA_CARD.md](DATA_CARD.md) · [REPRODUCE.md](REPRODUCE.md) | Cryptographic split protocol, file schemas, SHA-256 checksums, hardware runtime ledger, and figure rebuild commands |

```bash
# 1. Verify core repository physics, stop-gradient Darcy coupling, and lifecycle invariants
OMP_NUM_THREADS=1 PYTHONPATH=src pytest -q \
  tests/test_m2_invariants.py \
  tests/test_v31.py \
  tests/test_lifecycle.py

# 2. Deterministically recompile all single-clock pure-CSS animated portal SVGs & badges
python3 scripts/make_portal_figures.py

# 3. Rebuild publication Fig. 1 PPTX and quantitative figures Figs. 2–6
OMP_NUM_THREADS=1 PYTHONPATH=src python scripts/build_fig1_final_pptx.py
for n in 2 3 4 5 6; do
  OMP_NUM_THREADS=1 PYTHONPATH=src:scripts python scripts/clone_base_fig${n}.py --mode real
done
```

</details>

<details>
<summary><b>Repository Directory Tree &amp; Dual Licensing (MIT / CC-BY-4.0) (click to expand)</b></summary>

<br/>

```text
GeoPCE/
├── src/geopce/                   # Directed Darcy-coupled U-FNO, pore-volume V_p projection, CEM-MPC agent
├── code_ocean_capsule/           # Offline CPU compute capsule verified across 23/23 tests via bash code/run
├── scripts/
│   ├── make_portal_figures.py    # Single-clock pure-CSS @keyframes Timeline compiler for README SVGs
│   ├── build_fig1_final_pptx.py  # Hybrid-editable publication Fig. 1 builder
│   └── clone_base_fig{2..6}.py   # Deterministic quantitative figure pipelines for Figs. 2–6
├── tests/                        # Mass/energy conservation, stop-gradient coupling, and safety-margin tests
├── docs/                         # Five-layer warm-paper interactive project website (GitHub Pages)
├── assets/                       # Animated SVGs (logo_animated, overview, discovery, results, tasks), badges, video
├── DATA_CARD.md                  # Benchmark schema, cryptographic split protocol, and SHA-256 manifest
├── REPRODUCE.md                  # End-to-end CPU/GPU verification and figure reproduction guide
└── LICENSE                       # MIT License for source code; CC-BY-4.0 for benchmark datasets
```

</details>

---

<a id="citation"></a>

## Citation

If you use **GeoPCE** or the **GeoPCE Geothermal Reservoir Benchmark** in your research, please cite:

```bibtex
@article{zhang2026geopce,
  title   = {A physics-coupled neural operator agent for autonomous lifecycle
             geothermal resource development},
  author  = {Zhang, Yongan and Zhang, Junwei and Li, Yizheng and
             Chen, Yuntian and Chen, Zhangxing},
  journal = {Petroleum Science},
  year    = {2026},
  url     = {https://github.com/YonganZhang/GeoPCE}
}
```
