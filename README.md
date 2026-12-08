<h1 align="center">A physics-coupled neural operator agent for autonomous lifecycle geothermal resource development</h1>

<p align="center">
  <b>GeoPCE</b> — Coupling directed Darcy physics with safety-calibrated control to replace blind static sampling across multi-decade heterogeneous geothermal reservoirs
</p>

<p align="center">
  <a href="#citation"><img src="assets/badge_journal.svg" alt="Target Journal: Petroleum Science" /></a>
  <a href="https://yonganzhang.github.io/GeoPCE/"><img src="assets/badge_website.svg" alt="Interactive Website" /></a>
  <a href="https://github.com/YonganZhang/GeoPCE/releases/download/v1.0.0/geopce-explainer.mp4"><img src="assets/badge_video.svg" alt="1080p Explainer Video" /></a>
  <a href="https://huggingface.co/datasets/ZhangYA9989/GeoPCE-Geothermal-Benchmark"><img src="assets/badge_hf.svg" alt="Hugging Face Benchmark" /></a>
  <a href="https://github.com/YonganZhang/GeoPCE/tree/main/code_ocean_capsule"><img src="assets/badge_capsule.svg" alt="Code Ocean Capsule" /></a>
  <a href="https://github.com/YonganZhang/GeoPCE/blob/main/LICENSE"><img src="assets/badge_license.svg" alt="License" /></a>
</p>

<p align="center">
  <b>Yongan Zhang</b><sup>1,2</sup>, <b>Junwei Zhang</b><sup>2,3,*</sup>, <b>Yizheng Li</b><sup>1,2</sup>, <b>Yuntian Chen</b><sup>2,*</sup>, <b>Zhangxing Chen</b><sup>2,*</sup>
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
  <b>1,200 3D <code>open-DARTS</code> realizations</b> &nbsp;·&nbsp; <b>115 sealed blind reservoirs</b> &nbsp;·&nbsp; <b>10,000-plan multi-well space</b> &nbsp;·&nbsp; <b>30 full-physics 20-yr replays</b> &nbsp;·&nbsp; <b>~0.18 s (&gt;1,100&times; vs. <code>open-DARTS</code>)</b>
</p>

<p align="center">
  <img src="assets/hero_banner.svg" width="100%" alt="GeoPCE animated overview: flowing 4+1 Darcy streamlines, four core innovations, and 20-year producer cooling verification" />
</p>

<p align="center">
  <a href="#q1--why-conventional-surrogates-fail"><b>Q1 Why Surrogates Fail</b></a> &nbsp;·&nbsp;
  <a href="#q2--watch-the-1080p-story"><b>Q2 1080p Film</b></a> &nbsp;·&nbsp;
  <a href="#q3--how-geopce-couples-physics"><b>Q3 Physics Coupling</b></a> &nbsp;·&nbsp;
  <a href="#q4--115-reservoir-blind-evidence"><b>Q4 Blind Evidence</b></a> &nbsp;·&nbsp;
  <a href="#q5--geology-adaptive-control--full-physics-audits"><b>Q5 Control &amp; Audits</b></a> &nbsp;·&nbsp;
  <a href="#q6--open-science-capsule--1-click-reproduction"><b>Q6 Reproduce</b></a>
</p>

---

## Q1 · Why Conventional Surrogates Fail

Scaling deep hydrothermal extraction over a twenty-to-thirty-year lifecycle hinges on tracking cold-water reinjection inside heterogeneous rock, where cooled brine becomes three to five times more viscous and steers preferential cold fingers toward production wells. Full-physics simulators such as `open-DARTS` resolve these coupled dynamics faithfully, yet a single twenty-year three-dimensional run takes `123.5–208.7 s` (`206 s` median on CPU), confining field engineers to checking a handful of static schedules.

Fast neural surrogates bridge that speed gap, yet conventional decoupled pipelines break down in three connected ways when deployed for real well control:

1. **Separated pressure and thermal branches:** Predicting pressure and temperature independently omits internal Darcy velocity routing, so thermal branches miss how permeability streaks and pressure cones steer cold fronts—while naive bidirectional mixing leaks sharp thermal fronts back into smooth pressure modes and inflates mass residuals by `+75%` relative to one-way detached coupling.
2. **Distorted local well-rate accounting:** Computing producer flow directly from local Peaceman cell-to-well pressure differences amplifies sub-megapascal errors across typical `~0.25 MPa` drawdowns, producing `>21%` local flux error and inverting `2 / 5` project NPV rankings relative to `open-DARTS`.
3. **Unbuffered surrogate exploitation:** Optimizing well schedules directly against smoothed neural predictions invites over-optimistic schedules near engineering limits, triggering up to `22.36 °C` thermal collapse when replayed in full-physics simulation.

**GeoPCE** resolves all three failure modes in one unified loop, sustaining `~0.18 s` inference per twenty-year trajectory (`>1,100×` faster than the `206 s` `open-DARTS` median) while guaranteeing `30 / 30` full-physics replay safety.

---

## Q2 · Watch the 1080p Story

Click below to stream or download the narrated `1920×1080` English research film (`01:52`, zero black frames) walking through cold-viscosity subsurface physics, directed Darcy-coupled forecasting, `115`-reservoir blind validation, pressure-dipole rotation, and geology-adaptive economic regimes.

<p align="center">
  <a href="https://github.com/YonganZhang/GeoPCE/releases/download/v1.0.0/geopce-explainer.mp4">
    <picture>
      <source media="(prefers-reduced-motion: reduce)" srcset="assets/video_poster.png" />
      <img src="assets/video_preview.gif" width="100%" alt="Click to watch the 1080p GeoPCE English explainer video" />
    </picture>
  </a>
</p>

<p align="center">
  <a href="https://github.com/YonganZhang/GeoPCE/releases/download/v1.0.0/geopce-explainer.mp4"><b>Watch / Download 1080p Explainer Film (MP4 · 40 MB)</b></a> &nbsp;·&nbsp;
  <a href="https://yonganzhang.github.io/GeoPCE/#overview"><b>Interactive Chapter Player on Project Website</b></a>
</p>

---

## Q3 · How GeoPCE Couples Physics

Instead of scaling an unconstrained black-box network, **GeoPCE** aligns its operator topology and downstream accounting with porous-media physics through three sequential mechanisms:

<p align="center">
  <img src="assets/fig1.png" alt="Fig. 1 — End-to-end GeoPCE framework for autonomous lifecycle geothermal development" width="100%" />
</p>

> **Framework Overview (Fig. 1):** **a**, 18-channel four-dimensional reservoir inputs on an `80×80×5` grid across `20` annual steps. **b**, Directed thermo-hydraulic coupled neural operator routing gradient-detached Darcy velocity $\mathbf{v}_{\mathrm{D}}$ and cumulative sweep $S_{\mathrm{cum}}$ unidirectionally from pressure to pre-FFT and post-FFT upwind thermal heads. **c**, Parameter-free whole-reservoir pore-volume mass projection ($V_p$) closing surface flow rates for `IAPWS-IF97` wellbore and `8 MWth` organic Rankine cycle valuation. **d**, Safety-calibrated dynamic control agent executing constrained multi-well policy search.

### Four Single-Core Scientific Contributions

<table>
  <tr>
    <td width="50%" valign="top">
      <h3>01 · Physics-coupled neural operator<br/><sub>物理耦合神经算子</sub></h3>
      <p>Routes gradient-detached 3D Darcy advection and parameter-free whole-reservoir pore-volume mass conservation inside the operator at only <strong>+0.21%</strong> parameter overhead (<code>42.86M</code> vs. <code>42.77M</code> in <code>Base PCNO</code>). Across <strong>115</strong> sealed blind reservoirs, this cuts mass residuals by <strong>19.9%</strong> and energy residuals by <strong>16.1%</strong> relative to decoupled <code>Base PCNO</code>, keeps temperature error at <strong>1.50%</strong> and pressure error at <strong>0.40%</strong>, sustains invariant <strong>~0.18 s</strong> inference (<strong>&gt;1,100&times;</strong> vs. <code>206 s</code> median in <code>open-DARTS</code>), and restores <strong>100%</strong> ordinal NPV ranking agreement.</p>
    </td>
    <td width="50%" valign="top">
      <h3>02 · Agent-driven multi-well policy optimization<br/><sub>智能体多井策略优化</sub></h3>
      <p>Pairs the coupled operator with constrained rolling cross-entropy model predictive control to replace blind random sampling across a <strong>10,000-plan</strong> multi-well design space—expanding prior <code>1,000</code>-case pre-commissioning checks fivefold in <strong>~0.5 GPU-h</strong> instead of <strong>~24 CPU-days</strong> in <code>open-DARTS</code>. Vectorized GPU rollout unifies 4D field inference, <code>IAPWS-IF97</code> wellbore thermodynamics, and <code>8 MWth</code> organic Rankine cycle valuation in <strong>28–55 s</strong> per twenty-year closed-loop policy run.</p>
    </td>
  </tr>
  <tr>
    <td width="50%" valign="top">
      <h3>03 · Breakthrough-resistant dynamic control<br/><sub>抗热突破动态调控</sub></h3>
      <p>Audits frozen three-seed ensemble residuals across <strong>123</strong> held-out validation reservoirs to lock conservative buffers of <strong>+5.73 &deg;C</strong> for producer drawdown and <strong>+0.77 MPa</strong> for injector bottom-hole pressure, eliminating surrogate boundary optimism. In channelized <code>Reservoir 1</code>, rotating subsurface pressure dipoles across up to <strong>76 / 80</strong> injector well-years cuts peak producer cooling by <strong>19.3%</strong> (<strong>3.27 &deg;C &rarr; 2.64 &deg;C</strong> relative to <code>Optimal Static</code>) while keeping all <strong>30 / 30</strong> independent <code>open-DARTS</code> replays strictly within <strong>10 &deg;C</strong> cooling and <strong>35 MPa</strong> pressure limits.</p>
    </td>
    <td width="50%" valign="top">
      <h3>04 · Geology-adaptive control principles<br/><sub>地质适配调控规律</sub></h3>
      <p>Establishes physical criteria separating when dynamic well modulation creates net lifecycle value. Asymmetric channeling rewards active dipole rotation and direct district heating (<code>6.37 $/MWh</code> median LCOH vs. <code>49.25 $/MWh</code> LCOE), whereas deeper thermally buffered tight rock meets superlinear cold-viscosity pumping drag—separating heat-optimal (<strong>4.30 $/MWh</strong> verified LCOH) from power-optimal (<strong>24.03 $/MWh</strong> verified LCOE) regimes and leaving staged restraint physically optimal with <strong>0 / 40</strong> unnecessary well-year deviations.</p>
    </td>
  </tr>
</table>

---

## Q4 · 115-Reservoir Blind Evidence

To ensure zero geological leakage, all `1,200` twenty-year `open-DARTS` realizations are grouped strictly by SHA-256 digests of their three-dimensional permeability $k(\mathbf{x})$ and porosity $\phi(\mathbf{x})$ fields before partitioning into `962` training, `123` validation, and `115` sealed blind test reservoirs. Evaluated as paired three-seed exponential moving average ensembles against identical-split decoupled `Base PCNO` (`42.77M` params) and single-threaded `open-DARTS`, **GeoPCE** leads every accuracy and physical conservation slice (`n = 115` blind reservoirs):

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
| **Complexity & Runtime** | Parameters / 20-year 4D inference latency | 42.77M / ~0.18 s | **42.86M / ~0.18 s** | **+0.21% params · &gt;1,100&times; vs. DARTS (206 s)** |

<details>
<summary><b>Mechanism &amp; Safeguard Ablation Attribution (click to expand)</b></summary>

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

## Q5 · Geology-Adaptive Control & Full-Physics Audits

Exploring `10,000` multi-well schedules (`5,000` per formation) and replaying the top five candidates of `Optimal Static`, `Preset 3-Stage`, and `GeoPCE Agent` in `30` independent twenty-year `open-DARTS` simulations (`35 USD/MWh` heat, `60 USD/MWh` electricity, `10 °C` cooling and `35 MPa` BHP limits) reveals a clear physical split:

- **Channelized rock (`Reservoir 1 · Case 0675`, 4+1 pattern):** High-permeability streaks (`51.3–230 mD`) channel cold water toward the central producer while `26.5%` parasitic pumping drag lifts static median LCOE to `49.25 $/MWh` (versus `6.37 $/MWh` LCOH). Here, **GeoPCE Agent** actively reallocates up to `76 / 80` injector well-years to rotate subsurface pressure dipoles and cut peak producer cooling by **19.3%** (`3.27 °C → 2.64 °C` relative to `Optimal Static`).
- **Buffered tight rock (`Reservoir 2 · Case 0062`, 2+2 pattern):** Thicker `276 m` rock at `~194 °C` suppresses thermal breakthrough (`16.3%` pumping drag), while `32.4 mD` tight zones trigger superlinear cold-viscosity pumping drag that caps net ORC power. This cleanly separates heat-optimal (`4.30 $/MWh` LCOH) from power-optimal (`24.03 $/MWh` LCOE) regimes and leads **GeoPCE Agent** to exercise **0 / 40** unnecessary well-year deviations.

| Blind Benchmark Formation | Control Policy | Max Drawdown (&deg;C) | Peak BHP (MPa) | Verified LCOH ($/MWh) | Verified LCOE ($/MWh) | Power NPV ($M) | Active Reallocations |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Reservoir 1 · Case 0675 (4+1 Channeling)** | Optimal Static | 3.04–3.27 | 18.07–18.09 | 5.21–5.27 | 34.66–35.21 | **1.67–1.73** | &mdash; |
| **Reservoir 1 · Case 0675 (4+1 Channeling)** | Preset 3-Stage | 2.64–2.86 | 18.06–18.08 | 5.35–5.41 | 36.14–36.81 | 1.49–1.57 | &mdash; |
| **Reservoir 1 · Case 0675 (4+1 Channeling)** | **GeoPCE Agent** | **2.64–2.86 (&minus;19.3% vs. Static peak)** | **18.06–18.08** | 5.35–5.41 | 36.14–36.81 | 1.49–1.57 | **Up to 76 / 80 well-years** |
| **Reservoir 2 · Case 0062 (2+2 Tight Zones)** | Optimal Static | 0.00 | 21.72–21.78 | 4.32 | **24.03** | **3.55** | &mdash; |
| **Reservoir 2 · Case 0062 (2+2 Tight Zones)** | Preset 3-Stage | 0.00–1.08 | 21.79–21.89 | **4.30–4.40** | 24.68–25.17 | 3.28–3.39 | &mdash; |
| **Reservoir 2 · Case 0062 (2+2 Tight Zones)** | **GeoPCE Agent** | **0.00–1.08** | **21.79–21.89** | **4.30–4.40** | 24.68–25.17 | 3.28–3.39 | **0 / 40 principled restraint** |

---

## Q6 · Open-Science Capsule & 1-Click Reproduction

Every physics test, benchmark table, `10,000`-plan exploration log, `30`-replay `open-DARTS` audit, and publication figure (`Figs. 1–6`) can be verified offline or browsed interactively through the portals below:

| Artifact | Access | Scope & Verification Status |
| :--- | :--- | :--- |
| **Interactive Project Website** | [GeoPCE Project Portal](https://yonganzhang.github.io/GeoPCE/) | Bilingual (`EN / 中文`) five-layer warm-paper portal with 1080p film, animated flow SVG, benchmark tables, and 6-figure Lightbox |
| **1080p Explainer Video** | [GitHub Release v1.0.0 MP4](https://github.com/YonganZhang/GeoPCE/releases/download/v1.0.0/geopce-explainer.mp4) | `1920×1080 @ 30 fps` narrated English research story (`01:52`, stereo AAC) |
| **Hugging Face Benchmark** | [GeoPCE-Geothermal-Benchmark](https://huggingface.co/datasets/ZhangYA9989/GeoPCE-Geothermal-Benchmark) | Sealed `115`-reservoir blind metrics, `123`-case safety calibration, `10,000`-plan logs, and `30` `open-DARTS` replays (`CC-BY-4.0`) |
| **Code Ocean Compute Capsule** | [Reproducible CPU Capsule](https://github.com/YonganZhang/GeoPCE/tree/main/code_ocean_capsule) | Self-contained offline CPU capsule passing `23/23` unit and physics-conservation tests via `bash code/run` |
| **Protocol & Reproducibility Docs** | [DATA_CARD.md](DATA_CARD.md) · [REPRODUCE.md](REPRODUCE.md) | Cryptographic split protocol, file schemas, SHA-256 checksums, hardware runtime ledger, and figure rebuild commands |
| **Figshare Static Archive** | *Permanent DOI reserved upon peer review* | Immutable archival benchmark snapshot with cryptographic `SHA256SUMS.txt` integrity manifest |

### Quick 3-Step Reproduction

See [REPRODUCE.md](REPRODUCE.md) for the complete verification matrix and hardware runtime ledger.

```bash
# Step 1 — Run the self-contained offline CPU Code Ocean capsule (23/23 tests + blind smoke audit)
cd code_ocean_capsule && bash code/run

# Step 2 — Verify core repository physics, stop-gradient coupling, and lifecycle invariants
OMP_NUM_THREADS=1 PYTHONPATH=src pytest -q \
  tests/test_m2_invariants.py \
  tests/test_v31.py \
  tests/test_lifecycle.py

# Step 3 — Rebuild hybrid-editable Fig. 1 PPTX and quantitative figures Figs. 2–6
OMP_NUM_THREADS=1 PYTHONPATH=src python scripts/build_fig1_final_pptx.py
for n in 2 3 4 5 6; do
  OMP_NUM_THREADS=1 PYTHONPATH=src:scripts python scripts/clone_base_fig${n}.py --mode real
done
```

<details>
<summary><b>Repository directory structure &amp; licensing (click to expand)</b></summary>

<br/>

```text
GeoPCE/
├── src/geopce/            # Directed Darcy-coupled U-FNO, pore-volume mass projection, CEM-MPC agent
├── code_ocean_capsule/    # Offline CPU compute capsule verified across 23/23 tests via bash code/run
├── scripts/               # Deterministic publication figure pipelines for Figs. 1–6
├── tests/                 # Mass/energy conservation, stop-gradient coupling, and safety-margin tests
├── docs/                  # Five-layer warm-paper interactive project website (GitHub Pages)
├── assets/                # Animated overview SVG, badges, Fig. 1, and 1080p video preview/poster
├── DATA_CARD.md           # Benchmark schema, cryptographic split protocol, and SHA-256 manifest
├── REPRODUCE.md           # End-to-end CPU/GPU verification and figure reproduction guide
└── LICENSE                # MIT License for source code; CC-BY-4.0 for benchmark datasets
```

</details>

---

## Citation

If you use **GeoPCE** or the **GeoPCE Geothermal Reservoir Benchmark** in your research, please cite:

```bibtex
@article{zhang2026geopce,
  title   = {A physics-coupled neural operator agent for autonomous lifecycle geothermal resource development},
  author  = {Zhang, Yongan and Zhang, Junwei and Li, Yizheng and Chen, Yuntian and Chen, Zhangxing},
  journal = {Petroleum Science},
  year    = {2026},
  url     = {https://github.com/YonganZhang/GeoPCE}
}
```
