# GeoPCE — Reproducibility & Verification Guide

**Manuscript:** *A physics-coupled neural operator agent for autonomous lifecycle geothermal resource development*  
**Authors:** **Yongan Zhang**<sup>1,2</sup>, **Junwei Zhang**<sup>2,3,\*</sup>, **Yizheng Li**<sup>1,2</sup>, **Yuntian Chen**<sup>2,\*</sup>, **Zhangxing Chen**<sup>2,\*</sup>  
**Affiliations:** The Hong Kong Polytechnic University (1) · Eastern Institute of Technology, Ningbo (2) · University of Chinese Academy of Sciences (3)  
<sup>\*</sup> Corresponding authors · **Funding:** None

---

## 1. Verification Tracks Overview

GeoPCE provides three progressive verification tracks designed for fast peer-review auditing on standard CPUs as well as full GPU benchmark and publication-figure regeneration:

| Track | Hardware Required | Typical Wall-Clock | What It Verifies |
| :--- | :---: | :---: | :--- |
| **Track A · Offline Code Ocean Capsule** | Any x86_64 / ARM64 CPU | `< 60 s` | `23 / 23` unit & physics-conservation tests + offline blind-reservoir smoke evaluation (`Case 0675` & `Case 0062`) |
| **Track B · Repository Invariant Suite** | CPU or Workstation GPU | `~15 s` | Step-0 zero-init continuity, detached `P -> T` stop-gradient barrier, exact $V_p$ mass balance, `+5.73 °C / +0.77 MPa` safety screening |
| **Track C · Publication Figure Pipeline** | CPU (`Python 3.10+`) | `~2 min` | Deterministic regeneration of editable `Fig. 1` (`PPTX` / `PDF` / `PNG`) and quantitative `Figs. 2–6` (`300+ DPI`, Times New Roman) |

---

## 2. Track A — Self-Contained Offline CPU Code Ocean Capsule (`23/23` Tests)

The [`code_ocean_capsule/`](https://github.com/YonganZhang/GeoPCE/tree/main/code_ocean_capsule) directory follows the standard Code Ocean layout (`environment/`, `code/`, `data/`, `results/`) and runs completely offline without internet access or GPU hardware:

```bash
cd code_ocean_capsule
bash code/run
```

### Expected Outputs in `code_ocean_capsule/results/`
1. **`pytest` Invariant Log:** `23 passed` across operator topology, Darcy velocity coupling, pore-volume flow closure, thermodynamic integration, and safety-envelope policy screening.
2. **Smoke Verification Summary:** Reproduces blind-reservoir summary checks on channelized `Case 0675` (`4+1`, `−19.3%` peak drawdown reduction from `3.27 °C` to `2.64 °C`, up to `76 / 80` active injector well-years) and buffered tight-zone `Case 0062` (`2+2`, `0 / 40` unnecessary deviations, `4.30 $/MWh` LCOH vs. `24.03 $/MWh` LCOE separation), and confirms `30 / 30` `open-DARTS` replay compliance (`<= 10 °C` drawdown, `<= 35 MPa` peak BHP).

---

## 3. Track B — Core Mathematical & Physical Invariant Suite

From the repository root with `Python >= 3.10`, `PyTorch >= 2.1`, `NumPy`, `SciPy`, and `pytest` installed:

```bash
OMP_NUM_THREADS=1 PYTHONPATH=src pytest -q \
  tests/test_m2_invariants.py \
  tests/test_v31.py \
  tests/test_lifecycle.py
```

### Key Physical Invariants Checked Automatically
- **Causal Stop-Gradient Barrier (`P -> T`):** Verifies that backpropagation from temperature losses through $\mathbf{v}_{\mathrm{D}}(\mathbf{x}, t)$ and $S_{\mathrm{cum}}(\mathbf{x}, t)$ deposits identically `0.0` gradient onto the pressure backbone, preventing the `+75%` mass-residual inflation observed under symmetric bidirectional mixing.
- **Step-Zero Baseline Equivalence:** Confirms that zero-initialized pre-FFT ($\mathcal{G}_T$) and post-FFT upwind ($\mathcal{H}_{\mathrm{upwind}}$) coupling heads preserve exact baseline continuity at initialization while adding only `+0.21%` trainable parameters (`42.86M` vs. `42.77M`).
- **Whole-Reservoir Pore-Volume Mass Closure ($V_p$):** Confirms that $\sum_p \hat{q}_{\mathrm{prod}, p}(t)$ equals total injected mass minus whole-reservoir pore-volume density storage change to floating-point precision, eliminating the `>21%` unprojected local Peaceman flux distortion and restoring `100%` ordinal NPV ranking agreement.
- **Safety-Envelope Feasibility Gate:** Confirms that candidate multi-well schedules violating $\widehat{\Delta T}_{\mathrm{prod}, \max} + 5.73\,^\circ\mathrm{C} \le 10\,^\circ\mathrm{C}$ or $\widehat{P}_{\mathrm{bhp}, \max} + 0.77\,\mathrm{MPa} \le 35\,\mathrm{MPa}$ are strictly rejected prior to deployment.

---

## 4. Track C — Deterministic Publication Figure Regeneration (`Figs. 1–6`)

```bash
# 1. Build hybrid-editable Fig. 1 architecture diagram (figures/final/fig1.{pptx,pdf,png})
OMP_NUM_THREADS=1 PYTHONPATH=src python scripts/build_fig1_final_pptx.py

# 2. Rebuild quantitative data figures Figs. 2–6 from verified benchmark summaries
for n in 2 3 4 5 6; do
  OMP_NUM_THREADS=1 PYTHONPATH=src:scripts python scripts/clone_base_fig${n}.py --mode real
done
```

All generated figures are written to `figures/final/fig{1..6}.{pdf,png}` using embedded Times New Roman typography with zero missing glyphs.

---

## 5. Computational Cost & Latency Ledger

| Workload | Full-Physics `open-DARTS` (AMD EPYC CPU) | `GeoPCE` (Single NVIDIA RTX 5080 GPU) | Acceleration / Invariance |
| :--- | :---: | :---: | :---: |
| **Single 20-Year 4D Trajectory (`80×80×5`)** | `206 s` median (`123.5–208.7 s` range) | **`~0.18 s`** (strictly $O(1)$ invariant) | **`>1,100×`** speedup; invariant to schedule switching |
| **Physical PDE Loss Backpropagation** | Serial CPU steam-table lookup baseline | Vectorized bilinear $c_p$ + differentiable wellbore | **`76.2×`** faster physical-loss training step |
| **10,000-Plan Multi-Well Design Exploration** | `~24 CPU-days` | **`~0.5 GPU-hours`** | **`>1,100×`** throughput across `2` blind formations |
| **20-Year Rolling CEM-MPC Policy Search** | Days per closed-loop rollout | **`28–55 s`** end-to-end (field + wellbore + ORC NPV) | Online operational replanning speed |
