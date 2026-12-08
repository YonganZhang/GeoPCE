# GeoPCE: Smart Physics-Guided AI for 20-Year Geothermal Reservoir Control

> **20 years of underground heat and pressure physics, solved in 0.18 seconds — with 100% verified engineering safety.**
>
> **用不到 0.2 秒算清地下二十年水热变化，像“智能自动驾驶”一样按井况动态调水，零越界守住工程安全底线。**

[![Author Homepage](https://img.shields.io/badge/Author%20Homepage-yonganzhang.github.io-1D1D1F?style=flat-square&logo=homepage&logoColor=white)](https://yonganzhang.github.io/)
[![Status](https://img.shields.io/badge/Status-Submitted%20to%20Applied%20Energy-0284c7?style=flat-square)](#citation)
[![Speedup](https://img.shields.io/badge/Speedup-%3E1%2C100%C3%97%20vs%20open--DARTS-0d9488?style=flat-square)](#)
[![Safety](https://img.shields.io/badge/Full--Physics%20Safety-30%2F30%20Zero%20Violations-16a34a?style=flat-square)](#)
[![Paper DOI](https://img.shields.io/badge/Paper%20DOI-Assigned%20Upon%20Publication-64748b?style=flat-square)](#citation)

**Authors:** Yongan Zhang<sup>1,2</sup>, Junwei Zhang<sup>3</sup>, Yizheng Li<sup>1,2,*</sup>, Zhiling Guo<sup>1,*</sup>, Yuntian Chen<sup>2,*</sup>, Zhangxing Chen<sup>2,*</sup>  
<sub><sup>1</sup>The Hong Kong Polytechnic University (PolyU) &nbsp;·&nbsp; <sup>2</sup>Eastern Institute of Technology (EIT) &nbsp;·&nbsp; <sup>3</sup>University of Chinese Academy of Sciences (UCAS) &nbsp;·&nbsp; <sup>*</sup>Corresponding authors &nbsp;·&nbsp; **Funding:** None</sub>

---

## Executive Summary (EN)

Designing a geothermal field is a 20-year balancing act. If you pump cold water back underground too aggressively along easy rock channels, it rushes straight to production wells and cools them down early. If you pump rigidly without adapting over decades, you leave heat trapped in rock or waste electricity pushing thicker, harder-to-pump cold water. Traditional 3D reservoir simulators are accurate, yet each 20-year run takes minutes to hours—far too slow to test thousands of multi-well plans or adjust injection rates year by year.

**GeoPCE** solves this bottleneck in plain terms: it pairs a **physics-coupled AI simulator** (predicting 3D underground pressure and temperature over 20 years in **~0.18 seconds**, over **1,100× faster** than open-DARTS at 206 seconds) with a **mass-conserving flow checker** and a **safety-buffered control agent**. Instead of blindly trusting raw AI numbers, the agent steps in only when uneven rock channels threaten early cooling, keeping every well safely within strict engineering limits (`ΔT ≤ 10 °C`, `BHP ≤ 35 MPa`).

## 一句话总结（中文摘要）

地热田一开就是二三十年，核心难点在于：**既要多采热发电，又不能让回灌冷水顺着高渗通道“抄近路”把生产井提前浇凉，还得防住井底憋压超限。** 传统三维数值模拟器算一次 20 年要好几分钟甚至几小时，根本没法做上万套方案比选，更谈不上逐年动态调井。

**GeoPCE** 把“物理耦合 AI 秒级推演”和“带安全防线的多井智能调控”装进同一个闭环：先由热流耦合神经网络在 **0.18 秒**内推演出地下 20 年水热演化（比 open-DARTS 提速 **1,100 倍以上**），再通过全场质量守恒校正流量，最后由带安全余量的智能体逐年微调各口注水井水量——**易水窜的复杂地层主动拦水护井，本来就很稳的地层绝不瞎折腾**，在 30 条独立全物理复算中实现 **100% 安全零越界**。

---

## Key Findings in 3 Takeaways

1. **Physics-Coupled AI Beats Black-Box Speedups (+0.21% Weights, −19.9% Mass Error)**  
   Connecting underground pressure flow directly to heat transport (instead of predicting them separately) cuts overall, near-well, and late-year temperature errors by **4.1%**, **5.2%**, and **3.9%**, and cuts global mass and energy conservation residuals by **19.9%** and **16.1%** across **115 unseen blind reservoirs**—at **>1,100× speedup** over open-DARTS. A parameter-free water-balance step (pore-volume mass projection) restores **100%** lifecycle strategy ranking accuracy.
   > **核心突破 1（物理耦合不靠堆参数）**：把“压力怎么驱水”直接送进“温度怎么传热”，仅增加 **0.21%** 参数量，就在 115 个全新盲测油藏上把全域、近井与后期温度误差分别压低 **4.1%**、**5.2%** 与 **3.9%**，质量与能量误差分别直降 **19.9%** 与 **16.1%**；不新增训练参数的全局水量守恒校正，更将方案经济排序一致率恢复至 **100%**。

2. **Smart Autopilot Intervenes Only Where Geology Demands It**  
   Across **10,000 screened 20-year well schedules** (`5,000` per blind reservoir), GeoPCE adapts to the rock: in channel-prone Reservoir 1 (`Case 0675`), the Agent rebalances wells across up to **76 of 80 well-years** to cut worst-well cooling by **19.3%** (`3.27 °C → 2.64 °C`); in steady, thermally buffered Reservoir 2 (`Case 0062`), it makes **0 needless changes** over 40 well-years, reaching the lowest verified heating cost of **4.30 $/MWh** (while moderate static flow hits the lowest electricity cost at **24.03 $/MWh**). Under fixed energy tariffs, front-loaded static plans earn slightly higher 20-year discounted power NPV (**$1.73M vs. $1.57M** in Reservoir 1; **$3.55M vs. $3.39M** in Reservoir 2), whereas dynamic control buys long-term protection against channeling.
   > **核心突破 2（看地层下菜碟的智能体）**：在两类典型盲测油藏的 10,000 套方案比选与调控中，面对易发生冷水窜流的强非均质储层 1（`Case 0675`），智能体动态重分配 **76/80 井年**，将最差生产井温降压低 **19.3%**（`3.27 °C → 2.64 °C`）；面对深部热缓冲储层 2（`Case 0062`），智能体主动克制实现 **0 次多余改动（0/40 井年）** 并取得 **4.30 $/MWh** 最低核验供热成本（稳流静态方案取得 **24.03 $/MWh** 最低发电成本），同时清晰给出固定电价下“静态早产电 vs. 动态保寿命”的 20 年折现发电净现值对照（储层 1 为 **$1.73M vs. $1.57M**，储层 2 为 **$3.55M vs. $3.39M**）。

3. **30 / 30 Zero-Violation Full-Physics Safety Verification**  
   Raw AI optimizers tend to gamble right against engineering limits. By calibrating a safety cushion from **123 validation reservoirs** (`+5.73 °C` drawdown margin, `+0.77 MPa` pressure margin), all **30 independent 20-year open-DARTS replays** pass with **zero violations** (worst observed cooling `3.27 °C ≤ 10 °C`, peak injector pressure `21.89 MPa ≤ 35 MPa`).
   > **核心突破 3（全物理复算 100% 零越界）**：用 123 个验证油藏提前算出安全余量（温降预留 `+5.73 °C`、井底压力预留 `+0.77 MPa`），彻底堵住 AI 踩红线冒进的漏洞；抽取 30 条 20 年全物理 open-DARTS 独立复算轨迹，全部 **30/30** 严格守住工程红线（最差产井温降 `3.27 °C ≤ 10 °C`，最高注水压力 `21.89 MPa ≤ 35 MPa`）。

---

## Visual Showcase (Figs. 1–6)

### Fig. 1 — How GeoPCE Works End-to-End
![GeoPCE Architecture](figures/final/fig1.png)
*Plain takeaway: 4-step closed loop—3D rock maps → pressure-steered heat AI → water-balance flow check → safety-buffered multi-well control.*

### Fig. 2 — 3D Underground Temperature & Pressure Fields on Blind Reservoirs
![3D Blind-Test Fields](figures/final/fig2.png)
*Plain takeaway: Year-10 and Year-20 3D snapshots across three unseen reservoirs (Cases 0516, 0539, and 0062), tracking uneven cold-water plumes while cutting inter-well pressure error by up to 25.4%.*

### Fig. 3 — Accuracy & Conservation Across 115 Blind Reservoirs
![115-Case Blind Benchmark](figures/final/fig3.png)
*Plain takeaway: Across 115 unseen reservoirs, GeoPCE keeps 20-year mean temperature error at 1.50% and pressure error at 0.40%—beating the decoupled baseline on heat accuracy (−4.1% overall, −5.2% near-well, −3.9% late-year) and cutting mass/energy residuals by 19.9% and 16.1%.*

### Fig. 4 — Dynamic Well Reallocation vs. Principled Restraint (Full-Physics Replay)
![Dynamic Control vs Negative Control](figures/final/fig4.png)
*Plain takeaway: In channel-prone Reservoir 1 (top, Case 0675), the Agent shifts water away from fast streaks over up to 76 of 80 well-years to keep the central producer 19.3% warmer; in steady Reservoir 2 (bottom, Case 0062), it keeps optimal 3-stage schedules untouched (0 deviations across 40 well-years).*

### Fig. 5 — 10,000-Plan Energy Output & Pumping Trade-Offs
![10,000-Scheme Distributions](figures/final/fig5.png)
*Plain takeaway: Comparing 5,000 designs per reservoir shows why pushing injection pressure increases raw heat steadily, yet net electricity peaks and falls in tighter rock as superlinear cold-water pumping drag catches up.*

### Fig. 6 — Cost vs. Well-Balancing Map & 30 Full-Physics Audits
![Cost-Allocation Cloud and DARTS Verification](figures/final/fig6.png)
*Plain takeaway: Maps heating cost (LCOH) and electricity cost (LCOE) across 10,000 static plans (5,000-plan static Pareto frontiers shown as open diamonds) alongside all 30 open-DARTS replays—optimal static triangles, 3-stage open circles, and GeoPCE Agent squares—confirming 30/30 zero-violation safety, 4.30 $/MWh lowest LCOH, 24.03 $/MWh static LCOE, and clear separation between heat-optimal and power-optimal regimes.*

---

## Quick-Start Reproducibility

All commands below assume you are at the repository root (`pcno-subsurface-ai/`) with the `.venv` Python environment configured.

### 1. Run Core Physics & Control Invariant Tests
```bash
OMP_NUM_THREADS=1 PYTHONPATH=src .venv/bin/python -m pytest -q \
  tests/test_m2_invariants.py \
  tests/test_v31.py \
  tests/test_lifecycle.py
```

### 2. Audit Frozen 115-Case Blind Benchmark
```bash
OMP_NUM_THREADS=1 PYTHONPATH=src .venv/bin/python experiments/evaluate-m3-frozen.py
```

### 3. Calibrate Safety Envelope & Run Lifecycle Screening / Policies
```bash
# Calibrate validation safety buffers (123 validation reservoirs)
OMP_NUM_THREADS=1 PYTHONPATH=src .venv/bin/python experiments/calibrate-lifecycle.py

# Screen 5,000 static multi-well configurations per blind reservoir (10,000 total)
OMP_NUM_THREADS=1 PYTHONPATH=src .venv/bin/python experiments/screen-lifecycle-static.py

# Run 3-stage open-loop & GeoPCE Agent closed-loop policies + 30 DARTS replays
OMP_NUM_THREADS=1 PYTHONPATH=src .venv/bin/python experiments/run-lifecycle-policies.py

# Rebuild editable Fig. 1 PPTX and locked publication figures (Figs. 2–6)
OMP_NUM_THREADS=1 PYTHONPATH=src .venv/bin/python scripts/build_fig1_final_pptx.py
for n in 2 3 4 5 6; do
  OMP_NUM_THREADS=1 PYTHONPATH=src:scripts .venv/bin/python scripts/clone_base_fig${n}.py --mode real
done
```

### Repository Structure
```text
pcno-subsurface-ai/
├── src/geopce/           # Coupled neural operator (v31.py, models.py), physics residuals, lifecycle control
├── experiments/          # 115-case blind eval, 10,000-scheme screening, and 30 full-physics DARTS replays
├── scripts/              # Locked publication figure builders (build_fig1_final_pptx.py, clone_base_fig2..6.py)
├── tests/                # Physics conservation, operator equivalence, and lifecycle invariant tests
├── figures/final/        # Locked main figures (fig1..6.{png,pdf} + hybrid-editable fig1.pptx)
├── manuscript/           # Full manuscript & supplementary material sources
└── submission_kit/       # Staged journal submission docs, Apple-style showcase site, and lab sync pack
```

---

## Authors, Funding & Citation

- **Yongan Zhang** — Department of Building Environment and Energy Engineering, The Hong Kong Polytechnic University; Ningbo Institute of Digital Twin, Eastern Institute of Technology
- **Junwei Zhang** — University of Chinese Academy of Sciences
- **Yizheng Li\*** — Department of Building Environment and Energy Engineering, The Hong Kong Polytechnic University; Eastern Institute of Technology
- **Zhiling Guo\*** — Department of Building Environment and Energy Engineering, The Hong Kong Polytechnic University
- **Yuntian Chen\*** — Ningbo Institute of Digital Twin, Eastern Institute of Technology
- **Zhangxing Chen\*** — Eastern Institute of Technology  
  *(\*Corresponding authors)*
- **Funding:** None (this research received no specific grant from any funding agency in the public, commercial, or not-for-profit sectors).

```bibtex
@article{geopce2026lifecycle,
  title   = {Thermo-Hydraulic Coupled Neural Operators and State-Aware Dynamic Control for Lifecycle Geothermal Reservoir Development},
  author  = {Zhang, Yongan and Zhang, Junwei and Li, Yizheng and Guo, Zhiling and Chen, Yuntian and Chen, Zhangxing},
  journal = {Petroleum Science},
  year    = {2026},
  note    = {Submitted manuscript; DOI assigned upon publication},
  url     = {https://github.com/YonganZhang/GeoPCE}
}
```
