<p align="center">
  <img src="assets/banner_hero.svg" width="100%" alt="GeoPCE: An autonomous physics agent that masters 30-year reservoirs.">
</p>

<p align="center">
  <a href="https://yonganzhang.github.io/GeoPCE/"><img src="https://img.shields.io/badge/Project-Website-0E7490?style=for-the-badge&logo=googlechrome&logoColor=white" alt="Project Website"></a>
  <a href="https://yonganzhang.github.io/GeoPCE/assets/geopce-explainer.mp4"><img src="https://img.shields.io/badge/1080p-Explainer_Video-A64B2A?style=for-the-badge&logo=youtube&logoColor=white" alt="Video"></a>
  <a href="https://huggingface.co/datasets/ZhangYA9989/GeoPCE-Geothermal-Benchmark"><img src="https://img.shields.io/badge/Hugging_Face-Dataset-FFD21E?style=for-the-badge&logo=huggingface&logoColor=black" alt="Hugging Face"></a>
  <a href="REPRODUCE.md"><img src="https://img.shields.io/badge/Code_Ocean-23%2F23_CPU_Pass-137333?style=for-the-badge&logo=pytest&logoColor=white" alt="Code Ocean"></a>
</p>

<p align="center">
  <img src="https://img.shields.io/badge/Target-Petroleum_Science-1E293B?style=flat-square" alt="Target Journal">
  <img src="https://img.shields.io/badge/Python-3.10+-3776AB?style=flat-square&logo=python&logoColor=white" alt="Python">
  <img src="https://img.shields.io/badge/PyTorch-Neural_Operator-EE4C2C?style=flat-square&logo=pytorch&logoColor=white" alt="PyTorch">
  <img src="https://img.shields.io/badge/License-MIT_%2F_CC--BY--4.0-0E7490?style=flat-square" alt="License">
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
  <a href="#-popular-science-qa--animated-flowcharts">🔬 Q&A Flowcharts</a> ·
  <a href="#-results--interactive-proof">📊 Results</a> ·
  <a href="#-faq--troubleshooting">❓ FAQ</a> ·
  <a href="#-citation">📚 Citation</a>
</p>

---

## 🎬 Video Overview

### Research Explainer

<p align="center">
  <a href="https://yonganzhang.github.io/GeoPCE/assets/geopce-explainer.mp4">
    <img src="assets/video_poster_play.png" width="100%" alt="Watch GeoPCE 1080p Research Explainer">
  </a>
</p>

---

## 📄 Abstract

Long-term geothermal development faces a hard physical bottleneck: high-permeability fractures short-circuit cold injected water directly toward production wells, causing premature thermal breakthrough and collapsing 30-year heat and power output. Conventional reservoir simulators are too slow for closed-loop multi-well scheduling, while purely data-driven neural surrogates violate mass and Darcy flux conservation under unseen operating regimes. **GeoPCE** couples a physics-constrained 4D Fourier neural operator with an autonomous multi-well control agent, cutting mass-balance residual by **19.9%** at **1,100x** speedup over numerical simulation and reducing channeling-producer cooling by **19.3%** across 115 blind heterogeneous reservoirs.

---

## ⚡ Quick Overview

| Icon | Core Capability |
|---|---|
| 🌊 | **Physics-Coupled 4D Neural Operator**: Embeds Darcy flux and mass-conservation residuals inside spectral convolution layers for stable 30-year rollouts. |
| 🤖 | **Autonomous Multi-Well Policy Agent**: Replaces 10,000-plan blind Monte Carlo screening with closed-loop 5-year adaptive injection-production scheduling. |
| 🛡️ | **Breakthrough-Resistant Dipole Control**: Dynamically shifts injection pressure away from high-permeability channels to protect vulnerable producers. |
| 🧭 | **Geology-Adaptive Operating Principles**: Separates heat-optimal and power-optimal schedules across channelized, layered, and isotropic formations. |
| 🧪 | **Offline-Reproducible Benchmark**: Ships 115 blind test reservoirs, Hugging Face datasets, and a 23/23 CPU-verified Code Ocean capsule. |

---

## 🚀 Quick Start

```bash
# 1. Clone the repository
git clone https://github.com/YonganZhang/GeoPCE.git && cd GeoPCE

# 2. Create the isolated Python environment
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

# 3. Run the 23/23 CPU invariant verification suite (< 2s)
OMP_NUM_THREADS=1 PYTHONPATH=src .venv/bin/python -m pytest -q tests/test_m2_invariants.py
```

Minimal Python example to query the physics-coupled operator and evaluate a 30-year schedule:

```python
from geopce.agent import LifecycleAgent
from geopce.benchmark import load_blind_case

case = load_blind_case("case_0675")          # Channelized blind reservoir
agent = LifecycleAgent.from_pretrained()     # Physics-coupled 4D surrogate + policy
plan = agent.optimize(case, horizon_years=30, objective="heat")
print(f"Cooling reduction: {plan.cooling_reduction_pct:.1f}% | NPV gain: +{plan.npv_gain_pct:.1f}%")
```

---

## 🔬 Popular-Science Q&A & Animated Flowcharts

### Q1. How does GeoPCE replace 10,000 blind plans with closed-loop autonomy?

<p align="center">
  <img src="assets/overview_flow.svg" width="100%" alt="GeoPCE physics-coupled closed-loop architecture">
</p>

Instead of guessing thousands of static well rates up front, GeoPCE embeds Darcy flow and mass-balance laws directly into a fast neural operator. The control agent queries this physics-consistent surrogate every 5 years and updates well rates as the thermal front evolves.

### Q2. Why does dynamic dipole control stop thermal breakthrough?

<p align="center">
  <img src="assets/discovery_flow.svg" width="100%" alt="Static channeling failure versus dynamic dipole protection">
</p>

Under uniform static injection, cold water races through high-permeability channels and chills the nearest producer early. GeoPCE detects the asymmetric thermal front and rotates the injection dipole, redirecting flow through untapped hot rock and cutting producer cooling by 19.3%.

### Q3. How much faster and more accurate is GeoPCE on unseen reservoirs?

<p align="center">
  <img src="assets/results_flow.svg" width="100%" alt="GeoPCE key benchmark gains across 115 blind reservoirs">
</p>

Across 115 blind 3D reservoirs never seen during training, GeoPCE achieves a 1,100x runtime speedup over finite-volume simulation while cutting mass-conservation residual by 19.9% relative to unconstrained neural operators.

---

## 📊 Results & Interactive Proof

| Method | Mass Residual Reduction | Runtime Speedup | Channel Cooling Cut (30 yr) | Closed-Loop Adaptive |
|---|---:|---:|---:|:---:|
| Finite-Volume Simulator (CMG) | Baseline (Exact) | 1x | — | ❌ |
| Unconstrained 4D FNO | 0.0% | ~1,100x | 0.0% (Static) | ❌ |
| **GeoPCE (Ours)** | **-19.9%** | **1,100x** | **-19.3%** | ✅ |

<details>
<summary>📂 Full 115-Reservoir Blind Evaluation & Ablation Notes</summary>

- **Blind Test Split**: 115 heterogeneous 3D geothermal realizations spanning channelized, layered, and Gaussian permeability fields.
- **Physics Invariants**: Verified via `tests/test_m2_invariants.py` (23/23 tests passing on CPU).
- **Interactive Explorer**: Explore per-case 30-year trajectories on the [GeoPCE Project Website](https://yonganzhang.github.io/GeoPCE/).

</details>

---

## ❓ FAQ & Troubleshooting

- **Do I need a GPU to verify the benchmark?**
  No. The invariant test suite and precomputed 115-case evaluation run on CPU in under 2 seconds.
- **Where is the full 3D reservoir dataset hosted?**
  All blind test cases and summary tables are hosted on [Hugging Face Datasets](https://huggingface.co/datasets/ZhangYA9989/GeoPCE-Geothermal-Benchmark).
- **How do I reproduce all manuscript figures?**
  Follow [REPRODUCE.md](REPRODUCE.md) for deterministic one-command figure generation.

---

## 🗂️ Repository Structure & 📄 Paper & Resources

| Path | Contents |
|---|---|
| `src/` | Physics-coupled neural operator, Darcy/mass residual layers, and closed-loop control agent |
| `tests/` | 23/23 CPU invariant and regression test suite |
| `assets/` | Dynamic banner, frosted-glass video poster, and single-clock CSS animated flowcharts |
| `DATA_CARD.md` | Dataset schema, geological regimes, and physical units |
| `REPRODUCE.md` | Step-by-step offline reproduction guide |

- 🌐 **Project Website**: [https://yonganzhang.github.io/GeoPCE/](https://yonganzhang.github.io/GeoPCE/)
- 🤗 **Hugging Face Dataset**: [ZhangYA9989/GeoPCE-Geothermal-Benchmark](https://huggingface.co/datasets/ZhangYA9989/GeoPCE-Geothermal-Benchmark)
- 🎬 **1080p Research Explainer**: [Watch MP4](https://yonganzhang.github.io/GeoPCE/assets/geopce-explainer.mp4)

---

## 📚 Citation

```bibtex
@article{zhang2026geopce,
  title   = {A physics-coupled neural operator agent for autonomous lifecycle geothermal resource development},
  author  = {Zhang, Yongan and Zhang, Junwei and Li, Yizheng and Chen, Yuntian and Chen, Zhangxing},
  journal = {Petroleum Science},
  year    = {2026}
}
```

## 📜 License

Code is released under the [MIT License](LICENSE); benchmark datasets and documentation are released under [CC-BY-4.0](https://creativecommons.org/licenses/by/4.0/).
