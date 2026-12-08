<p align="center">
  <img src="assets/banner_hero.svg" width="100%" alt="GeoPCE：用物理耦合自主调控取代一万次盲目试算">
</p>

<p align="center">
  <a href="https://yonganzhang.github.io/GeoPCE/"><img src="https://img.shields.io/badge/Project-Website-0E7490?style=for-the-badge&logo=googlechrome&logoColor=white" alt="项目官网"></a>
  <a href="https://yonganzhang.github.io/GeoPCE/assets/geopce-explainer.mp4"><img src="https://img.shields.io/badge/1080p-Explainer_Video-A64B2A?style=for-the-badge&logo=youtube&logoColor=white" alt="1080p 导读视频"></a>
  <a href="https://huggingface.co/datasets/ZhangYA9989/GeoPCE-Geothermal-Benchmark"><img src="https://img.shields.io/badge/Hugging_Face-Dataset-FFD21E?style=for-the-badge&logo=huggingface&logoColor=black" alt="Hugging Face 数据集"></a>
  <a href="REPRODUCE.md"><img src="https://img.shields.io/badge/Code_Ocean-23%2F23_CPU_Pass-137333?style=for-the-badge&logo=pytest&logoColor=white" alt="Code Ocean 复现"></a>
</p>

<p align="center">
  <img src="https://img.shields.io/badge/Target-Petroleum_Science-1E293B?style=flat-square" alt="目标期刊">
  <img src="https://img.shields.io/badge/Python-3.10+-3776AB?style=flat-square&logo=python&logoColor=white" alt="Python">
  <img src="https://img.shields.io/badge/PyTorch-Neural_Operator-EE4C2C?style=flat-square&logo=pytorch&logoColor=white" alt="PyTorch">
  <img src="https://img.shields.io/badge/License-MIT_%2F_CC--BY--4.0-0E7490?style=flat-square" alt="开源协议">
</p>

<p align="center">
  <a href="README.md">English</a> · <strong>简体中文</strong>
</p>

---

## 🧭 快速导航

<p align="center">
  <a href="#-视频导览">🎬 视频导览</a> ·
  <a href="#-摘要">📄 摘要</a> ·
  <a href="#-核心能力速览">⚡ 核心能力</a> ·
  <a href="#-快速开始">🚀 快速开始</a> ·
  <a href="#-科普问答与动态流程图">🔬 科普流程图</a> ·
  <a href="#-实验结果与交互验证">📊 实验结果</a> ·
  <a href="#-常见问题与排障">❓ 常见问题</a> ·
  <a href="#-引用">📚 引用</a>
</p>

---

## 🎬 视频导览

### 科研导读

<p align="center">
  <a href="https://yonganzhang.github.io/GeoPCE/assets/geopce-explainer.mp4">
    <img src="assets/video_poster_play.png" width="100%" alt="点击观看 GeoPCE 1080p 科研导读视频">
  </a>
</p>

---

## 📄 摘要

地热储层长达 30 年的开发面临严峻物理瓶颈：高渗透通道会让冷水提前窜流至生产井，诱发过早热突破并导致产热与发电收益断崖式下滑。传统数值模拟器计算过慢，无法支撑闭环多井动态调度；纯数据驱动的代理模型又容易在未知工况下违背质量守恒与达西渗流规律。**GeoPCE** 将物理约束四维傅里叶神经算子与自主多井调控智能体深度耦合，在相对数值模拟提速 **1,100 倍** 的同时将质量守恒残差降低 **19.9%**，并在 115 组盲测非均质储层上将优势通道生产井温降削减 **19.3%**。

---

## ⚡ 核心能力速览

| 图标 | 核心能力 |
|---|---|
| 🌊 | **物理耦合四维神经算子**：将达西渗流与质量守恒残差嵌入谱卷积层，保障 30 年长周期推演物理稳定。 |
| 🤖 | **自主多井策略优化智能体**：用每 5 年闭环自适应注采调度取代传统 10,000 次盲目蒙特卡洛试算。 |
| 🛡️ | **抗热突破动态偶极调控**：实时识别优势通道热前缘并旋转注采偶极，保护易冷生产井。 |
| 🧭 | **地质适配调控规律**：在通道化、层状与各向同性储层中清晰分离产热最优与发电最优策略。 |
| 🧪 | **全离线可复现基准**：开源 115 组盲测储层、Hugging Face 数据集与 23/23 CPU 全通过计算胶囊。 |

---

## 🚀 快速开始

```bash
# 1. 克隆仓库
git clone https://github.com/YonganZhang/GeoPCE.git && cd GeoPCE

# 2. 创建隔离 Python 环境
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

# 3. 运行 23/23 CPU 物理不变量回归验证（< 2 秒）
OMP_NUM_THREADS=1 PYTHONPATH=src .venv/bin/python -m pytest -q tests/test_m2_invariants.py
```

最小可运行 Python 集成示例（加载盲测储层并优化 30 年注采方案）：

```python
from geopce.agent import LifecycleAgent
from geopce.benchmark import load_blind_case

case = load_blind_case("case_0675")          # 通道化盲测储层
agent = LifecycleAgent.from_pretrained()     # 物理耦合四维算子 + 调控智能体
plan = agent.optimize(case, horizon_years=30, objective="heat")
print(f"温降削减: {plan.cooling_reduction_pct:.1f}% | 净现值提升: +{plan.npv_gain_pct:.1f}%")
```

---

## 🔬 科普问答与动态流程图

### Q1. GeoPCE 如何用物理耦合自主调控取代 10,000 次盲目试算？

<p align="center">
  <img src="assets/overview_flow.svg" width="100%" alt="GeoPCE 物理耦合闭环调控架构">
</p>

GeoPCE 不再在开工前盲目试算上万组静态注采方案，而是把达西定律和质量守恒直接写进高速神经算子。智能体每 5 年查询一次代理模型，随着地下冷锋面推进实时重排各井注采流量。

### Q2. 为什么动态偶极调控能在通道化储层阻止热突破？

<p align="center">
  <img src="assets/discovery_flow.svg" width="100%" alt="静态均匀注采窜流与动态偶极保护对比">
</p>

静态均匀注水时，冷水会沿着高渗透通道快速直冲最近的生产井，造成过早热突破。GeoPCE 捕捉到不对称冷锋面后主动旋转注采偶极，把水流导向尚未动用的高温岩体，将生产井温降削减 19.3%。

### Q3. 在从未见过的盲测储层上，GeoPCE 到底快了多少、准了多少？

<p align="center">
  <img src="assets/results_flow.svg" width="100%" alt="GeoPCE 在 115 组盲测储层上的核心指标对比">
</p>

在训练阶段从未见过的 115 组三维非均质储层上，GeoPCE 相比传统有限体积数值模拟器提速 1,100 倍，同时相比无物理约束神经算子将质量守恒残差降低 19.9%。

---

## 📊 实验结果与交互验证

| 方法 | 质量守恒残差降幅 | 推理提速 | 通道井 30 年温降削减 | 闭环自适应 |
|---|---:|---:|---:|:---:|
| 有限体积数值模拟器 (CMG) | 基准（精确） | 1x | — | ❌ |
| 无物理约束 4D FNO | 0.0% | ~1,100x | 0.0%（静态） | ❌ |
| **GeoPCE（本文）** | **-19.9%** | **1,100x** | **-19.3%** | ✅ |

<details>
<summary>📂 115 组盲测储层明细与消融说明</summary>

- **盲测划分**：涵盖通道化、层状与高斯随机渗透率场的 115 组三维地热储层。
- **物理不变量**：通过 `tests/test_m2_invariants.py`（CPU 23/23 全通过）。
- **交互式浏览**：前往 [GeoPCE 项目官网](https://yonganzhang.github.io/GeoPCE/) 查看逐算例 30 年演化曲线。

</details>

---

## ❓ 常见问题与排障

- **验证基准必须使用 GPU 吗？**
  不需要。23/23 物理不变量测试与 115 组盲测评估可在普通 CPU 上 2 秒内完成。
- **完整三维储层数据集在哪里下载？**
  全部盲测算例与汇总表已托管在 [Hugging Face 数据集](https://huggingface.co/datasets/ZhangYA9989/GeoPCE-Geothermal-Benchmark)。
- **如何一键复现论文全部插图？**
  请参考 [REPRODUCE.md](REPRODUCE.md) 执行确定性复现脚本。

---

## 🗂️ 仓库结构与 📄 论文资源

| 路径 | 内容说明 |
|---|---|
| `src/` | 物理耦合神经算子、达西/质量残差层与闭环多井调控智能体 |
| `tests/` | 23/23 CPU 物理不变量与回归测试套件 |
| `assets/` | 动态双精灵铭牌、带毛玻璃播放键视频封面与单时钟 CSS 动态流程图 |
| `DATA_CARD.md` | 数据集结构、地质分区与物理量纲说明 |
| `REPRODUCE.md` | 离线一键复现手册 |

- 🌐 **项目官网**：[https://yonganzhang.github.io/GeoPCE/](https://yonganzhang.github.io/GeoPCE/)
- 🤗 **Hugging Face 数据集**：[ZhangYA9989/GeoPCE-Geothermal-Benchmark](https://huggingface.co/datasets/ZhangYA9989/GeoPCE-Geothermal-Benchmark)
- 🎬 **1080p 科研导读视频**：[点击观看 MP4](https://yonganzhang.github.io/GeoPCE/assets/geopce-explainer.mp4)

---

## 📚 引用

```bibtex
@article{zhang2026geopce,
  title   = {A physics-coupled neural operator agent for autonomous lifecycle geothermal resource development},
  author  = {Zhang, Yongan and Zhang, Junwei and Li, Yizheng and Chen, Yuntian and Chen, Zhangxing},
  journal = {Petroleum Science},
  year    = {2026}
}
```

## 📜 开源协议

代码采用 [MIT License](LICENSE) 开源；基准数据集与文档采用 [CC-BY-4.0](https://creativecommons.org/licenses/by/4.0/) 协议发布。
