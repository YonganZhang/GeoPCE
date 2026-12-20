<p align="center">
  <img src="assets/banner_hero.svg" width="100%" alt="GeoPCE：面向二十年深层地热发电规划的物理引导智能体">
</p>

<p align="center">
  <a href="https://yonganzhang.github.io/GeoPCE/"><img src="https://img.shields.io/badge/交互式-项目官网-0E7490?style=for-the-badge&logo=googlechrome&logoColor=white" alt="项目官网"></a>
  <a href="https://yonganzhang.github.io/GeoPCE/assets/geopce-explainer.mp4"><img src="https://img.shields.io/badge/1080p-科研导读视频-A63A2B?style=for-the-badge&logo=youtube&logoColor=white" alt="导读视频"></a>
  <a href="https://huggingface.co/datasets/ZhangYA9989/GeoPCE-Geothermal-Benchmark"><img src="https://img.shields.io/badge/Hugging_Face-源数据与模型权重-FFD21E?style=for-the-badge&logo=huggingface&logoColor=black" alt="Hugging Face"></a>
  <a href="REPRODUCE.md"><img src="https://img.shields.io/badge/洁净核验脚本-7%2C161行全通过-176B5B?style=for-the-badge&logo=pytest&logoColor=white" alt="复现校验"></a>
</p>

<p align="center">
  <img src="https://img.shields.io/badge/目标期刊-Communications_Engineering-1E293B?style=flat-square" alt="Communications Engineering">
  <img src="https://img.shields.io/badge/Python-3.10+-3776AB?style=flat-square&logo=python&logoColor=white" alt="Python">
  <img src="https://img.shields.io/badge/PyTorch-神经算子-EE4C2C?style=flat-square&logo=pytorch&logoColor=white" alt="PyTorch">
  <img src="https://img.shields.io/badge/CoolProp-R245fa_ORC-0E7490?style=flat-square" alt="CoolProp">
  <img src="https://img.shields.io/badge/开源协议-MIT_%2F_CC--BY--4.0-176B5B?style=flat-square" alt="License">
</p>

<p align="center">
  <a href="README.md">English</a> · <strong>简体中文</strong>
</p>

---

## 🧭 快速导航

<p align="center">
  <a href="#-视频导览">🎬 视频导览</a> ·
  <a href="#-摘要">📄 摘要</a> ·
  <a href="#-核心贡献速览">⚡ 核心贡献</a> ·
  <a href="#-快速开始">🚀 快速开始</a> ·
  <a href="#-科普问答与动态流程图">🔬 科普问答</a> ·
  <a href="#-实验结果与实证">📊 实验结果</a> ·
  <a href="#-常见问题与排障">❓ 常见问题</a> ·
  <a href="#-仓库目录结构">🗂️ 目录结构</a> ·
  <a href="#-引用信息">📚 引用信息</a>
</p>

---

## 🎬 视频导览

### 科研成果导读

<p align="center">
  <a href="https://yonganzhang.github.io/GeoPCE/assets/geopce-explainer.mp4">
    <img src="assets/video_poster_play.png" width="100%" alt="观看 GeoPCE 1080p 科研导读视频">
  </a>
</p>

---

## 📄 摘要

深层地热能提供不受气象波动影响的零碳基荷电力，但二十年尺度的多井商业开发长期受制于三道跨系统鸿沟：温和压差下神经代理的经济排序容易失真，简化热电公式忽略了真实透平饱和与辅机泵耗，纯代理寻优也难以兼顾热突破安全与全生命周期回报。**GeoPCE** 将定向水热耦合神经算子、无参数孔隙体积质量守恒、基于 `CoolProp` 的真实工质 R245fa 滑压透平模型与靶向物理核验融为一体。在盲测非均质储层上，GeoPCE 使三维推演集成提速 **321 倍**（单模型 **963 倍**），将多井产液误差削减**逾十倍**并使平均价值排序相关性恢复至 **0.941**（解耦算子达 `0.934`），揭示 **58.1%（18/31）** 盲测储层在高流量区发生净电反转，较经验分段预设调控实现单库平均增值约 **30 万美元**——令既定井网运行价值翻倍（**2.05 倍**）、投前优选均值升至 **1.52 倍**、双视角中位价值跃升至 **2.32 倍**。

---

## ⚡ 核心贡献速览

| 图标 | 四大核心科学贡献 |
|---|---|
| 🌊 | **定向水热耦合神经算子**：由近井压力细化网络单向提取达西流速与累积扫掠特征驱动热锋面演化，在 `115` 座盲测储层上实现 `1.50%` 温度与 `0.40%` 压力平均误差及数百倍提速。 |
| ⚖️ | **近井压差失真与孔隙质量守恒闭合**：阐明 `0.25 MPa` 温和压差如何令未闭合代理的价值排序跌至零附近（`-0.023 / 0.047`）；施加无参数孔隙体积质量守恒后，产液误差骤降约 `96%`，消除约 `95%` 最优方案错选损失。 |
| ⚡ | **多储层高流量净电反转规律**：揭示真实工质 R245fa 循环在吸热饱和与泵耗抬升下，令 `58.1%`（`18/31`）盲测储层发生净电反转、平均净电较卡诺估算低 `51.1%`（`37.5%` 候选方案由盈转亏），确立透平通流面积与多井配注协同扩容准则。 |
| 🛡️ | **可迁移的物理协同智能规划**：结合验证集标定分位安全包络与不足一成（`3–7` 次）靶向物理仿真，保障全部中选方案严格落在物理运行约束之内，使既定井网发电价值翻倍（`2.05 倍`），并在 Utah FORGE 花岗岩算例上主动预警强域偏移。 |

---

## 🚀 快速开始

```bash
# 1. 克隆仓库
git clone https://github.com/YonganZhang/GeoPCE.git && cd GeoPCE

# 2. 零依赖 CPU 独立核验全部 28 个 SHA-256 校验源数据文件（含 24 张 CSV 表、3 份 JSON 与说明）、表 1 置信区间与 7,161 行式(9)-(10)规划推演（< 5 秒）
python3 scripts/ce/verify_ce_source_data.py --data-dir ce_source_data

# 3. 运行独立复现胶囊（23/23 物理不变量测试 + 离线冒烟校验）
bash code_ocean_capsule/code/run

# 4. 启动本地 L4 实时交互服务（真实 CoolProp 8.1.0 R245fa + 4,286 万参数 seed-7 EMA 权重）
python3 scripts/ce/demo_server.py
```

最小 Python 示例（直接调用独立真实工质 `CoolProp` R245fa 滑压变工况 ORC 模块）：

```python
import sys
sys.path.insert(0, "scripts/ce")
from core.orc import dispatch

# 对比 158 °C 产出卤水在 8 MWth 与 12 MWth 滑压透平通流容量下的真实净电输出
res_8mw  = dispatch([158.0], [65.0], [28.0], cap=8.0,  rating=8.0)
res_12mw = dispatch([158.0], [65.0], [28.0], cap=12.0, rating=12.0)
print(f"8 MWth 机组净电出力:  {res_8mw['cycle_MW'][0]:.3f} MWe (吸热 {res_8mw['admitted_MW'][0]:.2f} MWth)")
print(f"12 MWth 机组净电出力: {res_12mw['cycle_MW'][0]:.3f} MWe (吸热 {res_12mw['admitted_MW'][0]:.2f} MWth)")
```

---

## 🔬 科普问答与动态流程图

### 一问 · GeoPCE 如何将孔隙尺度物理直连二十年上网净电价值？

<p align="center">
  <img src="assets/overview_flow.svg" width="100%" alt="GeoPCE 跨系统工作流">
</p>

地下压力场呈全局椭圆快速平衡，而冷水锋面沿高渗优势通道定向推进。GeoPCE 顺应这一物理非对称性，从近井压力细化网络单向提取达西流速驱动迎风热锋面，经无参数孔隙体积质量守恒定标井口流量，接入真实工质 R245fa 滑压透平核算净电价值，再以不足一成的靶向 `open-DARTS` 物理仿真完成安全收益优选。

### 二问 · 为什么高精度流场代理会算错经济排名，多采热反而少发电？

<p align="center">
  <img src="assets/discovery_flow.svg" width="100%" alt="质量守恒与净电反转规律">
</p>

在约 `0.25 MPa` 的温和生产压差下，微小的近井压力残差会被局部井流公式放大逾 `20%`，彻底打乱多井净现值排名；施加全储层孔隙体积质量守恒后，流量误差骤降逾十倍，价值排序相关性恢复至 `0.94` 以上。在地面电站侧，一旦井口供热触顶 `8 MWth` 吸热上限而举升与冷却泵耗持续攀升，`58.1%（18/31）` 的盲测储层会在高流量区发生净电反转（平均净电较简化卡诺低 `51.1%`，`37.5%` 候选方案由盈转亏），唯有同步扩大滑压透平通流面积方能释放富余热焓。

### 三问 · 投入极少量关键物理仿真为何远胜大规模纯代理动态搜索？

<p align="center">
  <img src="assets/results_flow.svg" width="100%" alt="GeoPCE 多层级策略价值阶梯">
</p>

将零仿真纯代理寻优扩大六倍至 `480` 次评估，对非回退储层净现值几乎无实质增益（平均变动 `< 400` 美元）。而每库仅投入 `3` 至 `7` 次靶向物理仿真（仅占全网格耗时的 `4.2%–9.4%`），即可挽回过度保守弃选并保障全部中选方案严格落在物理运行约束之内，较预设调度单库平均增值约 `30` 万美元，使既定井网价值翻倍（`2.05 倍`）、投前优选均值升至 `1.52 倍`、中位价值跃升至 `2.32 倍`。

---

## 📊 实验结果与实证

| 运行策略 | 代理评估 | 关键物理仿真 | 估计耗时（秒） | 既定井网均值（万美元） | 调度相对预设倍数 | 对称投前优选均值（万美元） | 队列中位净现值（万美元） |
|---|---:|---:|---:|---:|---:|---:|---:|
| 经验分段预设调控 | 0 | 0 | 0 | 29.0 | `1.00×`（基准） | 48.6 | 42.3（`1.00×`） |
| 纯代理静态规划 | 77 | 0 | 34 | 42.9 | `1.48×`（`+13.8`） | 57.7（`1.19×`） | 60.1 |
| 滚动反馈调控（代理搜索） | 480 | 0 | 213 | 46.4 | `1.60×`（`+17.4`） | 60.9（`1.25×`） | 60.4 |
| 纯代理多期开环规划 | 480 | 0 | 213 | 46.6 | `1.61×`（`+17.6`） | 61.1（`1.26×`） | 60.4 |
| **物理协同智能规划（3 次）** | **77** | **3** | **458** | **58.4** | **`2.01×`（`+29.3`）** | **72.8（`1.50×`）** | **95.1（`2.25×`）** |
| **物理协同智能规划（7 次）** | **77** | **7** | **1,024** | **59.4** | **`2.05×`（`+30.4`）** | **73.9（`1.52×`）** | **98.1（`2.32×`）** |
| 77 方案静态网格上界基准 | 0 | 77 | 10,888 | 59.8 | `2.06×`（`+30.7`） | 74.2（`1.53×`） | 99.5（`2.35×`） |

*注：全部代理衍生策略共用 77 方案静态预筛锚点（34 秒）；滚动反馈与多期开环各增加 213 秒规划期代理搜索（480 次评估；滚动反馈在执行中另读取年度 open-DARTS 温度场状态）。*

<details>
<summary>📈 展开机制对照表：28 座前瞻盲测储层（2,156 方案）全储层质量守恒闭合实证</summary>

| 代理模型变体 | 全储层质量守恒 | 最小年流量误差 (kg/s) | 年均总流量误差 (kg/s) | 平均价值排序 ρ | 最优方案错选损失（万美元） | 可行域误判（共 28 库） |
|---|---|---:|---:|---:|---:|---:|
| 解耦基线 Base PCNO | 关闭 | 3.75 | 4.08 | 0.047 | 39.59 | 4 座 |
| 解耦基线 Base PCNO | 开启 | 0.12 | 0.16 | 0.934 | 2.29 | 4 座 |
| GeoPCE 耦合算子 | 关闭 | 3.75 | 3.95 | -0.023 | 52.35 | 2 座 |
| **GeoPCE 耦合算子** | **开启** | **0.13** | **0.16** | **0.941** | **2.15** | **2 座** |

</details>

<details>
<summary>🖼️ 展开论文高清图件（正文图 1–5 及可编辑架构图补充图 1）</summary>

- **补充图 1（总架构图 + 可编辑 PPTX）**：[`figures/supp_fig1_architecture.png`](figures/supp_fig1_architecture.png) · [`figures/Supplementary_Fig_1_architecture.pptx`](figures/Supplementary_Fig_1_architecture.pptx)
- **图 1（20 年三维温压场重构）**：[`figures/fig1_field.png`](figures/fig1_field.png)
- **图 2（115 座盲测储层基准）**：[`figures/fig2_benchmark.png`](figures/fig2_benchmark.png)
- **图 3（多井冷锋调控机制）**：[`figures/fig3_control.png`](figures/fig3_control.png)
- **图 4（采热增长与净电饱和）**：[`figures/fig4_distributions.png`](figures/fig4_distributions.png)
- **图 5（供热与发电帕累托分异）**：[`figures/fig5_pareto.png`](figures/fig5_pareto.png)

</details>

---

## ❓ 常见问题与排障

- **没有 GPU 如何一键核验论文全部核心数据？** 直接运行 `python3 scripts/ce/verify_ce_source_data.py --data-dir ce_source_data`，仅需 Python 标准库、NumPy 与 pandas，5 秒内完成全部 28 份 SHA-256 校验、表 1 双视角自助法置信区间、全部 7,161 行式(9)–(10)规划重演、31 库 ORC 扫描与 Utah FORGE 核验。
- **如何体验本地真实 CoolProp R245fa 热力学求解与已训练神经算子实时交互？** 通过 `conda env create -f environment.yml` 配置环境后运行 `python3 scripts/ce/demo_server.py` 并访问 `http://127.0.0.1:8765/`；本地服务支持实时 `CoolProp 8.1.0` R245fa 扫描、7,161 行式 (9)–(10) 规划核验与 `4,286 万`参数 `geopce_v31_seed7` EMA 权重真实前向推演（自动按 SHA-256 从 Hugging Face 拉取缓存）。静态 GitHub Pages 官网（[`yonganzhang.github.io/GeoPCE`](https://yonganzhang.github.io/GeoPCE/)）则自动衔接经校验的离线 `ce_site_data.json` 数据包，零 404 报错。
- **已训练好的三组 GeoPCE 权重存放在哪里？** 全部三组已训练模型权重与基准构件包公开托管于 Hugging Face：[`ZhangYA9989/GeoPCE-Geothermal-Benchmark`](https://huggingface.co/datasets/ZhangYA9989/GeoPCE-Geothermal-Benchmark)。

---

## 🗂️ 仓库目录结构

| 路径 | 内容说明 |
|---|---|
| `src/geopce/` | 定向水热耦合神经算子与无参数孔隙体积质量守恒投影模块 |
| `scripts/ce/core/orc.py` | 独立 `CoolProp` `HEOS` R245fa 变工况滑压有机朗肯循环模块 |
| `scripts/ce/verify_ce_source_data.py` | 洁净环境零硬编码源数据核验脚本（28 份 SHA-256 与 7,161 行推演重算） |
| `scripts/ce/demo_server.py` | 本地 `L4` 实时物理计算后端（`/api/samples`、`/api/run-input-file`、`/api/orc-simulate`、`/api/plan-verify`、`/api/operator-probe`） |
| `scripts/ce/input_files.py` | 标准化 `.json` 储层工况与 20 年 `.csv` 日程上传解析及校验引擎 |
| `docs/assets/samples/` | 六套可下载/可上传的标准基准输入文件（`01`–`05` `.json` 场景 + `06` 二十年 `.csv` 生产日程） |
| `scripts/ce/live_operator.py` | 经 SHA-256 校验的 `4,286 万`参数 `geopce_v31_seed7` EMA 神经算子与质量守恒推理模块 |
| `code_ocean_capsule/` | 独立自包含复现胶囊（`bash code/run`，23/23 项核验全通过） |
| `ce_source_data/` | 完整 `28` 个 SHA-256 校验源数据文件（含 24 张 CSV 表、3 份 JSON 与说明） |
| `docs/` | 中英双语交互式项目官网（托管于 `https://yonganzhang.github.io/GeoPCE/`） |
| `figures/` | 论文主图 1–5、补充图 1–5 与可编辑架构图 `Supplementary_Fig_1_architecture.pptx` |
| `tests/` | 核心物理不变量与数学自检测试集 |

---

## 📄 论文与公开资源

- **交互式项目官网**：[https://yonganzhang.github.io/GeoPCE/](https://yonganzhang.github.io/GeoPCE/)
- **1080p 科研成果导读视频**：[https://yonganzhang.github.io/GeoPCE/assets/geopce-explainer.mp4](https://yonganzhang.github.io/GeoPCE/assets/geopce-explainer.mp4)
- **公开数据集与模型权重（Hugging Face）**：[https://huggingface.co/datasets/ZhangYA9989/GeoPCE-Geothermal-Benchmark](https://huggingface.co/datasets/ZhangYA9989/GeoPCE-Geothermal-Benchmark)
- **复现指南与数据卡片**：[`REPRODUCE.md`](REPRODUCE.md) · [`DATA_CARD.md`](DATA_CARD.md)

---

## 📚 引用信息

```bibtex
@misc{zhang2026geopce,
  title   = {Lifecycle power planning for multi-well geothermal systems with a physics-guided agent},
  author  = {Zhang, Yongan and Zhang, Junwei and Li, Yizheng and Gong, An and Chen, Yuntian and Chen, Zhangxing},
  year    = {2026},
  note    = {Preprint / Manuscript prepared for Communications Engineering},
  url     = {https://github.com/YonganZhang/GeoPCE}
}
```

## 📜 开源协议

代码与核验脚本采用 [MIT 协议](LICENSE) 开源（其中沿用的上游储层网格工具 `src/geopce/physics.py` 保留原 GPL-3.0 署名许可），基准数据与源数据归档采用 **CC-BY-4.0** 协议发布。
