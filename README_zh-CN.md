<div align="center">

<img src="docs/assets/banner.svg" alt="Humanoid Command-Age Benchmark 横幅" width="100%">

<br><br>

[![Verify archived results](https://github.com/Cans518/humanoid-command-age-benchmark/actions/workflows/verify.yml/badge.svg)](https://github.com/Cans518/humanoid-command-age-benchmark/actions/workflows/verify.yml)
[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.24693296.svg)](https://doi.org/10.5281/zenodo.24693296)
[![Release](https://img.shields.io/github/v/release/Cans518/humanoid-command-age-benchmark?color=165682)](https://github.com/Cans518/humanoid-command-age-benchmark/releases)
[![Companion Site](https://img.shields.io/badge/配套网站-50Hz_交互式遥测-0c806a)](https://humanoid-digital-twin-rta-2026.mzees.cn)
[![License: MIT](https://img.shields.io/badge/License-MIT-314b66.svg)](LICENSE)
[![Python](https://img.shields.io/badge/Python-3.8_%7C_3.10_%7C_3.12-3776ab.svg)](pyproject.toml)

[English](README.md) · **简体中文**

*Liang Li, Yuhang Xie, Zhengrong Wang, and Haolin Fei*

[项目概览](#项目概览) · [核心实验发现](#核心实验发现) · [快速开始](#快速开始) · [文档导航](#文档导航) · [训练与评估包](#策略训练与评估isaac-lab) · [引用信息](#引用信息)

</div>

---

## 项目概览

> **核心问题：** 当 **29 自由度浮动基座人形机器人** 将 50 Hz 全身强化学习控制策略卸载至边缘服务器时，工业网络中的持续时延、TSN 抖动与突发丢包如何直接耦合到双足动平衡稳定性？

本开源仓库为论文 ***Communications-Aware Whole-Body Digital Twin and Command-Age Runtime Assurance for Networked Humanoid Control*** 的官方代码、数据与模型归档，包含三大可复现模块：

1. **通信感知 MuJoCo 全身数字孪生与基准测试（`experiment/`）**：在锁定的 **智元远征 A3**（58.0 kg，160 维观测）与 **宇树 G1**（33.3 kg，164 维观测含 4 维质心平衡代理）模型上执行 148.18 s（7,409 步 @ 50 Hz，200 Hz 物理积分）太极全身激励序列，系统对比纯边缘零阶保持（**Hold**）、基于指令龄的确定性运行时保障（**Command-Age RTA**，$A_k > \tau_{\max} h$）以及上下半身空间切分（**Split 15+14 DOF**），总计 **852 次全身仿真**与 **104 次固定躯干机械臂对照实验**。
2. **双平台 Isaac Lab 训练与评估交付包（`training/`）**：包含原始人体 BVH 动捕数据、50 Hz 重定向参考轨迹、末阶段 PPO 训练与评估代码、断点优化器状态、导出的 PyTorch/ONNX 最终策略权重及锁定机器人资产，全部 210 个文件均受 `SHA256SUMS` 校验保护。
3. **零依赖 50 Hz 交互式配套网站（`website/`）**：在线部署于 [humanoid-digital-twin-rta-2026.mzees.cn](https://humanoid-digital-twin-rta-2026.mzees.cn)，支持双平台同步视频演示、50 Hz 波形滑块检查、800 次随机信道安全—算力前沿交互图及桌面 CPU 推理尾时延 CCDF 浏览。

<p align="center">
  <img src="docs/figures/control_loop.png" alt="通信感知全身控制与指令龄 RTA 架构图" width="96%">
</p>

---

## 核心实验发现

> [!IMPORTANT]
> **任务完成判据：** MuJoCo 任务完成定义为在两项躯干包络阈值内完整运行至第 $T = 7{,}409$ 步（148.18 s）：躯干绝对高度误差 $|\Delta z_k| \le 0.25\text{ m}$ 且竖直投影重力误差 $\le 0.8$。详见 [`docs/BENCHMARK_SPEC.md`](docs/BENCHMARK_SPEC.md)。

| 基准维度 | 关键定量发现（MuJoCo 双躯干阈值完成度） |
| :--- | :--- |
| **固定基座盲区 vs. 浮动基座失稳悬崖** | 在 80 ms 持续时延下，7 自由度固定躯干 A3 左臂仅平滑退化（腕部偏差 **61.61 mm**）；而全身边缘 Hold 在任意非零时延下均提前终止——80 ms 时 A3 仅存活 **1.10 s**、G1 仅存活 **2.60 s**，正向机械功率暴增至基线的 **16.6×–86×**（A3 在 60 ms 达 **108×**）。 |
| **相同丢包率（4.97%）下的突发敏感性** | 将 368/7,409 次丢包聚簇为 4 步连续突发块，使 A3 Hold 完成率从分散丢包时的 **14/16（87.5%）** 骤降至突发丢包时的 **9/16（56.2%）**。 |
| **指令龄运行时保障 RTA（$\tau_{\max}=0$）** | 精确复现零时延基线，在全部五类合成工业信道上对双平台均实现 **16/16（100%）** 完成率；在突发/Gilbert–Elliott 衰落下仅需 **4.97%–6.01%**（中位数）本地回退调用，1 步 TSN 抖动下需 **15.12%**，混合 5G 流量下需 **68.48%**。 |
| **上下半身空间切分（15+14 DOF）** | 将 15 个下肢/腰部关节留在本地实时推理、14 个双臂关节经网络下发，可将混合信道完成率从 **0/16** 提升至 **10/16（A3）** 与 **16/16（G1）**；但 80 ms 持续臂部时延仍在 G1 上造成高达 **410.8 mm** 的腕部偏离。 |
| **支撑相位失稳富集与 CPU 推理时延** | 汇总五类接收策略后，A3 有 **35/105** 次终止落在规划内部单支撑期（仅占参考时长 8.7%，富集倍数 **3.85×**；G1 为 **1.16×**）。单线程 AMD64 桌面 CPU 策略前向传播 P99.9 时延为 **0.093–0.324 ms**（7,409 次采样；不含完整机载控制回路开销）。 |

<p align="center">
  <img src="docs/figures/delay_cliff.png" alt="持续时延扫描对比图" width="96%">
</p>

<p align="center">
  <img src="docs/figures/channel_rta.png" alt="五类合成工业信道与 RTA 安全算力权衡图" width="96%">
</p>

---

## 快速开始

### 1. 一键复核归档数据表、论文图表与 SHA-256 校验（< 10 秒）

```bash
git clone https://github.com/Cans518/humanoid-command-age-benchmark.git
cd humanoid-command-age-benchmark
python -m pip install -r requirements.txt

# 完整运行本地 CI 验证（语法检查、JSON 校验、210 文件 SHA-256、数据表与图 2–6 重绘）
make verify
```

不使用 `make`（如 Windows PowerShell）时可直接执行：

```bash
python experiment/print_tables.py      # 仅依赖 Python 标准库打印全部论文表格
python experiment/make_arch_fig.py     # 生成图 2 -> source/control_loop.pdf
python experiment/figures.py           # 自动比对 summary_report.json 并重绘图 3–6
```

### 2. 重跑完整 MuJoCo 闭环物理仿真（852 + 104 轮）

> [!TIP]
> 运行物理仿真前务必将 BLAS 线程数固定为 `1`，以保证闭环物理轨迹的可重复性。新结果将输出至 `experiment/rerun/`，不会覆盖 `experiment/raw_data/` 归档记录。

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1

cd experiment
python latency_benchmark.py            # 桌面 CPU 前向推理时延测量 -> ./rerun/
python wholebody_benchmark.py          # 852 次全身 MuJoCo 闭环仿真 -> ./rerun/
python record_showcase_traces.py       # 录制图 5 典型对比时序轨迹 -> ./rerun/
python arm_benchmark.py ../training rerun  # 104 次 7-DOF 固定躯干机械臂对照实验
```

---

## 文档导航

| 文档 | 内容说明 |
| :--- | :--- |
| [**`docs/REPRODUCTION.md`**](docs/REPRODUCTION.md) | 锁定依赖版本（Python 3.8/3.10/3.12）、Linux/PowerShell 线程固定命令、全流程复现与校验和 |
| [**`docs/BENCHMARK_SPEC.md`**](docs/BENCHMARK_SPEC.md) | A3/G1 模型参数、指令龄定义、五类工业信道数学模型与接收策略技术规范 |
| [**`docs/DATASET_CARD.md`**](docs/DATASET_CARD.md) | 全部归档 CSV/NPZ/JSON 文件清单、37 列字段定义与许可边界说明 |
| [**`training/README.md`**](training/README.md) | 双平台 Isaac Lab 训练与评估完整中文交付说明及上游许可声明 |
| [**`website/README.md`**](website/README.md) | 交互式配套网站源码与本地预览 / Cloudflare Workers 部署说明 |
| [**`CONTRIBUTING.md`**](CONTRIBUTING.md) | 贡献指南、结果差异反馈规范与 Pull Request 检查清单 |

---

## 策略训练与评估（Isaac Lab）

在已按 [`training/environment/README.md`](training/environment/README.md) 配置好环境的 Linux NVIDIA GPU 工作站上运行：

```bash
cd training
sha256sum -c SHA256SUMS
mkdir -p runs

# 复跑最后一轮 PPO 训练（A3: 200 次更新 + 40% 输出层混合；G1: 125 次更新 + ONNX 导出）
python run.py a3 train --output runs/a3
python run.py g1 train --output runs/g1

# 评估导出策略（末尾可加 --smoke 进行 25 步环境快速检查）
python run.py a3 evaluate --independent --output runs/a3_independent
python run.py g1 evaluate --output runs/g1_final
```

---

## 引用信息

如果本基准测试、代码或数据集对您的研究有所帮助，欢迎通过 GitHub 页面右侧的 **Cite this repository**（[`CITATION.cff`](CITATION.cff)）或下方 BibTeX 引用（Zenodo 永久归档 DOI：[`10.5281/zenodo.24693296`](https://doi.org/10.5281/zenodo.24693296)）：

```bibtex
@software{li2026humanoid_command_age_code,
  title     = {Humanoid Command-Age Benchmark: Communications-Aware Whole-Body Digital Twin and Runtime Assurance},
  author    = {Li, Liang and Xie, Yuhang and Wang, Zhengrong and Fei, Haolin},
  year      = {2026},
  version   = {v1.0.0},
  publisher = {Zenodo},
  doi       = {10.5281/zenodo.24693296},
  url       = {https://doi.org/10.5281/zenodo.24693296}
}
```

## 开源许可

本项目代码与文档采用 [MIT License](LICENSE) 开源；动作数据、训练输入、策略权重与实验记录作为研究制品发布；捆绑的第三方软件与机器人资产保留其原始许可协议，详见 [`training/README.md`](training/README.md#来源与验证)。
