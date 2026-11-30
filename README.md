<div align="center">

# Humanoid Command-Age Benchmark

### Communications-Aware Whole-Body Digital Twin & Command-Age Runtime Assurance for Networked Humanoid Control

[![Verify archived results](https://github.com/Cans518/humanoid-command-age-benchmark/actions/workflows/verify.yml/badge.svg)](https://github.com/Cans518/humanoid-command-age-benchmark/actions/workflows/verify.yml)
[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.24693296.svg)](https://doi.org/10.5281/zenodo.24693296)
[![Release](https://img.shields.io/github/v/release/Cans518/humanoid-command-age-benchmark?color=0b6e99)](https://github.com/Cans518/humanoid-command-age-benchmark/releases)
[![Companion Site](https://img.shields.io/badge/Companion_Site-Interactive_50Hz_Telemetry-1a7f64)](https://humanoid-digital-twin-rta-2026.mzees.cn)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![Python](https://img.shields.io/badge/Python-3.12_%7C_3.8-3776ab.svg)](requirements.txt)

*Liang Li, Yuhang Xie, Zhengrong Wang, and Haolin Fei*

[Overview](#overview) · [Key Results](#key-results) · [Quickstart](#reproduce-archived-tables-and-figures) · [Training Package](#train-and-evaluate-policies-isaac-lab) · [Repository Layout](#repository-structure) · [Citation](#citation)

</div>

---

## Overview

How does industrial network timing—delay, jitter, and burst packet loss—affect a **29-DOF floating-base humanoid** when its 50 Hz learned whole-body policy is offloaded to an edge server?

This repository accompanies *Communications-Aware Whole-Body Digital Twin and Command-Age Runtime Assurance for Networked Humanoid Control*. It provides both:

1. **A communications-aware MuJoCo whole-body digital twin and benchmark (`experiment/`)** comparing three receiver/placement designs—pure edge zero-order **Hold**, deterministic **command-age Runtime Assurance (RTA)** fallback ($A_k > \tau_{\max} h$), and morphological **lower/upper-body Split** placement—across **852 full-body rollouts** and **104 fixed-torso arm runs** on locked **AgiBot Expedition A3** (58.0 kg, 160-D obs) and **Unitree G1** (33.3 kg, 164-D obs with a 4-D CoM balance proxy) models tracking a 148.18 s (7,409-tick) Tai Chi excitation sequence at 200 Hz physics integration.
2. **The dual-platform Isaac Lab training and evaluation package (`training/`)**, including the original human BVH motion capture, 50 Hz retargeted reference trajectories, final-stage PPO code, starting optimizer checkpoints, exported PyTorch/ONNX policies, and locked robot simulation assets.

Explore interactive 50 Hz telemetry and synchronized simulation videos on the **[Companion Website](https://humanoid-digital-twin-rta-2026.mzees.cn)**.

<p align="center">
  <img src="docs/figures/control_loop.png" alt="Cyber-physical whole-body control and command-age RTA architecture" width="96%">
</p>

---

## Key Results

| Benchmark Dimension | Key Quantitative Finding (MuJoCo Two-Torso-Threshold Completion) |
| :--- | :--- |
| **Fixed-Torso Blind Spot vs. Floating-Base Cliff** | At 80 ms sustained delay, the 7-DOF fixed-torso A3 arm degrades smoothly (61.61 mm wrist deviation), whereas full-body edge Hold terminates at every nonzero delay—down to **1.10 s** on A3 and **2.60 s** on G1. |
| **Burstiness at Equal PER (4.97%)** | Clustering 368/7,409 drops into 4-tick blocks drops A3 Hold completion from **14/16 (87.5%)** under spaced loss to **9/16 (56.2%)** under blockwise bursts. |
| **Command-Age RTA ($\tau_{\max}=0$)** | Reproduces the zero-delay baseline and achieves **16/16 completions** per platform across all five synthetic channels, requiring a median **4.97%–6.01%** local calls under burst/Gilbert–Elliott fading, **15.12%** under 1-tick TSN jitter, and **68.48%** under mixed bursts and jitter. |
| **Morphological Spatial Split (15+14 DOF)** | Keeping 15 lower-body/waist DOF fresh onboard while networking 14 arm DOF lifts mixed-channel completion from **0/16** to **10/16** (A3) and **16/16** (G1), though sustained 80 ms arm delay still causes up to **410.8 mm** wrist separation on G1. |
| **Support-Phase Concentration & CPU Timing** | Across all five receivers, **35/105** A3 terminations fall in planned interior single support (8.7% reference time share, 3.85×). Single-threaded AMD64 desktop policy-forward P99.9 latency is **0.093–0.324 ms** (7,409 inputs; excludes full onboard control loop). |

<p align="center">
  <img src="docs/figures/delay_cliff.png" alt="Sustained command delay sweep: full-body hold vs split placement vs fixed-torso arm" width="96%">
</p>

<p align="center">
  <img src="docs/figures/channel_rta.png" alt="Five synthetic industrial channel profiles and command-age RTA completion vs local fallback calls" width="96%">
</p>

---

## Reproduce Archived Tables and Figures

Run all commands from the repository root.

### 1. Print archived summary tables (Python stdlib only)

```bash
python experiment/print_tables.py
```

### 2. Verify aggregates and regenerate Figures 2–6 (Python 3.12)

```bash
python -m pip install -r requirements.txt
python experiment/make_arch_fig.py
python experiment/figures.py
```

This writes five publication PDFs under `source/` and PNG previews under `experiment/raw_data/`. `figures.py` automatically verifies every recalculated aggregate against `experiment/raw_data/summary_report.json` and raises an error on any mismatch.

### 3. Re-run full physics simulations (MuJoCo + PyTorch)

The whole-body and latency scripts automatically read assets, motions, and weights from `training/` (override via `TICPS_ARCHIVE=/abs/path/to/training`). Pin single-threaded BLAS before launching Python to keep closed-loop trajectories deterministic:

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1

cd experiment
python latency_benchmark.py            # Desktop CPU forward-pass timing -> ./rerun/
python wholebody_benchmark.py          # 852 full-body MuJoCo rollouts  -> ./rerun/
python record_showcase_traces.py       # Paired Fig. 5 showcase traces  -> ./rerun/
python arm_benchmark.py ../training rerun  # 104 fixed-torso 7-DOF arm runs
```

> **Note:** See [experiment/REPRODUCE.txt](experiment/REPRODUCE.txt) for pinned Python 3.8/3.12 dependency versions, SHA-256 input checksums, PowerShell thread commands, and Figure 1 video-frame notes.

---

## Experiment Records

| Archived Dataset | Runs | Description |
| :--- | ---: | :--- |
| [`experiment/raw_data/validation_results.csv`](experiment/raw_data/validation_results.csv) | 12 | Initial & exported actors across $\Delta v_x \in \{0, \pm 0.03\}$ m/s |
| [`experiment/raw_data/delay_sweep_results.csv`](experiment/raw_data/delay_sweep_results.csv) | 40 | Sustained 0–80 ms delays: full-body Hold vs. spatial Split |
| [`experiment/raw_data/network_rta_results.csv`](experiment/raw_data/network_rta_results.csv) | 800 | 2 platforms × 5 synthetic channels × 16 paired seeds × 5 receivers |
| [`experiment/arm_results.csv`](experiment/arm_results.csv) | 104 | Reduced 7-DOF fixed-torso A3 left-arm contrast benchmark |
| [`experiment/raw_data/timeseries_traces.npz`](experiment/raw_data/timeseries_traces.npz) | 20 | Selected 50 Hz closed-loop time histories |
| [`experiment/raw_data/inference_latency_raw.npz`](experiment/raw_data/inference_latency_raw.npz) | 4 × 7,409 | Desktop CPU forward-pass samples (PyTorch & NumPy; G1 ONNX in summary CSV) |

---

## Train and Evaluate Policies (Isaac Lab)

To reproduce the final PPO training stages on a Linux NVIDIA GPU workstation with the pinned Isaac Lab environment ([Environment setup](training/environment/README.md) · [中文训练与评估说明](training/README.md)):

```bash
cd training
sha256sum -c SHA256SUMS
mkdir -p runs

# Reproduce final PPO stages (A3: 200 updates + 40% output blend; G1: 125 updates + ONNX export)
python run.py a3 train --output runs/a3
python run.py g1 train --output runs/g1

# Evaluate exported policies
python run.py a3 evaluate --independent --output runs/a3_independent
python run.py g1 evaluate --output runs/g1_final
```

| Training Asset | AgiBot Expedition A3 | Unitree G1 |
| :--- | :--- | :--- |
| Training & evaluation source | [`training/robots/a3/src/`](training/robots/a3/src/) | [`training/robots/g1/src/`](training/robots/g1/src/) |
| 50 Hz reference motion (7,410 frames) | [`training/robots/a3/target/`](training/robots/a3/target/) | [`training/robots/g1/target/`](training/robots/g1/target/) |
| Starting checkpoints & optimizer states | [`training/robots/a3/training_inputs/`](training/robots/a3/training_inputs/) | [`training/robots/g1/training_inputs/`](training/robots/g1/training_inputs/) |
| Exported final policies | [`final.pt`](training/robots/a3/models/final.pt) | [`final.pt`](training/robots/g1/models/final.pt) · [`final.onnx`](training/robots/g1/models/final.onnx) |
| Shared human motion capture | [`training/mocap/2_TaiJi01_Skeleton0.bvh`](training/mocap/2_TaiJi01_Skeleton0.bvh) | [`training/mocap/2_TaiJi01_Skeleton0.bvh`](training/mocap/2_TaiJi01_Skeleton0.bvh) |

---

## Repository Structure

```text
humanoid-command-age-benchmark/
├── .github/workflows/verify.yml   # CI: compiles scripts, checks tables, regenerates Figs. 2–6
├── docs/figures/                  # Publication preview figures for README
├── experiment/                    # Communications-aware MuJoCo digital twin & analysis
│   ├── wholebody_benchmark.py     #   29-DOF floating-base rollout engine (852 runs)
│   ├── arm_benchmark.py           #   7-DOF fixed-torso left-arm baseline (104 runs)
│   ├── network_channels.py        #   Synthetic 20 ms downlink channel profiles
│   ├── command_channel.py         #   Timestamped queue & command-age receiver logic
│   ├── latency_benchmark.py       #   Single-threaded desktop CPU inference profiler
│   ├── figures.py                 #   Aggregate verification & Figs. 3–6 generator
│   ├── make_arch_fig.py           #   Architecture diagram generator (Fig. 2)
│   ├── print_tables.py            #   Manuscript table printer
│   ├── REPRODUCE.txt              #   Detailed replication guide & SHA-256 input inventory
│   └── raw_data/                  #   Archived CSV, NPZ, and JSON benchmark results
├── training/                      # Dual-platform Isaac Lab training & evaluation package
│   ├── run.py                     #   Unified CLI for A3/G1 training and evaluation
│   ├── mocap/                     #   Original human Tai Chi BVH recording
│   ├── robots/{a3,g1}/            #   Sources, targets, checkpoints, models, URDFs, configs
│   ├── environment/               #   Pinned Isaac Lab / PyTorch lockfiles & setup guide
│   ├── vendor/whole_body_tracking/#   Locked BeyondMimic task & G1 description assets
│   └── SHA256SUMS                 #   Integrity checksums for the training package
├── CITATION.cff                   # Standardized citation metadata (GitHub & Zenodo)
├── CHANGELOG.md                   # Release history
├── LICENSE                        # MIT License (project code & docs)
└── requirements.txt               # Python 3.12 verification & plotting dependencies
```

---

## Scope and Modeling Boundaries

- **Completion Criterion:** MuJoCo task completion is defined as reaching the final tick ($T = 7{,}409$, 148.18 s) within two torso envelopes: absolute height error $|\Delta z_k| \le 0.25\text{ m}$ and absolute vertical projected-gravity error $\le 0.8$. The archived Isaac Lab evaluator additionally enforces 0.25 m vertical tolerances on the feet and wrists; the nominal 0 ms G1 MuJoCo trajectory crosses the archived right-wrist tolerance at 126.80 s while remaining within both torso thresholds through 148.18 s.
- **Synthetic Channel Abstraction:** All five industrial channel profiles are application-level arrival/drop schedules quantized to the 20 ms policy tick under ideal uplink feedback and synchronized 50 Hz clocks; no measured cellular trace or PHY-layer wireless simulation is claimed.
- **Pre-Deployment Digital Twin:** Results represent pre-deployment sim-to-sim co-design benchmarking on flat rigid ground without payloads, tooling contact, or physical hardware trials. Desktop CPU latency measures single-threaded neural forward passes only and excludes observation assembly, packet I/O, 200 Hz servo execution, and RT-PREEMPT embedded scheduling.

---

## Citation

If you find this benchmark, codebase, or dataset useful, please cite:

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

Metadata is also available via [`CITATION.cff`](CITATION.cff) (or GitHub's **"Cite this repository"** button). Archived on Zenodo under DOI [`10.5281/zenodo.24693296`](https://doi.org/10.5281/zenodo.24693296).

---

## Contributing & License

- **Contributing:** When reporting a result discrepancy, please include the script, Python/dependency versions, platform, channel profile, and seed. For analysis changes, run `python experiment/figures.py` and report any metric deltas against archived summaries.
- **License:** Project software and documentation are released under the [MIT License](LICENSE). Motion data, training inputs, policies, and experiment records are distributed as research artifacts. Bundled third-party software and robot assets retain their respective licenses—see [Asset and Software Notices](training/README.md#来源与验证).
