<div align="center">

<img src="docs/assets/banner.svg" alt="Humanoid Command-Age Benchmark — Communications-Aware Whole-Body Digital Twin & Command-Age RTA" width="100%">

<br><br>

[![Verify archived results](https://github.com/Cans518/humanoid-command-age-benchmark/actions/workflows/verify.yml/badge.svg)](https://github.com/Cans518/humanoid-command-age-benchmark/actions/workflows/verify.yml)
[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.24693296.svg)](https://doi.org/10.5281/zenodo.24693296)
[![Release](https://img.shields.io/github/v/release/Cans518/humanoid-command-age-benchmark?color=165682)](https://github.com/Cans518/humanoid-command-age-benchmark/releases)
[![Companion Site](https://img.shields.io/badge/Companion_Site-Interactive_50Hz_Telemetry-0c806a)](https://humanoid-digital-twin-rta-2026.mzees.cn)
[![License: MIT](https://img.shields.io/badge/License-MIT-314b66.svg)](LICENSE)
[![Python](https://img.shields.io/badge/Python-3.8_%7C_3.10_%7C_3.12-3776ab.svg)](pyproject.toml)

**English** · [简体中文](README_zh-CN.md)

*Liang Li, Yuhang Xie, Zhengrong Wang, and Haolin Fei*

[Overview](#overview) · [Key Results](#key-results) · [Quickstart](#quickstart) · [Documentation](#documentation-hub) · [Training Package](#train-and-evaluate-policies-isaac-lab) · [Repository Layout](#repository-structure) · [Citation](#citation)

</div>

---

## Overview

> **Research Question:** How do industrial network timing impairments—sustained delay, TSN jitter, and burst packet loss—affect a **29-DOF floating-base humanoid** when its 50 Hz learned whole-body policy is offloaded to an edge server?

This open-source repository accompanies ***Communications-Aware Whole-Body Digital Twin and Command-Age Runtime Assurance for Networked Humanoid Control***. It unifies three reproducible pillars:

1. **Communications-Aware MuJoCo Digital Twin & Benchmark (`experiment/`)** — Evaluates pure edge zero-order **Hold**, deterministic **command-age Runtime Assurance (RTA)** fallback ($A_k > \tau_{\max} h$), and morphological **lower/upper-body Split (15+14 DOF)** placement across **852 full-body rollouts** and **104 fixed-torso arm baselines** on locked **AgiBot Expedition A3** (58.0 kg, 160-D obs) and **Unitree G1** (33.3 kg, 164-D obs with 4-D CoM balance proxy) models tracking a 148.18 s (7,409-tick) Tai Chi sequence at 200 Hz physics integration.
2. **Dual-Platform Isaac Lab Training & Evaluation Package (`training/`)** — Ships the original human BVH motion capture, 50 Hz retargeted reference trajectories, final-stage PPO scripts, starting optimizer states, exported PyTorch/ONNX policies, and locked robot assets verified by 210 SHA-256 checksums.
3. **Interactive 50 Hz Companion Website (`website/`)** — Zero-dependency interactive explorer ([live portal](https://humanoid-digital-twin-rta-2026.mzees.cn)) for inspecting synchronized dual-platform execution videos, 50 Hz waveforms, safety–compute Pareto frontiers, and desktop tail-latency CCDFs.

```mermaid
flowchart LR
  subgraph EDGE["Edge Compute Tier (50 Hz, h = 20 ms)"]
    REF["Reference Motion<br/>7,409 ticks · 148.18 s"] --> POL["Learned Policy π_θ<br/>A3: 160→29 · G1: 164→29"]
  end
  subgraph NET["Synthetic Industrial Network Fabric"]
    CH["Timestamped Downlink<br/>Delay / Spaced / Burst / TSN / 5G URLLC / GE"]
  end
  subgraph ROBOT["Onboard Robot Tier (AgiBot A3 / Unitree G1)"]
    RTA["Command-Age Receiver<br/>Hold · RTA (A_k > τ_max·h) · Split (15+14)"]
    LOC["Local Policy Copy<br/>CPU P99.9 ≤ 0.324 ms"]
    PD["200 Hz Joint PD Servos<br/>29-DOF MuJoCo Digital Twin"]
    RTA <--> LOC
    RTA --> PD
  end
  POL -->|"a_j"| CH -->|"a_{s_k}, A_k"| RTA
  PD -.->|"Live Proprioceptive State Feedback"| POL
```

<p align="center">
  <img src="docs/figures/control_loop.png" alt="Cyber-physical whole-body control and command-age RTA architecture" width="96%">
</p>

---

## Key Results

> [!IMPORTANT]
> **Evaluation Contract:** MuJoCo task completion is reaching $T = 7{,}409$ ticks (148.18 s) within two torso envelopes: $|\Delta z_k| \le 0.25\text{ m}$ and vertical projected-gravity error $\le 0.8$. See [`docs/BENCHMARK_SPEC.md`](docs/BENCHMARK_SPEC.md) for the exact Isaac Lab end-effector distinction.

| Benchmark Dimension | Key Quantitative Finding (MuJoCo Two-Torso-Threshold Completion) |
| :--- | :--- |
| **Fixed-Torso Blind Spot vs. Floating-Base Cliff** | At 80 ms sustained delay, the 7-DOF fixed-torso A3 arm degrades smoothly (**61.61 mm** wrist deviation), whereas full-body edge Hold terminates at every nonzero delay—down to **1.10 s** on A3 and **2.60 s** on G1 (mean positive power **16.6×–86×** baseline; A3 peaks at **108×** at 60 ms). |
| **Burstiness at Equal PER (4.97%)** | Clustering 368/7,409 drops into 4-tick blocks drops A3 Hold completion from **14/16 (87.5%)** under spaced loss to **9/16 (56.2%)** under blockwise bursts. |
| **Command-Age RTA ($\tau_{\max}=0$)** | Reproduces the zero-delay baseline and achieves **16/16 (100%) completions** per platform across all five synthetic channels, requiring a median **4.97%–6.01%** local calls under burst/Gilbert–Elliott fading, **15.12%** under 1-tick TSN jitter, and **68.48%** under mixed bursts and jitter. |
| **Morphological Spatial Split (15+14 DOF)** | Keeping 15 lower-body/waist DOFs fresh onboard while networking 14 arm DOFs lifts mixed-channel completion from **0/16** to **10/16** (A3) and **16/16** (G1), though sustained 80 ms arm delay still causes up to **410.8 mm** wrist separation on G1. |
| **Support-Phase Concentration & CPU Timing** | Pooled across all five receivers, **35/105** A3 terminations fall in planned interior single support (8.7% reference time share, **3.85×**; G1 **1.16×**). Single-threaded AMD64 desktop forward-pass P99.9 latency is **0.093–0.324 ms** (7,409 inputs; excludes full onboard control loop). |

<p align="center">
  <img src="docs/figures/delay_cliff.png" alt="Sustained command delay sweep: full-body hold vs split placement vs fixed-torso arm" width="96%">
</p>

<p align="center">
  <img src="docs/figures/channel_rta.png" alt="Five synthetic industrial channel profiles and command-age RTA completion vs local fallback calls" width="96%">
</p>

<details>
<summary><strong>More Publication Previews (Fig. 5: 50 Hz Threshold Traces · Fig. 6: Support Enrichment &amp; Desktop Tail Latency)</strong></summary>

<br>

<p align="center">
  <img src="docs/figures/timeseries.png" alt="50 Hz paired closed-loop time histories comparing Hold collapse vs RTA and Split recovery" width="96%">
</p>

<p align="center">
  <img src="docs/figures/support_latency.png" alt="Pooled support-phase termination enrichment and single-threaded desktop CPU inference latency CCDF" width="96%">
</p>

</details>

---

## Quickstart

### 1. Verify Archived Tables, Figures & Checksums (< 10 seconds)

```bash
git clone https://github.com/Cans518/humanoid-command-age-benchmark.git
cd humanoid-command-age-benchmark
python -m pip install -r requirements.txt

# One-command full CI verification (compile, JSON, 210 SHA-256 hashes, tables, Figs. 2–6)
make verify
```

<details>
<summary>Run individual verification commands directly (Windows PowerShell / without Make)</summary>

```bash
python experiment/print_tables.py      # Print all manuscript tables (Python stdlib only)
python experiment/make_arch_fig.py     # Generate Fig. 2 -> source/control_loop.pdf
python experiment/figures.py           # Cross-check summary_report.json & generate Figs. 3–6
```

</details>

### 2. Re-run Full MuJoCo Physics Benchmarks (852 + 104 Runs)

> [!TIP]
> Pin single-threaded BLAS **before** starting Python so closed-loop trajectories remain repeatable across runs. All scripts automatically load locked models and policies from `training/` (override with `TICPS_ARCHIVE`).

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1

cd experiment
python latency_benchmark.py            # Desktop CPU forward-pass timing -> ./rerun/
python wholebody_benchmark.py          # 852 full-body MuJoCo rollouts  -> ./rerun/
python record_showcase_traces.py       # Paired Fig. 5 showcase traces   -> ./rerun/
python arm_benchmark.py ../training rerun  # 104 fixed-torso 7-DOF arm runs
```

### 3. Preview the Companion Website Locally

```bash
python -m http.server 8080 --directory website/public
```

---

## Documentation Hub

| Document | Contents |
| :--- | :--- |
| [**`docs/REPRODUCTION.md`**](docs/REPRODUCTION.md) | Pinned Python 3.8/3.10/3.12 environments, POSIX/PowerShell BLAS pinning, full physics & Isaac Lab commands, SHA-256 checksums |
| [**`docs/BENCHMARK_SPEC.md`**](docs/BENCHMARK_SPEC.md) | Dual-platform kinematics, timestamped command-age equations, exact synthetic channel definitions, and torso termination contract |
| [**`docs/DATASET_CARD.md`**](docs/DATASET_CARD.md) | Complete inventory of 852 + 104 archived runs, 37-column CSV schemas, NPZ trace keys, and data licensing boundaries |
| [**`training/README.md`**](training/README.md) | Dual-platform Isaac Lab PPO training, evaluation CLI, and upstream asset notices (中文) |
| [**`website/README.md`**](website/README.md) | Zero-dependency interactive companion portal source & Cloudflare Workers deployment |
| [**`CONTRIBUTING.md`**](CONTRIBUTING.md) | Guidelines for reporting discrepancies, running local CI checks, and submitting PRs |

---

## Train and Evaluate Policies (Isaac Lab)

Reproduce the final PPO training stages on a Linux NVIDIA GPU workstation using the pinned Isaac Lab lockfiles ([Environment Setup](training/environment/README.md) · [中文说明](training/README.md)):

```bash
cd training
sha256sum -c SHA256SUMS
mkdir -p runs

# Reproduce final PPO stages (A3: 200 updates + 40% output blend; G1: 125 updates + ONNX export)
python run.py a3 train --output runs/a3
python run.py g1 train --output runs/g1

# Evaluate exported policies (append --smoke for quick 25-step sanity check)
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
├── .github/
│   ├── workflows/verify.yml       # CI: compile, JSON check, 210 SHA-256 hashes, tables & Figs. 2–6
│   ├── ISSUE_TEMPLATE/            # Structured YAML forms (Bug, Result Discrepancy, Feature Request)
│   ├── PULL_REQUEST_TEMPLATE.md   # PR verification checklist
│   └── dependabot.yml             # Monthly GitHub Actions maintenance
├── docs/
│   ├── assets/banner.svg          # Repository hero banner
│   ├── figures/                   # Publication preview PNGs (Figs. 2–6)
│   ├── BENCHMARK_SPEC.md          # Formal plants, channel profiles, RTA rules & termination contract
│   ├── DATASET_CARD.md            # Archived CSV/NPZ/JSON inventory & column schemas
│   └── REPRODUCTION.md            # Step-by-step verification, physics rerun & Isaac Lab guide
├── experiment/                    # Communications-aware MuJoCo digital twin & benchmark scripts
│   ├── wholebody_benchmark.py     #   29-DOF floating-base rollout engine (852 runs)
│   ├── arm_benchmark.py           #   7-DOF fixed-torso left-arm baseline (104 runs)
│   ├── network_channels.py        #   Synthetic 20 ms downlink channel profiles
│   ├── command_channel.py         #   Timestamped queue & command-age receiver logic
│   ├── latency_benchmark.py       #   Single-threaded desktop CPU inference profiler
│   ├── figures.py                 #   Aggregate verification & Figs. 3–6 generator
│   ├── make_arch_fig.py           #   Architecture diagram generator (Fig. 2)
│   ├── print_tables.py            #   Manuscript table printer
│   ├── REPRODUCE.txt              #   Original plain-text supplement replication guide
│   └── raw_data/                  #   Archived CSV, NPZ & JSON benchmark records
├── training/                      # Locked dual-platform Isaac Lab training & evaluation package
│   ├── run.py                     #   Unified CLI for A3/G1 training and evaluation
│   ├── mocap/                     #   Original human Tai Chi BVH recording
│   ├── robots/{a3,g1}/            #   Sources, targets, checkpoints, models, URDFs & configs
│   ├── environment/               #   Pinned Isaac Lab / PyTorch lockfiles & setup guide
│   ├── vendor/whole_body_tracking/#   Locked BeyondMimic task & G1 description assets
│   └── SHA256SUMS                 #   Cryptographic integrity manifest (210 files)
├── website/                       # Zero-dependency interactive companion web portal
│   ├── public/                    #   HTML, modern CSS, Canvas 2D JS & verified JSON payload
│   ├── src/worker.js              #   Cloudflare Workers security & cache-header wrapper
│   └── wrangler.example.jsonc     #   Sanitized deployment configuration template
├── Makefile                       # Task runner (`make verify`, `make tables`, `make figures`, ...)
├── pyproject.toml                 # PEP 621 metadata, optional deps & ruff config
├── CITATION.cff                   # Standardized citation metadata (GitHub & Zenodo)
├── CHANGELOG.md                   # Release history
├── CONTRIBUTING.md                # Contributor & scientific discrepancy guide
├── CODE_OF_CONDUCT.md             # Contributor Covenant v2.1
├── SECURITY.md                    # Vulnerability & checkpoint integrity policy
├── LICENSE                        # MIT License (project code & docs)
└── requirements.txt               # Python 3.12 verification & plotting dependencies
```

---

## Scope and Modeling Boundaries

- **Completion Criterion:** MuJoCo task completion requires reaching $T = 7{,}409$ ticks (148.18 s) within two torso envelopes ($|\Delta z_k| \le 0.25\text{ m}$ and vertical projected-gravity error $\le 0.8$). The archived Isaac Lab evaluator additionally enforces 0.25 m vertical tolerances on the feet and wrists; the nominal 0 ms G1 MuJoCo trajectory crosses the archived right-wrist tolerance at 126.80 s while remaining within both torso thresholds through 148.18 s.
- **Synthetic Channel Abstraction:** All five industrial channel profiles are application-level arrival/drop schedules quantized to the 20 ms policy tick under ideal uplink feedback and synchronized 50 Hz clocks; no measured cellular trace or PHY-layer wireless simulation is claimed.
- **Pre-Deployment Digital Twin:** Results represent pre-deployment sim-to-sim co-design benchmarking on flat rigid ground without payloads, tooling contact, or physical hardware trials. Desktop CPU latency measures single-threaded neural forward passes only and excludes observation assembly, packet I/O, 200 Hz servo execution, and RT-PREEMPT embedded scheduling.

---

## Citation

If you find this benchmark, codebase, or dataset useful in your research, please cite it using GitHub's **"Cite this repository"** button ([`CITATION.cff`](CITATION.cff)) or the BibTeX below (archived on Zenodo under DOI [`10.5281/zenodo.24693296`](https://doi.org/10.5281/zenodo.24693296)):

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

---

## Contributing, Security & License

- **Contributing:** See [`CONTRIBUTING.md`](CONTRIBUTING.md) and our [Issue Templates](.github/ISSUE_TEMPLATE/) for reporting scientific discrepancies, bugs, or proposing extensions.
- **Security & Integrity:** See [`SECURITY.md`](SECURITY.md) for reporting vulnerabilities or verifying checkpoint hashes.
- **License:** Project software and documentation are released under the [MIT License](LICENSE). Motion data, training inputs, policies, and experiment records are distributed as research artifacts. Bundled third-party software and robot assets retain their respective licenses—see [Asset and Software Notices](training/README.md#来源与验证).
