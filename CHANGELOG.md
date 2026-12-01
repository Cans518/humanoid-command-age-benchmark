# Changelog

All notable changes to this repository are documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/).

## [Unreleased]

### Added
- **Open-source repository governance & templates**:
  - Added [`CONTRIBUTING.md`](CONTRIBUTING.md), [`CODE_OF_CONDUCT.md`](CODE_OF_CONDUCT.md), and [`SECURITY.md`](SECURITY.md).
  - Added structured GitHub YAML Issue Forms (`.github/ISSUE_TEMPLATE/bug_report.yml`, `result_discrepancy.yml`, `feature_request.yml`, `config.yml`), [`PULL_REQUEST_TEMPLATE.md`](.github/PULL_REQUEST_TEMPLATE.md), and [`.github/dependabot.yml`](.github/dependabot.yml).
- **Structured documentation hub (`docs/`)**:
  - Added [`docs/REPRODUCTION.md`](docs/REPRODUCTION.md), [`docs/BENCHMARK_SPEC.md`](docs/BENCHMARK_SPEC.md), and [`docs/DATASET_CARD.md`](docs/DATASET_CARD.md).
  - Added custom SVG repository hero banner (`docs/assets/banner.svg`) and expanded figure previews (`docs/figures/timeseries.png`, `docs/figures/support_latency.png`).
  - Added bilingual Chinese landing page [`README_zh-CN.md`](README_zh-CN.md).
- **Developer & researcher ergonomics**:
  - Added [`pyproject.toml`](pyproject.toml), [`Makefile`](Makefile), and [`.editorconfig`](.editorconfig) for one-command local verification (`make verify`).
- **Companion website source (`website/`)**:
  - Added zero-dependency companion portal HTML/CSS/Canvas 2D JS, Cloudflare Worker header middleware, and sanitized `wrangler.example.jsonc` template alongside refined interactive telemetry charts and responsive layout.

### Changed
- Upgraded [`.github/workflows/verify.yml`](.github/workflows/verify.yml) to also validate archived JSON manifests and verify all 210 `training/SHA256SUMS` checksums on every push and pull request.
- Redesigned [`README.md`](README.md) with hero banner, Mermaid system overview diagram, collapsible figure gallery, documentation hub, and GitHub-native alert callouts.

## [v1.0.0] - 2026-12-01

### Added
- **Communications-aware MuJoCo digital twin & benchmark (`experiment/`)**:
  - 29-DOF floating-base whole-body MuJoCo benchmark (`wholebody_benchmark.py`) for AgiBot Expedition A3 and Unitree G1 models executing a 148.18 s (7,409-tick, 50 Hz) Tai Chi excitation trajectory at 200 Hz physics integration.
  - Synthetic 20 ms timestamped downlink channel generators (`network_channels.py`, `command_channel.py`) covering sustained delays (0–80 ms), equal-PER (4.97%) spaced vs. blockwise burst loss, TSN one-tick jitter, synthetic 5G URLLC mixed traffic, and Gilbert–Elliott Markov wireless fading.
  - Five receiver/placement configurations: pure edge Hold, deterministic command-age RTA ($\tau_{\max} \in \{0, 1, 2\}$ ticks), and morphological lower/upper-body Split placement.
  - Reduced-order 7-DOF fixed-torso left-arm contrast benchmark (`arm_benchmark.py`) and desktop single-threaded CPU policy-forward latency profiler (`latency_benchmark.py`).
  - Complete archived experiment records (`experiment/raw_data/`, `experiment/arm_results.csv`): 852 full-body rollouts (12 validation, 40 fixed-delay sweep, 800 stochastic channel runs), 104 fixed-arm runs, selected 50 Hz time histories, and 7,409-sample desktop CPU latency arrays (plus G1 ONNX summary).
  - Automated table verification (`print_tables.py`) and figure regeneration scripts (`make_arch_fig.py`, `figures.py`), verified by GitHub Actions CI (`.github/workflows/verify.yml`).
- **Dual-platform Isaac Lab training & evaluation package (`training/`)**:
  - Unified CLI entry (`training/run.py`) for reproducing final-stage PPO training and evaluation on A3 (200 updates + 40% output-layer blend) and G1 (125 updates + ONNX export).
  - Original human motion capture (`2_TaiJi01_Skeleton0.bvh`), 50 Hz retargeted robot reference motions, starting optimizer checkpoints (`resume.pt`), exported final policies (`final.pt`, `final.onnx`), URDF/simulation assets, pinned environment locks, and SHA-256 verification manifests (`SHA256SUMS`, `SOURCE_LOCK.json`).
- **Repository documentation & metadata**:
  - Visual README with architecture diagram, key benchmark plots (`docs/figures/`), reproduction commands, modeling boundaries, and BibTeX citation.
  - `CITATION.cff` for standardized academic citation and Zenodo DOI archiving.
