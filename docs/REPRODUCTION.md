# Reproduction Guide

This guide provides step-by-step instructions to verify archived manuscript tables and figures, re-run the full MuJoCo closed-loop physics benchmarks (852 full-body + 104 fixed-torso arm rollouts), profile desktop CPU policy latency, and reproduce the final Isaac Lab PPO training stages.

> [!NOTE]
> The plain-text supplement inventory shipped with the manuscript archive remains unchanged at [`experiment/REPRODUCE.txt`](../experiment/REPRODUCE.txt).

---

## 1. Environment Matrix

| Track | Python | Pinned Core Packages | Purpose |
| :--- | :--- | :--- | :--- |
| **Table Verification** | `3.8+` (stdlib only) | None | Run `experiment/print_tables.py` |
| **Aggregate Verification & Plotting** | `3.12.9` | `numpy==2.5.4`, `matplotlib==3.11.2`, `pillow==12.3.0` (`requirements.txt`) | Cross-check `summary_report.json` and regenerate Figs. 2–6 |
| **MuJoCo Physics & Latency Reruns** | `3.8.20` | `mujoco==3.1.6`, `torch==2.1.2` (CPU), `numpy==1.24.4` | Re-run 852 full-body + 104 arm rollouts & CPU forward pass |
| **ONNX Inference Timing** | `3.12.9` | `onnxruntime==1.31.0` | Benchmark exported `G1` ONNX policy |
| **Isaac Lab Training & Eval** | `3.10` (Linux + NVIDIA GPU) | `Isaac Sim 4.5.0.0`, `Isaac Lab v2.1.0`, `torch 2.5.1+cu121`, `rsl-rl 2.3.1` | Reproduce final PPO stages & evaluations ([setup](../training/environment/README.md)) |

---

## 2. Fast Verification (Tables, Figures & Checksums)

Run from the repository root:

```bash
# Install plotting & verification dependencies
python -m pip install -r requirements.txt

# Option A: Run all checks via Make
make verify

# Option B: Run commands individually
python -m compileall -q experiment
python experiment/print_tables.py
python experiment/make_arch_fig.py
python experiment/figures.py
```

### What `figures.py` Verifies

- Writes five publication PDFs under `source/`:
  - `control_loop.pdf` (Fig. 2)
  - `fig_delay_cliff.pdf` (Fig. 3)
  - `fig_channel_rta.pdf` (Fig. 4)
  - `fig_timeseries.pdf` (Fig. 5)
  - `fig_support_latency.pdf` (Fig. 6)
- Recalculates every aggregate statistic directly from `experiment/raw_data/*.csv` and `experiment/arm_results.csv`, asserting exact agreement against `experiment/raw_data/summary_report.json`.

> [!TIP]
> **Figure 1 note:** `experiment/make_platform_fig.py` extracts keyframes from `A3.mp4` and `G1.mp4` (or cached frames in `experiment/raw_data/video_frames/`). Video inputs and frame caches are distributed separately from this repository and can be previewed interactively on the [Companion Website](https://humanoid-digital-twin-rta-2026.mzees.cn/#demos).

---

## 3. Full Physics Benchmark Reruns (MuJoCo + PyTorch)

The benchmark scripts automatically load locked robot assets, reference motions, and exported checkpoints from `training/`. To point at an external copy, set `TICPS_ARCHIVE=/abs/path/to/training`.

> [!IMPORTANT]
> **Pin single-threaded BLAS before launching Python.**
> NumPy initializes its BLAS thread pool at import time. Multi-threaded BLAS reductions can perturb floating-point rounding and alter closed-loop trajectories even when runs reach the same horizon.

### POSIX (Linux / macOS)

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1

cd experiment
python latency_benchmark.py            # Single-threaded CPU forward pass -> ./rerun/
python wholebody_benchmark.py          # 852 full-body MuJoCo rollouts    -> ./rerun/
python record_showcase_traces.py       # Paired Fig. 5 showcase traces    -> ./rerun/
python arm_benchmark.py ../training rerun  # 104 fixed-torso 7-DOF arm runs
```

### Windows PowerShell

```powershell
$env:OPENBLAS_NUM_THREADS = "1"
$env:OMP_NUM_THREADS = "1"
$env:MKL_NUM_THREADS = "1"

cd experiment
python latency_benchmark.py
python wholebody_benchmark.py
python record_showcase_traces.py
python arm_benchmark.py ..\training rerun
```

All regenerated outputs are written into `experiment/rerun/` (gitignored) so the archived datasets in `experiment/raw_data/` remain untouched.

---

## 4. Isaac Lab Training & Evaluation Package

On a Linux NVIDIA GPU workstation configured per [`training/environment/README.md`](../training/environment/README.md) (see also the [Chinese training guide](../training/README.md)):

```bash
cd training
sha256sum -c SHA256SUMS
mkdir -p runs

# Smoke test (16 envs, 1 PPO update / 25 eval steps)
python run.py a3 evaluate --independent --smoke --output runs/a3_smoke
python run.py g1 evaluate --smoke --output runs/g1_smoke

# Full final-stage PPO reproduction
python run.py a3 train --output runs/a3_reproduction   # 2,048 envs, 200 updates + 40% output blend
python run.py g1 train --output runs/g1_reproduction   # 4,096 envs, 125 updates + ONNX export

# Evaluate exported policies
python run.py a3 evaluate --independent --output runs/a3_independent
python run.py g1 evaluate --output runs/g1_final
```

---

## 5. Key Input Checksums (`training/`)

The full 210-file manifest lives in [`training/SHA256SUMS`](../training/SHA256SUMS). Key benchmark inputs:

| Artifact (relative to `training/`) | SHA-256 |
| :--- | :--- |
| `robots/a3/models/final.pt` | `77e880be0177a7ebfe93e4a40c3c22b866bc78650279acf04aa1e7379f49e18a` |
| `robots/a3/training_inputs/resume.pt` | `8f5f2c6231681bb218c7bda45e0604b147c3ca8e4ae4f715d434d64740edc010` |
| `robots/a3/target/motion.npz` | `60f379656253ad8ce6724b96351314d4ea51fb74298d345210d0f578d461a148` |
| `robots/a3/assets/urdf/a3_089_rigid_foot.urdf` | `a85eef849d65105f5c222961589445f94b7d26e1726eba24b4781212423e441a` |
| `robots/a3/training_inputs/CURRENT_REPLAY.npz` | `69c3baae80c16d2429db75680d4b0db8b212002d7a5fbe084153be270fc26af9` |
| `robots/g1/models/final.pt` | `e2a9de454bf7ddd0343c803fb23fcbf14005b665d1eb67ec1444ef34eae5cf86` |
| `robots/g1/models/final.onnx` | `e825d9b2d1bdb8257a6a1925843a2652e5aedd14749bfe30db6e7cf021f3d43e` |
| `robots/g1/training_inputs/resume.pt` | `431e07c29a7fa69b94f4ceb732c2ea7d634787dad6b363af2bd204c9f97ed848` |
| `robots/g1/target/motion.npz` | `7e6704661153cc0aaabbbb667edd0dd637cca061b884dbce850055b6805558ff` |
| `vendor/.../urdf/g1/main.urdf` | `dbc8471004e9b0b85c27a4ebc1f0d90a727c1cf7ca9ef507b005596f2004d64b` |
