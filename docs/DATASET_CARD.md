# Dataset Card — Humanoid Command-Age Benchmark

## Overview

This repository archives the complete numerical records from **852 full-body 29-DOF MuJoCo rollouts**, **104 fixed-torso 7-DOF arm rollouts**, **20 selected 50 Hz closed-loop time histories**, **paired Fig. 5 showcase traces**, and **desktop CPU forward-pass latency measurements** accompanying *Communications-Aware Whole-Body Digital Twin and Command-Age Runtime Assurance for Networked Humanoid Control*.

- **Permanent Archive (Zenodo DOI):** [`10.5281/zenodo.24693296`](https://doi.org/10.5281/zenodo.24693296)
- **Interactive Explorer:** [humanoid-digital-twin-rta-2026.mzees.cn](https://humanoid-digital-twin-rta-2026.mzees.cn)
- **Integrity Verification:** `python experiment/figures.py` cross-checks all derived tables against `experiment/raw_data/summary_report.json`.

---

## File Inventory

| Path | Format | Records | Description |
| :--- | :--- | ---: | :--- |
| [`experiment/raw_data/validation_results.csv`](../experiment/raw_data/validation_results.csv) | CSV | 12 rows | Zero-delay sim-to-sim validation for initial & exported A3/G1 actors across $\Delta v_x \in \{0, \pm 0.03\}\text{ m/s}$ |
| [`experiment/raw_data/delay_sweep_results.csv`](../experiment/raw_data/delay_sweep_results.csv) | CSV | 40 rows | Sustained 0–80 ms delay sweep (A3 & G1, initial & exported actors, `hold` vs. `split_upper`) |
| [`experiment/raw_data/network_rta_results.csv`](../experiment/raw_data/network_rta_results.csv) | CSV | 800 rows | Main stochastic channel benchmark: 2 platforms × 5 channels × 16 paired seeds × 5 receivers |
| [`experiment/arm_results.csv`](../experiment/arm_results.csv) | CSV | 104 rows | Reduced 7-DOF fixed-torso A3 left-arm contrast benchmark |
| [`experiment/raw_data/timeseries_traces.npz`](../experiment/raw_data/timeseries_traces.npz) | NPZ | 20 runs | Selected 50 Hz closed-loop time histories (command age, local calls, torso error, tilt, power, torque) |
| [`experiment/raw_data/showcase_traces.npz`](../experiment/raw_data/showcase_traces.npz) | NPZ | 2 paired cases | Paired Fig. 5 showcase histories (`a3` Gilbert–Elliott seed 3; `g1` 5G URLLC mixed seed 1) |
| [`experiment/raw_data/showcase_meta.json`](../experiment/raw_data/showcase_meta.json) | JSON | — | Metadata indices for the paired Fig. 5 showcase traces |
| [`experiment/raw_data/inference_latency_raw.npz`](../experiment/raw_data/inference_latency_raw.npz) | NPZ | 4 × 7,409 | Per-tick single-threaded AMD64 CPU forward-pass samples (A3/G1 × PyTorch/NumPy) |
| [`experiment/raw_data/inference_latency_summary.csv`](../experiment/raw_data/inference_latency_summary.csv) | CSV | 5 rows | Latency quantiles (mean, median, P95, P99, P99.9, max, 20 ms headroom) incl. G1 ONNX Runtime |
| [`experiment/raw_data/inference_latency_summary.json`](../experiment/raw_data/inference_latency_summary.json) | JSON | 5 entries | JSON mirror of `inference_latency_summary.csv` |
| [`experiment/raw_data/summary_report.json`](../experiment/raw_data/summary_report.json) | JSON | — | Canonical manuscript aggregates verified automatically by CI |

---

## Tabular Schemas

### Whole-Body Rollout Tables (`validation_results.csv`, `delay_sweep_results.csv`, `network_rta_results.csv`)

All three full-body CSV files share the exact 37-column schema:

| Column Group | Columns |
| :--- | :--- |
| **Run Configuration** | `robot`, `actor`, `profile`, `seed`, `receiver`, `dv_x`, `suite` |
| **Channel & Command-Age Stats** | `drops`, `drop_pct`, `mean_age_ms`, `p95_age_ms`, `max_age_ms`, `max_consec_stale` |
| **Onboard RTA Usage** | `local_pct`, `local_calls`, `max_consec_local` |
| **Survival & Termination** | `survived_ticks`, `survived_s`, `completed`, `term_reason`, `fail_phase`, `fail_in_disagree` |
| **Tracking & Deviation** | `wb_dev_fresh_mm`, `wrist_dev_fresh_mm`, `wrist_p95_fresh_mm`, `world_rmse_mm`, `pelvis_rel_rmse_mm`, `joint_rmse_rad`, `wrist_ref_rmse_mm` |
| **Torso & Actuation Effort** | `max_torso_tilt_deg`, `rms_torso_tilt_deg`, `max_anchor_z_err_mm`, `torque_rms_nm`, `torque_rate_rms_nm`, `sat_rate_pct`, `mean_pos_power_w`, `mean_net_power_w` |

### Fixed-Torso Arm Table (`arm_results.csv`)

14 columns: `actor`, `profile`, `seed`, `receiver`, `drops`, `mean_age_ms`, `max_age_ms`, `local_pct`, `rms_to_fresh_mm`, `p95_to_fresh_mm`, `rms_to_target_mm`, `rms_support_agree_mm`, `rms_support_differ_mm`, `fk_max_mm`.

### CPU Latency Summary (`inference_latency_summary.csv`)

13 columns: `model`, `backend`, `input_dim`, `n_ticks`, `mean_ms`, `std_ms`, `median_ms`, `p95_ms`, `p99_ms`, `p999_ms`, `max_ms`, `budget_20ms_headroom_pct`, `cpu_info`.

---

## Licensing & Distribution Boundaries

- **Benchmark scripts & documentation:** [MIT License](../LICENSE).
- **Archived experiment datasets & training artifacts:** Distributed as research artifacts with upstream robot/framework licenses preserved in [`training/README.md`](../training/README.md#来源与验证).
- **Omitted raw media:** Raw rendered demonstration videos (`A3.mp4`, `G1.mp4`) and extracted Fig. 1 frame caches are distributed separately from this git repository to keep clone sizes reasonable.
