# Benchmark Technical Specification

This document specifies the dual-platform digital twin setup, synthetic industrial communication channels, command-age Runtime Assurance (RTA) & spatial split receivers, and evaluation thresholds implemented under `experiment/`.

---

## 1. Humanoid Digital Twin Models

Both platforms execute an identical **148.18 s (7,409 control ticks at 50 Hz, $h = 20\text{ ms}$)** Tai Chi whole-body excitation sequence integrated in MuJoCo at **200 Hz** (4 substeps of 5 ms per policy tick, `implicitfast` integrator, flat rigid floor with friction `1.0`).

| Specification | AgiBot Expedition A3 | Unitree G1 (+Balance Proxy) |
| :--- | :--- | :--- |
| **Actuated DOFs** | 29 floating-base | 29 floating-base |
| **Total Mass** | 58.0 kg | 33.3 kg |
| **Observation Space** | 160-D | 164-D (includes 4-D CoM-to-support proxy) |
| **Actor Architecture** | MLP `(512, 256, 128)` ELU → 29 PD targets | MLP `(512, 256, 128)` ELU + 4-D adapter → 29 PD targets |
| **Foot-Floor Contact Model** | 11 capsules + 6 boxes per foot | 7 sole capsules per foot |
| **Nominal 0 ms Tracking** | $E_w = 220.6\text{ mm}$, $E_p = 60.7\text{ mm}$, $E_q = 0.255\text{ rad}$ | $E_w = 345.4\text{ mm}$, $E_p = 45.0\text{ mm}$, $E_q = 0.131\text{ rad}$ |
| **Nominal Mechanical Power ($P_+$)** | 38.3 W ($\Delta\tau$ RMS = 3.16 N·m/tick) | 17.9 W ($\Delta\tau$ RMS = 1.18 N·m/tick) |
| **Desktop CPU P99.9 Forward Pass** | 0.093 ms (NumPy-1T) / 0.227 ms (PyTorch-1T) | 0.124 ms (ONNXRT-1T) / 0.165 ms (NumPy-1T) |

In addition, `experiment/arm_benchmark.py` evaluates a **7-DOF fixed-torso AgiBot A3 left-arm** contrast model over 104 runs to isolate the fixed-base blind spot relative to floating-base bipedal balance.

---

## 2. Timestamped Command Age & Receiver Policies

At discrete policy tick $k \in \{0, \dots, 7408\}$ ($h = 20\text{ ms}$), an edge policy computes action $a_k$ and transmits it over a downlink channel with integer tick delay $d_j \ge 0$ or packet drop. Frame $0$ always arrives on time ($d_0 = 0$) to bootstrap each receiver. Superseded out-of-order packets never overwrite fresher commands:

$$s_k = \max\{j \le k : \text{packet } j \text{ not dropped and } j + d_j \le k\}, \qquad A_k = (k - s_k)\,h$$

Five onboard receiver / placement architectures are evaluated in `experiment/wholebody_benchmark.py`:

| Receiver Key | Mechanism | Onboard Policy Computation |
| :--- | :--- | :--- |
| `hold` | Pure edge zero-order hold: applies $a_{s_k}$ regardless of staleness | 0% |
| `rta_tau2` | Command-age RTA with $\tau_{\max} = 2$ ticks (40 ms): switches to local policy $\pi_\theta$ when $A_k > 40\text{ ms}$ | Triggered only when $A_k > 40\text{ ms}$ |
| `rta_tau1` | Command-age RTA with $\tau_{\max} = 1$ tick (20 ms): switches to local policy $\pi_\theta$ when $A_k > 20\text{ ms}$ | Triggered only when $A_k > 20\text{ ms}$ |
| `rta_tau0` | Strict command-age RTA with $\tau_{\max} = 0$ ticks (0 ms): switches to local policy $\pi_\theta$ whenever $A_k > 0\text{ ms}$ | Triggered on every delayed/dropped tick |
| `split_upper` | Morphological spatial split: executes **15 lower-body & waist DOFs** fresh onboard every tick; receives **14 arm DOFs** over the network with zero-order hold | 100% of ticks (15 lower/waist DOFs); 0% fallback on 14 arm DOFs |

---

## 3. Synthetic Industrial Channel Profiles

Implemented in [`experiment/network_channels.py`](../experiment/network_channels.py) (all quantized to 20 ms ticks under ideal uplink feedback and synchronized 50 Hz clocks):

| Profile Key | Category | Exact Mathematical Specification |
| :--- | :--- | :--- |
| `delay0` … `delay4` | Sustained Delay Sweep | Constant downlink delay $d \in \{0, 1, 2, 3, 4\}$ ticks ($0, 20, 40, 60, 80\text{ ms}$), 0% packet loss |
| `spaced_5pct` | Equal-PER Spaced Loss | 4 isolated drops spaced 20 ticks apart in each 80-tick block (368 / 7,409 drops = **4.97% PER**), $d = 0$ |
| `burst_5pct` | Equal-PER Blockwise Burst | 4 consecutive drops (80 ms outage) per 80-tick block (**4.97% PER**), paired offsets with `spaced_5pct`, $d = 0$ |
| `tsn_jitter` | Bounded Release Jitter | 0% packet loss; independent 1-tick release overrun $d_k \sim \text{Bernoulli}(0.15)$ |
| `urllc_mixed` | Mixed Bursts + Delay | 4-tick blockwise bursts (4.97% PER) combined with independent discrete delay $d_k \sim \text{Uniform}\{0, 1, 2\}$ ticks |
| `ge_wireless` | Gilbert–Elliott Markov Fading | 2-state Markov chain: $P(G\!\to\!B)=0.015$, $P(B\!\to\!G)=0.25$ ($\pi_B = 5.66\%$, mean burst $\approx 4$ ticks); Good state: $p_{\text{loss}}=0.005, d=0$; Bad state: $p_{\text{loss}}=0.85, d \in \{1,2\}$ (expected PER $\approx 5.28\%$) |

Each stochastic profile is evaluated across **16 paired random seeds** (`seed = 0..15`) × **5 receivers** × **2 platforms** = **800 runs**.

---

## 4. Termination Contract & Support-Phase Partition

- **MuJoCo Task Completion:** Reaching the final tick $T = 7{,}409$ (148.18 s) within **two torso envelopes**:
  1. Absolute torso anchor vertical height error $|\Delta z_k| \le 0.25\text{ m}$ (`anchor_z`)
  2. Absolute vertical projected-gravity error $\le 0.8$ (`gravity_z`)
- **Isaac Lab End-Effector Criterion (Separated Explicitly):** The archived Isaac Lab evaluator additionally enforces 0.25 m vertical tolerances on the feet and wrists. The nominal 0 ms G1 MuJoCo rollout crosses the right-wrist tolerance at 126.80 s while remaining within both torso envelopes through 148.18 s.
- **Planned Support-Phase Classification:** Reference contact timelines are partitioned into:
  - `transition_0.4s`: within $\pm 0.4\text{ s}$ of any planned support-state transition
  - `single_support`: interior single-support intervals outside the transition buffer (8.7% reference time share on A3; 12.0% on G1)
  - `double_support`: interior double-support intervals outside the transition buffer
