# A3 and G1 Tai Chi Training and Command-Age Benchmark

Train and evaluate two 29-DOF humanoid policies for the same Tai Chi sequence. The training package contains the original BVH, the 50 Hz reference motions, the last-stage PPO training code and its starting checkpoints, the final policies, and the simulator assets. The MuJoCo benchmark uses these policies to measure how network delays affect tracking.

## Train a policy

Start with a Linux NVIDIA GPU machine and the pinned Isaac Lab environment. The two commands below reproduce the final training stages from the supplied optimizer states. A3 runs 200 PPO updates and blends the output layer. G1 runs 125 updates and exports an ONNX policy. Use a new output directory for each run. [Environment setup](training/environment/README.md) · [中文训练与评估说明](training/README.md)

```sh
cd training
mkdir -p runs
python run.py a3 train --output runs/a3
python run.py g1 train --output runs/g1
```

| Asset | A3 | G1 |
| --- | --- | --- |
| Training and evaluation code | [A3 source](training/robots/a3/src/) | [G1 source](training/robots/g1/src/) |
| Robot reference motion and joint order | [A3 targets](training/robots/a3/target/) | [G1 targets](training/robots/g1/target/) |
| Resume checkpoints and training inputs | [A3 inputs](training/robots/a3/training_inputs/) | [G1 inputs](training/robots/g1/training_inputs/) |
| Final policies | [PyTorch](training/robots/a3/models/final.pt) | [PyTorch](training/robots/g1/models/final.pt) · [ONNX](training/robots/g1/models/final.onnx) |

Both robot references contain 7,410 frames. Each is expressed in its own joint and body ordering. The original human motion is also included. [Source BVH](training/mocap/2_TaiJi01_Skeleton0.bvh)

## Command-age benchmark

How long can a humanoid track a motion when balance commands arrive late? This benchmark compares three ways to handle stale commands on the AgiBot Expedition A3 and Unitree G1: hold the latest packet, switch to a local copy of the policy, or keep the lower body under local control. Both simulated robots track a 148.18 s Tai Chi sequence with a 50 Hz policy and a 200 Hz physics loop.

This repository accompanies *Communications-Aware Whole-Body Digital Twin and Command-Age Runtime Assurance for Networked Humanoid Control* by Liang Li, Yuhang Xie, Zhengrong Wang and Haolin Fei. The project website provides an interactive results viewer. [Companion site](https://humanoid-digital-twin-rta-2026.mzees.cn)

## Reproduce the results from the public data

Run these commands from the repository root. Printing the archived tables requires only Python.

```sh
python experiment/print_tables.py
```

To recalculate the aggregates and generate figures 2–6, use a Python 3.12 virtual environment.

```sh
python -m pip install -r requirements.txt
python experiment/make_arch_fig.py
python experiment/figures.py
```

The scripts write five PDFs under `source/` and PNG previews under `experiment/raw_data/`. The last command checks the recalculated aggregates against `summary_report.json` and raises an error if they differ.

## Experiment records

| Archived runs | Count | Comparison |
| --- | ---: | --- |
| [Full-body validation](experiment/raw_data/validation_results.csv) | 12 | Initial and exported actors at three starting velocity offsets |
| [Fixed-delay sweep](experiment/raw_data/delay_sweep_results.csv) | 40 | Delays of 0–80 ms with full-body hold or local lower-body control |
| [Stochastic channels](experiment/raw_data/network_rta_results.csv) | 800 | Two platforms, five synthetic channels, 16 paired seeds and five receiver configurations |
| [Fixed-torso arm](experiment/arm_results.csv) | 104 | Seven-joint A3 arm comparison |

The archive also contains selected time histories and desktop inference measurements. Four model/backend pairs have 7,409 timing samples each. The G1 ONNX measurements are available as summary statistics.

Task completion means reaching the last tick within 0.25 m of the reference torso height and 0.8 of the reference vertical projected-gravity component. These criteria matter when comparing platforms. The nominal G1 run completed under both torso thresholds and crossed the separate Isaac Lab right-wrist tolerance at 126.80 s. The channel schedules assume ideal uplink and synchronized clocks.

## Run new simulations

The whole-body and timing scripts read the assets, motions and weights in `training/`. To use another copy, set `TICPS_ARCHIVE` to its absolute path. The fixed-arm script takes the training directory as its first argument. The replication guide lists input hashes, commands and the original Python 3.8 CPU environment. Figure 1 uses separate video inputs. [Replication guide](experiment/REPRODUCE.txt)

## Contributing

For a result discrepancy, include the script, Python and dependency versions, and the affected platform, channel and seed. For a change to the analysis, run the figure commands above and report any changes to archived metrics.

## License

The MIT license covers the project's own software and documentation. The motions, training inputs, policies and experiment records are distributed as research artifacts. Bundled third-party software and robot assets retain their own notices. [Project license](LICENSE) · [Asset and software notices](training/README.md#来源与验证)
