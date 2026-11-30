# Humanoid Command-Age Benchmark

How long can a humanoid track a motion when balance commands arrive late? This benchmark compares three ways to handle stale commands on the AgiBot Expedition A3 and Unitree G1: hold the latest packet, switch to a local copy of the policy, or keep the lower body under local control. Both simulated robots track a 148.18 s Tai Chi sequence with a 50 Hz policy and a 200 Hz physics loop.

This repository accompanies *Communications-Aware Whole-Body Digital Twin and Command-Age Runtime Assurance for Networked Humanoid Control* by Yuhang Xie, Zhengrong Wang, Liang Li and Haolin Fei. The project website provides an interactive results viewer. [Companion site](https://humanoid-digital-twin-rta-2026.mzees.cn)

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

Physics rollouts and new policy timing measurements require separate access to the locked A3/G1 robot assets, reference motions and checkpoints. With an authorized copy, set `TICPS_ARCHIVE` to its absolute path for the whole-body and timing scripts. Pass that path as the first argument to the fixed-arm script. The replication guide lists input hashes, commands and the original Python 3.8 CPU environment. New outputs go to `experiment/rerun/` when using the documented commands. Figure 1 requires separately authorized video inputs. [Replication guide](experiment/REPRODUCE.txt)

## Contributing

For a result discrepancy, include the script, Python and dependency versions, and the affected platform, channel and seed. For a change to the analysis, run the figure commands above and report any changes to archived metrics.

## License

The MIT license covers the benchmark software and its documentation. The CSV, JSON and NPZ files are distributed as accompanying research data. [License](LICENSE)
