# Contributing to Humanoid Command-Age Benchmark

Thank you for your interest in contributing to **Humanoid Command-Age Benchmark**! Whether you are reproducing benchmark numbers, reporting a discrepancy, extending channel/RTA models, or improving documentation, we welcome your contributions.

## Ways to Contribute

- **Report scientific or numerical discrepancies** using the [Result Discrepancy](.github/ISSUE_TEMPLATE/result_discrepancy.yml) issue template.
- **Report bugs or environment setup issues** using the [Bug Report](.github/ISSUE_TEMPLATE/bug_report.yml) issue template.
- **Propose new channel profiles, receiver policies, or robot platforms** using the [Feature Request](.github/ISSUE_TEMPLATE/feature_request.yml) issue template.
- **Submit pull requests** for bug fixes, documentation improvements, verification tests, or new analysis tools.

## Repository Guardrails

> [!IMPORTANT]
> **Do not modify files under `training/` without regenerating `training/SHA256SUMS`.**
> All 210 files under `training/` are cryptographically locked by `training/SHA256SUMS` and tracked as byte-exact assets via `.gitattributes` to preserve exact reproducibility with Zenodo DOI [`10.5281/zenodo.24693296`](https://doi.org/10.5281/zenodo.24693296).

> [!NOTE]
> **Keep archived benchmark records immutable.**
> Do not overwrite `experiment/raw_data/*.csv`, `experiment/raw_data/*.npz`, `experiment/raw_data/summary_report.json`, or `experiment/arm_results.csv` in routine PRs. Re-runs write to `experiment/rerun/` (gitignored).

## Development & Verification Workflow

### 1. Fork and Clone

```bash
git clone https://github.com/Cans518/humanoid-command-age-benchmark.git
cd humanoid-command-age-benchmark
python -m pip install -r requirements.txt
```

### 2. Run the Full Local Verification Suite

Before opening a pull request, run:

```bash
make verify
```

Or run the individual commands directly (works on Windows PowerShell and POSIX shells):

```bash
python -m compileall -q experiment
python experiment/print_tables.py
python experiment/make_arch_fig.py
python experiment/figures.py
```

`experiment/figures.py` automatically cross-checks every recalculated aggregate against `experiment/raw_data/summary_report.json` and raises an error on any mismatch.

### 3. Deterministic Physics Reruns

When running MuJoCo physics scripts (`wholebody_benchmark.py`, `latency_benchmark.py`, `arm_benchmark.py`), pin single-threaded BLAS **before** importing NumPy/PyTorch:

```bash
# POSIX (Linux / macOS)
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
```

```powershell
# Windows PowerShell
$env:OPENBLAS_NUM_THREADS = "1"
$env:OMP_NUM_THREADS = "1"
$env:MKL_NUM_THREADS = "1"
```

## Reporting a Result Discrepancy

To help us reproduce your observation quickly, please include:

1. Script name and exact command executed.
2. OS, CPU model, Python version, and pinned versions of `mujoco`, `torch`, and `numpy`.
3. Whether `OPENBLAS_NUM_THREADS=1`, `OMP_NUM_THREADS=1`, and `MKL_NUM_THREADS=1` were set before Python startup.
4. Platform (`a3` or `g1`), channel profile, receiver, and seed.
5. Numeric delta relative to `experiment/raw_data/summary_report.json`.

## Pull Request Checklist

- [ ] Code compiles cleanly (`python -m compileall -q experiment`).
- [ ] `python experiment/print_tables.py` and `python experiment/figures.py` succeed with zero mismatches.
- [ ] `training/SHA256SUMS` passes with 0 mismatches (`make check-hashes`).
- [ ] New scripts follow standard Python formatting (PEP 8 / `ruff` rules in `pyproject.toml`).
- [ ] Documentation (`README.md`, `docs/`, `CHANGELOG.md`) is updated where relevant.

## License

By contributing, you agree that your contributions will be licensed under the [MIT License](LICENSE).
