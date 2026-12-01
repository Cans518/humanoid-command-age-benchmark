## Summary

<!-- Describe what this PR changes and why. -->

## Type of Change

- [ ] Bug fix
- [ ] Benchmark / analysis enhancement
- [ ] Documentation update
- [ ] Companion website update
- [ ] CI / repository maintenance

## Verification Checklist

- [ ] `python -m compileall -q experiment` passes
- [ ] `python experiment/print_tables.py` passes
- [ ] `python experiment/make_arch_fig.py` and `python experiment/figures.py` pass without aggregate mismatches
- [ ] `training/SHA256SUMS` remains valid with 0 mismatches (`make check-hashes`)
- [ ] Archived datasets (`experiment/raw_data/*`, `experiment/arm_results.csv`) were not unintentionally altered
- [ ] Relevant docs (`README.md`, `docs/`, `CHANGELOG.md`) updated if applicable

## Notes for Reviewers

<!-- Include any metric deltas, figures, or environment notes here. -->
