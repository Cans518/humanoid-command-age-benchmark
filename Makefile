.PHONY: help verify tables figures check-hashes check-json compile clean

PYTHON ?= python

help: ## Show available benchmark and verification targets
	@echo "Humanoid Command-Age Benchmark — Task Runner"
	@echo ""
	@grep -E '^[a-zA-Z0-9_-]+:.*?## .*$$' $(MAKEFILE_LIST) | awk 'BEGIN {FS = ":.*?## "}; {printf "  \033[36m%-15s\033[0m %s\n", $$1, $$2}'

compile: ## Syntax-check all benchmark scripts under experiment/
	$(PYTHON) -m compileall -q experiment

tables: ## Print archived benchmark summary tables (Python stdlib only)
	$(PYTHON) experiment/print_tables.py

figures: ## Verify archived aggregates and regenerate publication Figures 2-6
	MPLBACKEND=Agg $(PYTHON) experiment/make_arch_fig.py
	MPLBACKEND=Agg $(PYTHON) experiment/figures.py

check-hashes: ## Verify SHA-256 checksums for all 210 locked training assets
	$(PYTHON) -c "import hashlib, pathlib, sys; root=pathlib.Path('training'); lines=[l.strip() for l in (root/'SHA256SUMS').read_text(encoding='utf-8').splitlines() if l.strip()]; bad=[p for h, p in (l.split('  ', 1) for l in lines) if hashlib.sha256((root/p).read_bytes()).hexdigest() != h]; print(f'Checked {len(lines)} files in training/SHA256SUMS ({len(bad)} mismatches)'); sys.exit(1 if bad else 0)"

check-json: ## Validate JSON integrity of archived benchmark reports and manifests
	$(PYTHON) -c "import json, pathlib; files=[pathlib.Path('experiment/raw_data/summary_report.json'), pathlib.Path('experiment/raw_data/inference_latency_summary.json'), pathlib.Path('experiment/raw_data/showcase_meta.json'), pathlib.Path('training/SOURCE_LOCK.json'), pathlib.Path('training/VALIDATION.json')]; [json.loads(p.read_text(encoding='utf-8')) for p in files]; print(f'Validated {len(files)} JSON files')"

verify: compile check-json check-hashes tables figures ## Run full CI verification suite locally

clean: ## Remove generated previews and local rerun scratch directories
	rm -rf experiment/__pycache__ experiment/rerun source
