# Interactive Companion Website

Zero-dependency HTML5 / modern CSS / Canvas 2D companion portal deployed at [**humanoid-digital-twin-rta-2026.mzees.cn**](https://humanoid-digital-twin-rta-2026.mzees.cn).

## Features

- **50 Hz Threshold Trace Inspector**: Interactive multi-band Canvas 2D waveform scrubber comparing command age ($A_k$), torso vertical error ($|\Delta z|$), and positive mechanical power ($P_+$) across paired seeds.
- **800-Run Channel & Safety–Compute Frontier**: Live table and hover-enabled Pareto chart across all 5 synthetic industrial channels and 5 receiver policies.
- **Sustained Delay Cliff Explorer**: Clickable 0–80 ms delay comparator contrasting 29-DOF floating-base Hold/Split against the 7-DOF fixed-torso arm baseline.
- **Support-Phase Enrichment & CPU Tail Latency CCDF**: Publication-aligned bar charts and empirical log-log CCDF with G1 ONNX Runtime quantile markers.
- **Accessible Native Primitives**: Native `<dialog closedby="any">` figure lightbox, single-row keyboard-navigable ARIA tabs with `hidden="until-found"`, `<details name="...">` exclusive accordions, and Software/Dataset BibTeX switcher.

## Local Preview

```bash
# Serve the static portal locally (Python stdlib)
python -m http.server 8080 --directory website/public
```

Then open `http://localhost:8080`.

> [!NOTE]
> Large rendered demonstration videos (`public/media/{a3,g1}_demo.mp4`) and rasterized figure PNGs (`public/figures/*.png`) are omitted from git to keep repository clones lightweight. Copy figures from `docs/figures/` (or regenerate via `python experiment/figures.py`) into `website/public/figures/` for full local preview.

## Deploying to Cloudflare Workers

```bash
cp website/wrangler.example.jsonc website/wrangler.jsonc
# Configure your routes / account in website/wrangler.jsonc
npx wrangler deploy --config website/wrangler.jsonc
```
