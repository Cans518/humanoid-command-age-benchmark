# Security Policy

## Supported Versions

Security and integrity fixes are maintained on the default `main` branch and latest tagged release.

| Version | Supported |
| :--- | :--- |
| `v1.0.x` / `main` | Yes |

## Reporting a Vulnerability or Integrity Issue

If you discover a security vulnerability (for example, unsafe deserialization, supply-chain dependency issue, or checksum tampering in distributed checkpoints/assets), please **do not** open a public issue.

Instead, report it privately via:

- GitHub Security Advisories: [Report a vulnerability](https://github.com/Cans518/humanoid-command-age-benchmark/security/advisories/new)
- Direct maintainer email: `liliang@zjvtit.edu.cn` and `haolin.fei@ieee.org`

Please include a clear description of the issue, affected files, and steps to reproduce. We aim to acknowledge reports within 5 business days.

## Checkpoint & Artifact Integrity

Before loading PyTorch checkpoints (`*.pt`) or ONNX policies (`*.onnx`) from `training/`, always verify the archive against the published SHA-256 manifest:

```bash
cd training
sha256sum -c SHA256SUMS
```

See also the input checksums in [`docs/REPRODUCTION.md`](docs/REPRODUCTION.md) and [`experiment/REPRODUCE.txt`](experiment/REPRODUCE.txt).
