# Published Experimental Artifacts

This directory contains compact, curated thesis artifacts rather than complete run directories.

- `training/scrl_diagnostic/`: endpoint metrics and sanitized configurations for the six manipulation diagnostics.
- `training/scrl_curriculum/`: compact four-level curriculum and scratch-C2 metrics.
- `training/td3_bc/`: selected C1/C2 ablation metrics and run metadata.
- `evaluation/curriculum/`: available 100-episode curriculum reevaluations.
- `evaluation/td3_bc/`: selected 100-episode TD3+BC reevaluations.
- `evaluation/deployment/`: matched per-episode and summary tables for planner and Flat SCRL deployment.
- `figures/`: selected thesis-ready PDF, SVG, and PNG outputs.

Raw logs, W&B runs, videos, datasets, and checkpoints are not included. Values were copied or extracted from original structured metrics; no interpolation was performed. See `docs/RESULTS.md` and the provenance manifests for interpretation.
