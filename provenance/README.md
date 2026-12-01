# Provenance Index

This directory records the origin of source and compact experimental artifacts in the public release. It does not contain datasets, checkpoints, raw scheduler logs, W&B directories, or the original research Git history.

## Source snapshot

- `source.json` identifies the assembled thesis-workspace revision, the pinned
  SCRL base commit, the first thesis commit, and the pinned TD3+BC commit. It
  also records that the source workspace was a dirty research snapshot.
- `SOURCE_FILES.txt` enumerates the released source and configuration files.
- `CODE_ATTRIBUTION.csv` records file-level authorship and license evidence for
  every non-result release file except itself and the generated whole-release
  manifests. Compact result artifacts are covered separately by
  `results_manifest.csv`.
- `../FILE_MANIFEST.csv` and `../MANIFEST.sha256` provide release-file sizes and checksums.
- `../NOTICE.md` and `../docs/ATTRIBUTION.md` describe upstream and project-specific provenance.

### Development lineage

The thesis initially explored Grace Liu, Michael Tang, and Benjamin Eysenbach's
**Single-Goal Contrastive Reinforcement Learning (SGCRL)** framework. The
Stretch MuJoCo environment was added during work in the local SGCRL fork and
was not present in its upstream parent. During the later transition to Stabilizing
Contrastive Reinforcement Learning, the reusable environment files were
intentionally copied into the thesis workspace and subsequently extended. The
release contains that final SCRL-based implementation only; it does not contain
or depend on the abandoned SGCRL training framework. Detailed
environment lineage and third-party attribution are recorded in
`../stretch_env/README.md`.

### Pinned algorithm sources

- Stabilizing Contrastive Reinforcement Learning (SCRL): `chongyi-zheng/stable_contrastive_rl` at commit
  `83374b0203901d312ec74b4c9511da674958d485`. This is the direct parent of the
  first thesis-workspace commit, `8d980c455ec9dfceb33fb36ae8f6366aa9c4896c`.
- TD3+BC: `sfujim/TD3_BC` at commit
  `8791ad7d7656cb8396f1b3ac8c37f170b2a2dd5f`.

The attribution table uses byte-level comparisons against these snapshots. A
file marked as thesis-specific is absent from both pinned source trees. Jaxon
Cheng has confirmed authorship and publication rights for the thesis-specific
release content, including staged and untracked research-snapshot files.

## Experimental artifacts

- `results_manifest.csv` maps every published compact result to its checksum and source category. Its hashes apply to `results/` only and are independent of the whole-release manifest.
- `../docs/figures/` contains five original thesis SVGs copied byte-for-byte
  from the research workspace for README presentation. Their authorship,
  original relative paths, and verification status are recorded in
  `CODE_ATTRIBUTION.csv`.
- `datasets.json` describes the external demonstration datasets required for training.
- `checkpoints.json` describes the external selected checkpoints and normalization files required for evaluation or deployment.

The principal historical run identifiers represented in the compact summaries are:

| Experiment group | Historical identifiers | Published compact artifacts |
|---|---|---|
| SCRL diagnostic stages | 2881939, 4681072, 3551195, 2886359, 3044867, 4730583 | `results/training/scrl_diagnostic/` |
| SCRL four-level curriculum | 4493149, 4558536, 4631871, 4741516 | `results/training/scrl_curriculum/` and `results/evaluation/curriculum/` |
| SCRL C2 from scratch | 4969043 | `results/training/scrl_curriculum/` and `results/evaluation/curriculum/` |
| TD3+BC C1/C2 studies | 4880198, 4899189-4899196, 4926712-4926714 | `results/training/td3_bc/` |
| Planner-based 100-episode deployment | evaluation jobs 4967849 and 4967949; summary job 4967950 | `results/evaluation/deployment/` |
| Flat SCRL 100-episode deployment | evaluation job 4978619; summary job 4978620 | `results/evaluation/deployment/` |

The planner-based deployment artifacts originated from the historical result group `final_matched_deployment_100ep_rightsized_20261029`; the Flat SCRL artifacts originated from `final_flat_scrl_deployment_100ep_20261030`. Machine-specific absolute paths are intentionally omitted from the public release.

## Interpretation limits

- A run identifier is an experiment identifier, not proof that every historical checkpoint remains available.
- Some historical runs did not record an explicit random seed; the summaries mark these values as `unrecorded`.
- SCRL C3 and C4 selected checkpoints were unavailable at audit time.
- Planner-based stage metrics are target-relative; Flat SCRL metrics continuously monitor named-object physical state. See `../docs/RESULTS.md` and `../results/evaluation/deployment/METRIC_RECONCILIATION.md` before comparing them.
- Flat SCRL uses the selected C2 SCRL checkpoint with a fixed full-task goal image. It is not a separately trained monolithic full-task controller.
