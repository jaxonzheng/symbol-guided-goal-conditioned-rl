# Datasets and Checkpoints

Large artifacts are intentionally not stored in this repository.

## SCRL demonstrations

SCRL uses RGB trajectory PKLs containing image observations, desired goals, actions, and converter metadata. Four historical curriculum datasets ranged from approximately 23 GB to 72 GB. Their identifiers, exact byte sizes, purpose, and availability are listed in `provenance/datasets.json`.

## TD3+BC demonstrations

TD3+BC uses corrected per-trajectory physical PKLs with 27-D geometric states, four normalized actions, trajectory boundaries, attachment information, and final PDDL validation metadata. The complete corrected C1 and C2 sets contain 4,000 trajectories each. C3 physical artifacts exist, but the final validated canonical status must be checked before reuse; no complete validated C4 physical set is published.

## Checkpoints

No model checkpoint is included in Git. `provenance/checkpoints.json` records run IDs, selection purpose, sizes, and SHA-256 checksums where the artifact remains available. Selected C3/C4 SCRL model files could not be recovered from their historical run directories and are marked unavailable.

## Storage recommendation

Host approved datasets and checkpoints in an institutional archive or large-file release service with immutable version identifiers and checksums. Do not use ordinary Git history for multi-gigabyte PKLs or 245 MB SCRL checkpoints.
