# Release Validation

Final pre-publication validation was completed on 2026-12-01 against the minimal release tree.

## Passed

- Parsed 369 Python files with `ast.parse` after the crop-only release cleanup.
- Parsed 65 JSON and 32 CSV files, including the release file and attribution manifests.
- Checked balanced parentheses in 17 PDDL files.
- Checked 21 Slurm/configuration shell files with `bash -n`.
- Re-ran the lightweight `unittest` suite: 97 tests passed in the available
  shell, including the TD3+BC, PDDL planner/executor, deployment-controller,
  logging, and result-path tests. Two SCRL tests skipped because Multiworld is
  external. Seven MuJoCo-dependent test imports/setup cases could not run
  because the external MuJoCo installation and omitted robot assets were not
  configured in this publication shell; no test assertion failed.
- Verified TD3+BC, PDDL planner/executor, deployment adapter, and result-analysis imports.
- Verified TD3+BC and analysis command-line parsers.
- Verified all three deployment result sets contain 100 episodes and seeds 0-99 where matched histories are available.
- Rechecked key published counts: SCRL + LAMA object0 grasp/placement 81/78; TD3+BC + LAMA 2/0; Flat SCRL 60/1; full-task success 0 for every controller.
- Verified all 121 entries in `provenance/results_manifest.csv` against the published result files.
- Validated PDF, SVG, and PNG figure formats.
- Found no bundled checkpoints, datasets, videos, files larger than 1 MB, symlinks, credentials, user-specific HPC paths, W&B directories, or original Git history.
- Preserved the SCRL and TD3+BC MIT licenses, the TD3+BC upstream revision record, and the Gymnasium MIT notice for the adapted MuJoCo wrapper.
- Verified the release tree before its initial commit and checked the staged
  snapshot with `git diff --cached --check` during finalization.

## Intentionally skipped

- MuJoCo environment, IK, attachment, and trajectory-generation tests require
  the separately installed MuJoCo runtime and omitted Stretch/YCB assets.
- Two SCRL tests require the external Multiworld dependency.
- No training, simulation, GPU evaluation, or Fast Downward planning job was launched.
- Dataset checksums were not computed for artifacts as large as 77 GB; exact sizes and identifiers are recorded instead.

## Release conditions

- Keep the unresolved Stretch/YCB assets excluded unless their individual licenses are established.

Jaxon Cheng has confirmed authorship and publication rights for the
thesis-specific source, PDDL, documentation, selected results, and figures,
including the original Stretch environment developed during the SGCRL phase
and `state_observation_wrapper.py`.

## Warnings

- The archived PyTorch build reports version `2.1.2.post304`; this cluster-specific build may not resolve from public PyPI. A compatible PyTorch 2.1.2/CUDA build may be needed on another system.
- The archived torchvision installation emits an image-extension ABI warning in this shell, although the selected non-rendering validation tests pass.
- Exact environment behavior cannot be validated without the excluded MuJoCo assets and original checkpoints.
- The source snapshot contains inherited upstream comments and references to additional research-code influences; `NOTICE.md`, `docs/ATTRIBUTION.md`, and `provenance/CODE_ATTRIBUTION.csv` are the authoritative attribution records for this release.

## SGCRL provenance update

After the SGCRL-to-SCRL history was clarified, all Python, JSON, CSV, PDDL, and
shell static checks passed again; local Markdown links and all 121 published
result hashes also remained valid. The executable AST of the three Python files
receiving documentation/comment changes matched the original release behavior.
A repeat invocation of the 111-test suite timed out after 120 seconds before
producing test output during a period of slow shared-filesystem access. The same
suite had passed immediately before these provenance-only edits with 106 tests
passing and five dependency/asset skips.

## Crop-only release update

The unused RAD-derived augmentation functions and transform module were removed
after confirming that every retained thesis configuration selects only SCRL's
`crop` implementation. Source comparison and deterministic tensor tests confirm
that the retained crop function is unchanged from the original research
workspace. Unsupported augmentation names now fail explicitly. Daniel Swoboda's
scoped MIT authorization for the two adapted manipulation IK files is recorded
in `third_party/licenses/MANIPULATION-IK-LICENSE`.
