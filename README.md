# Symbol-Guided Goal-Conditioned Reinforcement Learning for Domestic Service Robots

Research code and compact experimental artifacts for the Master's thesis **Symbol-Guided Goal-Conditioned Reinforcement Learning for Domestic Service Robots**. The project investigates whether symbolic task planning can decompose long-horizon table-tidying tasks into geometric subgoals that goal-conditioned visuomotor policies can execute on a simulated Stretch 3 mobile manipulator.

The project combines:

- Stabilizing Contrastive Reinforcement Learning (SCRL) for image-conditioned control;
- LAMA/PDDL planning for symbolic task decomposition and recovery;
- a goal-conditioned TD3+BC baseline using 27-D geometric states and goals;
- a MuJoCo model of a Stretch 3 mobile manipulator; and
- matched evaluation of SCRL + LAMA, TD3+BC + LAMA, and direct Flat SCRL deployment.

The thesis initially explored Grace Liu, Michael Tang, and Benjamin Eysenbach's
[**Single-Goal Contrastive Reinforcement Learning (SGCRL)**](https://github.com/graliuce/sgcrl) as a separate
research framework. A Stretch MuJoCo environment was added during that local
SGCRL research phase. When the work transitioned to Stabilizing Contrastive
Reinforcement Learning, the reusable environment was intentionally migrated
into this workspace and subsequently extended for the thesis. The abandoned
SGCRL training framework is not included and is not a dependency of this
SCRL-based repository. See
[Attribution](docs/ATTRIBUTION.md) for file-level provenance and license scope.

## Contribution scope

This repository does **not** claim authorship of the Stabilizing Contrastive
Reinforcement Learning (SCRL) or TD3+BC algorithms. SCRL is inherited from
Chongyi Zheng and collaborators' upstream implementation, and the pinned
TD3+BC core is Scott Fujimoto's upstream implementation. The thesis work
integrates and extends these methods for the Stretch table-tidying setting.
Its principal software contributions are the symbolic PDDL/LAMA execution
layer, geometric and visual subgoal construction, the four-level curriculum
and dataset tooling, goal-conditioned TD3+BC integration, policy-agnostic
deployment, and matched evaluation and analysis. The Stretch environment was
originally developed by Jaxon Cheng during the earlier local SGCRL research
phase, migrated into SCRL, and then substantially extended for this thesis.
Third-party components within it remain separately attributed.

The per-file distinction between unmodified upstream code, modified upstream
code, thesis additions, SGCRL-migrated components, and other third-party code
is recorded in
[`provenance/CODE_ATTRIBUTION.csv`](provenance/CODE_ATTRIBUTION.csv).

## Architecture

The planner and learned controller are deliberately separated behind a shared
execution interface:

```text
MuJoCo state -> geometric predicate grounding -> LAMA/PDDL plan
             -> symbolic action -> deterministic geometric goal
             -> visual goal (SCRL) or 27-D geometric goal (TD3+BC)
             -> normalized 4-D robot action -> execution and replanning
```

LAMA selects one grounded symbolic primitive at a time. The shared executor
constructs the corresponding temporary MuJoCo goal state, invokes either the
image-conditioned SCRL controller or geometric TD3+BC controller, checks the
same symbolic postconditions, and replans when execution changes the grounded
state. The four-level curriculum progressively extends demonstrations from one
pick stage to two-object pick-and-place behavior. Flat SCRL bypasses LAMA and
directly tests the selected C2 policy against a full-task goal image.

## Repository map

| Path | Contents |
|---|---|
| `rlkit/` | SCRL/RLKit implementation and training support |
| `baselines/td3_bc/` | Goal-conditioned TD3+BC adaptation |
| `third_party/TD3_BC/` | Unmodified upstream TD3+BC implementation and license |
| `stretch_env/` | Stretch MuJoCo environment code; redistributable assets are not bundled |
| `pddl_file/` | PDDL domains and selected curriculum/diagnostic problems |
| `pddl_modules/` | Grounding, goal rendering, controllers, and shared deployment executor |
| `pddl_scripts/` | Planning, trajectory generation, conversion, deployment, and evaluation entry points |
| `experiments/` | SCRL and TD3+BC training entry points |
| `scripts/` | Dataset validation and result-analysis utilities |
| `configs/slurm/` | Sanitized examples of the historical HPC configurations |
| `results/` | Curated compact metrics, deployment summaries, and thesis figures |
| `tests/` | Focused regression tests |
| `docs/` | Installation, data, training, deployment, evaluation, attribution, and limitations |
| `provenance/` | External artifact and source provenance manifests |

## Main results

The final matched deployment evaluation used 100 seeds per controller. Full two-object task success was **0/100 for SCRL + LAMA, TD3+BC + LAMA, and Flat SCRL**. The principal differences occurred in first-object manipulation: SCRL + LAMA physically grasped object0 in 81/100 episodes and placed it in 78/100, TD3+BC + LAMA achieved 2/100 and 0/100, and Flat SCRL achieved 60/100 and 1/100. See [Results](docs/RESULTS.md) for definitions and limitations.

Flat SCRL was not trained as a separate monolithic full-task controller. It directly deployed the existing C2 SCRL checkpoint against a fixed complete-task goal outside that checkpoint's C2 training distribution.

## Quick start

The code was validated in Python 3.9.23. Start with:

```bash
conda env create -f environment.yml
conda activate symbol-guided-gcrl
```

Then provide the separately distributed MuJoCo assets, demonstrations, evaluation goals, and checkpoints described in [Datasets and Artifacts](docs/DATASETS.md). Fast Downward with the `seq-sat-lama-2011` alias is required for the historical LAMA configuration.

Basic checks that do not require assets:

```bash
python -m pytest -q tests/test_pddl_exclusive_effects.py
python scripts/analyze_three_controller_deployment.py --help
python experiments/train_td3_bc.py --help
```

Training and deployment require external artifacts. Refer to:

- [Installation](docs/INSTALLATION.md)
- [Training](docs/TRAINING.md)
- [Deployment](docs/DEPLOYMENT.md)
- [Evaluation](docs/EVALUATION.md)
- [Datasets and Artifacts](docs/DATASETS.md)

## Reproducibility scope

This public tree intentionally excludes large datasets, model checkpoints, raw Slurm and W&B logs, caches, private cluster configuration, and robot/YCB assets with unresolved redistribution permissions. Compact structured metrics and provenance records are included. Some historical experiments did not record an explicit random seed, and some exact historical peak checkpoints are no longer available. These limitations are catalogued in [Limitations](docs/LIMITATIONS.md).

## License and attribution

The root MIT license preserves Chongyi Zheng's upstream SCRL notice and covers
Jaxon Cheng's thesis-specific additions. The original TD3+BC files retain their
separate MIT license under `third_party/TD3_BC/`; other applicable third-party
notices are preserved under `third_party/licenses/`. The root license does not
relicense separately attributed third-party files. Unused RAD-derived
augmentations were excluded, while the unchanged SCRL crop augmentation used
by the thesis configurations remains available. Daniel Swoboda authorized MIT
redistribution of the two adapted manipulation-package IK files with
attribution; the scoped notice is preserved in
`third_party/licenses/MANIPULATION-IK-LICENSE`. See [NOTICE](NOTICE.md),
[Attribution](docs/ATTRIBUTION.md), and the
[file-level attribution table](provenance/CODE_ATTRIBUTION.csv) for details.
