# Symbol-Guided Goal-Conditioned Reinforcement Learning for Domestic Service Robots

Research code and compact experimental artifacts for the Master's thesis **Symbol-Guided Goal-Conditioned Reinforcement Learning for Domestic Service Robots**. The project studies whether a symbolic task planner can decompose long-horizon table-tidying tasks into geometric subgoals that goal-conditioned visuomotor controllers can execute with a simulated Stretch 3 mobile manipulator.

The released system combines Stabilizing Contrastive Reinforcement Learning (SCRL), LAMA/PDDL task planning, a goal-conditioned TD3+BC baseline, a custom MuJoCo manipulation environment, and shared deployment and evaluation infrastructure.

## Simulation Environment

<p align="center">
  <img src="docs/figures/mujoco_environment.svg" alt="Stretch 3 MuJoCo simulation environment, workspace layout, and policy observation" width="100%">
</p>
<p align="center"><em>Stretch 3 MuJoCo environment, table-tidying workspace, and visual policy observation.</em></p>

The environment models a Stretch 3 mobile manipulator interacting with two objects and a container. It exposes RGB observations for SCRL, geometric state features for TD3+BC, contact-based attachment state, and symbolic predicates grounded from the live MuJoCo scene. Robot and YCB assets are distributed separately; see [Datasets and Artifacts](docs/DATASETS.md) and [Assets](docs/ASSETS.md).

## Key Contributions

This repository does **not** claim authorship of the SCRL or TD3+BC algorithms. The thesis-specific work integrates and extends them for long-horizon mobile manipulation:

- a PDDL/LAMA layer that grounds MuJoCo states, plans symbolic actions, constructs geometric subgoals, and replans after state changes;
- deterministic geometric and visual goal generation for shared SCRL and TD3+BC deployment;
- a four-level curriculum and motion-planning pipeline for offline demonstration generation;
- a goal-conditioned TD3+BC adaptation using 27-D geometric states and goals with the same normalized 4-D robot action interface;
- a policy-agnostic executor for SCRL + LAMA and TD3+BC + LAMA, plus direct Flat SCRL deployment; and
- matched-seed evaluation, failure analysis, and compact provenance-traceable result artifacts.

The Stretch MuJoCo environment was originally developed by Jaxon Cheng during an earlier Single-Goal Contrastive Reinforcement Learning (SGCRL) research phase, then migrated into SCRL and substantially extended for this thesis. The abandoned SGCRL training framework is not included and is not a dependency of this repository.

## System Architecture

<p align="center">
  <img src="docs/figures/deployment_pipeline.svg" alt="Symbolic SCRL deployment architecture from MuJoCo state through LAMA planning and goal construction to policy execution" width="100%">
</p>
<p align="center"><em>Online deployment: LAMA decomposes the task, a geometric descriptor constructs each subgoal, and the low-level policy executes one symbolic action at a time.</em></p>

During deployment, the current MuJoCo scene is grounded into symbolic predicates and passed to LAMA. For each selected action, the shared executor creates a deterministic temporary MuJoCo goal state. SCRL receives the current RGB observation and a rendered visual goal; TD3+BC receives normalized 27-D current and goal states. Both controllers output the same normalized four-dimensional action `(base, lift, arm, gripper)`. Symbolic postconditions determine primitive completion and trigger replanning when the grounded state changes.

The deployment figure shows the SCRL visual-goal path. TD3+BC uses the same planner, geometric goal state, environment, action interface, postcondition checks, timeouts, and replanning logic, but replaces visual rendering with the geometric state-goal adapter.

## Training Pipeline

<p align="center">
  <img src="docs/figures/training_pipeline.svg" alt="Offline SCRL training and demonstration generation pipeline" width="100%">
</p>
<p align="center"><em>Offline training: symbolic actions define geometric goals, motion planning generates demonstrations, and rendered trajectories train the goal-conditioned SCRL controller.</em></p>

Training and deployment are distinct. Demonstrations are generated **offline** by translating symbolic actions into geometric start-goal pairs, planning collision-aware trajectories, rolling them out in MuJoCo, and rendering visual trajectories. SCRL then learns a goal-conditioned policy from the fixed demonstration data using its contrastive critic and behavior-cloning regularization. The geometric TD3+BC baseline is trained separately from reconstructed physical demonstration transitions.

The four curriculum levels progressively extend the demonstrated behavior from the first pick stage to longer pick-and-place sequences. At deployment time, the learned controller acts closed-loop under symbolic subgoals; the motion planner used to create demonstrations is not the online controller.

## Experimental Results

<p align="center">
  <img src="docs/figures/stagewise_success.svg" alt="Stage-wise manipulation success for SCRL plus LAMA, TD3+BC plus LAMA, and Flat SCRL" width="100%">
</p>
<p align="center"><em>Episode-level, ever-achieved stage success over 100 evaluation episodes per configuration. Error bars are 95% Wilson confidence intervals.</em></p>

Full two-object task success was **0/100 for SCRL + LAMA, TD3+BC + LAMA, and Flat SCRL**. The nonzero values therefore represent partial manipulation progress, not successful completion of the full task. SCRL + LAMA physically grasped object0 in 81/100 episodes and placed it in 78/100; TD3+BC + LAMA achieved 2/100 and 0/100; Flat SCRL achieved 60/100 and 1/100.

Flat SCRL was **not** a separately trained monolithic full-task controller. It directly reused the existing C2 SCRL checkpoint with a fixed complete-task goal image outside that checkpoint's C2 training distribution. Although the evaluations used the same seed range, the direct Flat SCRL protocol and planner-based protocols differ in goal construction and execution structure; the figure is therefore an informative deployment comparison, not a strictly matched algorithmic baseline.

<p align="center">
  <img src="docs/figures/replanning_recovery.svg" alt="Replanning and recovery outcomes for SCRL plus LAMA and TD3+BC plus LAMA" width="100%">
</p>
<p align="center"><em>Episode-level replanning and recovery outcomes for the two planner-based deployment configurations.</em></p>

Replanning was invoked in every planner-based episode. SCRL + LAMA completed a primitive after replanning in 76/100 episodes and recovered from 76/77 logged wrong-object holding states, but these recoveries did not produce full-task completion. TD3+BC + LAMA rarely reached equivalent manipulation states. Definitions, metric reconciliation, and methodological limitations are documented in [Results](docs/RESULTS.md) and the [deployment interpretation](results/evaluation/deployment/THESIS_INTERPRETATION.md).

## Quick Start

The thesis environment used Python 3.9.23. Create the documented environment with:

```bash
conda env create -f environment.yml
conda activate symbol-guided-gcrl
```

Provide the separately distributed MuJoCo assets, demonstrations, evaluation goals, and checkpoints described in [Datasets and Artifacts](docs/DATASETS.md). Fast Downward with the `seq-sat-lama-2011` alias is required for the historical LAMA configuration.

Basic checks that do not require robot assets:

```bash
python -m pytest -q tests/test_pddl_exclusive_effects.py
python scripts/analyze_three_controller_deployment.py --help
python experiments/train_td3_bc.py --help
```

Detailed workflows:

- [Installation](docs/INSTALLATION.md)
- [Training](docs/TRAINING.md)
- [Deployment](docs/DEPLOYMENT.md)
- [Evaluation](docs/EVALUATION.md)
- [Datasets and Artifacts](docs/DATASETS.md)

## Repository Structure

| Path | Contents |
|---|---|
| `rlkit/` | SCRL/RLKit implementation and training support |
| `baselines/td3_bc/` | Goal-conditioned TD3+BC adaptation |
| `third_party/TD3_BC/` | Unmodified upstream TD3+BC implementation and license |
| `stretch_env/` | Stretch MuJoCo environment code; redistributable assets are not bundled |
| `pddl_file/` | PDDL domains and selected curriculum and diagnostic problems |
| `pddl_modules/` | Grounding, goal construction, controllers, and shared deployment executor |
| `pddl_scripts/` | Planning, trajectory generation, conversion, deployment, and evaluation entry points |
| `experiments/` | SCRL and TD3+BC training entry points |
| `scripts/` | Dataset validation and result-analysis utilities |
| `configs/slurm/` | Sanitized examples of the historical HPC configurations |
| `results/` | Curated compact metrics, deployment summaries, and thesis figures |
| `tests/` | Focused regression tests |
| `docs/` | Installation, data, training, deployment, evaluation, attribution, and limitations |
| `provenance/` | External artifact and file-level source provenance manifests |

## Reproducibility and Limitations

The public repository intentionally excludes large datasets, model checkpoints, raw Slurm and W&B logs, caches, private cluster configuration, and Stretch/YCB assets whose redistribution was not established. Compact structured metrics and provenance records are included. Some historical runs did not record an explicit random seed, some exact historical peak checkpoints are unavailable, and complete environment behavior cannot be reproduced without the external artifacts.

The reported long-horizon evaluations demonstrate substantial first-object progress for SCRL + LAMA but no full two-object completion. They should not be interpreted as evidence that symbolic planning alone resolves low-level manipulation failures. See [Limitations](docs/LIMITATIONS.md) and [Release Validation](docs/VALIDATION.md) for the complete scope.

## Attribution, License, and Citation

The root MIT license preserves Chongyi Zheng's upstream SCRL notice and covers Jaxon Cheng's thesis-specific additions. This release does not claim authorship of the underlying Stabilizing Contrastive Reinforcement Learning algorithm. The original TD3+BC files retain Scott Fujimoto's MIT license under `third_party/TD3_BC/`; other applicable third-party notices are under `third_party/licenses/`. The root license does not relicense separately attributed third-party files.

Unused RAD-derived augmentations were excluded, while the unchanged SCRL crop augmentation used by the thesis remains available. Daniel Swoboda authorized MIT redistribution of the two adapted manipulation-package IK files with attribution; the scoped notice is preserved in `third_party/licenses/MANIPULATION-IK-LICENSE`.

See [NOTICE](NOTICE.md), [Attribution](docs/ATTRIBUTION.md), and the [file-level attribution table](provenance/CODE_ATTRIBUTION.csv) for provenance and license scope. Citation metadata is provided in [`CITATION.cff`](CITATION.cff). When using the repository, please also cite the upstream SCRL and TD3+BC works identified in the attribution documentation.
