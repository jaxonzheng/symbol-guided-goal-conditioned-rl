# Evaluation

## Definitions

Training checkpoint selection uses each experiment's recorded endpoint success metric. Curriculum deployment uses PDDL task predicates and early primitive completion where configured. The final planner-based study records both physical events and target-relative symbolic primitive outcomes; these must not be conflated.

The public deployment tables include episode-level ever-achieved physical grasp and placement indicators, full-task success, terminal attempted primitive, replanning counts, and execution steps. A stage marked `not_reached` is not counted as an attempted failure in conditional rates.

## Compact result reproduction

The included figures can be regenerated from the curated CSV/JSON files without checkpoints:

```bash
python scripts/finalize_chapter6_7_deployment_figures.py --help
python scripts/analyze_three_controller_deployment.py --help
```

The exact historical command inputs are represented by the files under `results/evaluation/deployment/`. Generated figures are under `results/figures/` in PDF, SVG, and 300-dpi PNG formats.

## Matched deployment protocol

The planner-based comparison used matched seeds 0-99, a 600-step horizon per macro primitive, a 2,400-step total horizon, at most three replans, deterministic goal generation, contact-based attachment, and shared environment/task logic. Flat SCRL used the same seed set and total horizon but did not execute symbolic primitives.

Because Flat SCRL's fixed complete-task goal was outside the selected C2 policy's training distribution, its result should be interpreted only as direct deployment of the existing C2 checkpoint.
