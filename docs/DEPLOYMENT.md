# Deployment

## Shared LAMA executor

`pddl_scripts/run_symbolic_plan_deployment.py` supports policy-agnostic deployment through the same symbolic planner, state grounding, geometric goal construction, MuJoCo environment, primitive horizons, gripper constraints, replanning logic, and task predicates.

SCRL example:

```bash
python pddl_scripts/run_symbolic_plan_deployment.py \
  --policy scrl \
  --checkpoint /path/to/scrl_c2_best.pt \
  --domain pddl_file/curriculum_training_domain.pddl \
  --goal-problem pddl_file/curriculum_problem_delta8.pddl \
  --preferred-first-object 0 \
  --primitive-horizon cluttered_pick=600 \
  --primitive-horizon place_sequence=600 \
  --total-horizon 2400 \
  --max-replans 3 \
  --seed 0 \
  --result-json /tmp/scrl_seed0.json
```

TD3+BC example:

```bash
python pddl_scripts/run_symbolic_plan_deployment.py \
  --policy td3_bc \
  --checkpoint /path/to/td3_c2/best \
  --normalization-path /path/to/td3_c2/state_normalization.npz \
  --domain pddl_file/curriculum_training_domain.pddl \
  --goal-problem pddl_file/curriculum_problem_delta8.pddl \
  --preferred-first-object 0 \
  --primitive-horizon cluttered_pick=600 \
  --primitive-horizon place_sequence=600 \
  --total-horizon 2400 \
  --max-replans 3 \
  --seed 0 \
  --result-json /tmp/td3_seed0.json
```

The TD3+BC checkpoint prefix may correspond to files such as `best_actor` and `best_critic`; use the exact convention expected by `TD3BCController`. The saved normalization statistics are mandatory and must not be recomputed for deployment.

## Flat SCRL

`pddl_scripts/run_flat_scrl_deployment.py` directly applies the C2 SCRL checkpoint to a fixed full-task goal image without LAMA. This is a distribution-shift diagnostic, not a separately trained monolithic full-task controller.

## External dependencies

Deployment requires the omitted robot assets, model checkpoints, Fast Downward/LAMA, and a functioning MuJoCo renderer. Object1 manipulation is out of distribution for the selected C2 policies, which were primarily trained on object0.
