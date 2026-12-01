# Training

## SCRL

The SCRL entry point is `experiments/train_eval_stable_contrastive_rl.py`. It accepts Abseil flags and nested `--arg_binding` overrides. A typical invocation is:

```bash
python experiments/train_eval_stable_contrastive_rl.py \
  --data_dir=/path/to/data \
  --demo_pkl=/path/to/demonstrations.pkl \
  --eval_goals=/path/to/eval_goals.pkl \
  --base_log_dir=/path/to/output \
  --seed=0 \
  --arg_binding='algo_kwargs.num_epochs=300' \
  --arg_binding='algo_kwargs.eval_epoch_freq=5'
```

The four-level historical curriculum warm-started each level from the selected checkpoint of the preceding level. Sanitized historical settings are in `configs/slurm/` and structured run configurations are under `results/training/scrl_curriculum/`. Paths to data and checkpoints must be supplied locally.

## Goal-conditioned TD3+BC

The adapted baseline concatenates a normalized 27-D current geometric state and a normalized 27-D geometric goal. Its actor emits the same four normalized robot actions used by SCRL.

```bash
python experiments/train_td3_bc.py \
  --dataset /path/to/physical_c1_dataset \
  --dataset-format physical_pkl \
  --physical-expected-transitions 109 \
  --curriculum-stage 1 \
  --curriculum-problem-file pddl_file/curriculum_training_problem-1.pddl \
  --future-goal-sampling dynamic \
  --batch-size 256 \
  --max-timesteps 25000 \
  --seed 0 \
  --output-dir /path/to/output
```

The selected C2 baseline used five-event future-goal sampling, 50% compatible cross-trajectory placement-goal relabeling, the hybrid C2 goal-achievement mode, and `alpha=0.1`. Its sanitized configuration and compact metrics are under `results/training/td3_bc/4926714/`.

## Datasets

Do not point training at the public `results/` directory. Training requires external RGB demonstration PKLs for SCRL or per-trajectory physical geometric PKLs for TD3+BC. Dataset identities and sizes are documented in `provenance/datasets.json`.

## Historical Slurm configurations

`configs/slurm/` contains sanitized provenance examples, not portable one-command launchers. Cluster partitions, QoS names, module initialization, filesystem paths, and resource requests must be adapted to the target system. Generated logs and private cluster configuration are intentionally absent.
