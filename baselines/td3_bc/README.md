# Goal-conditioned Stretch TD3+BC

This baseline preserves the pinned `sfujim/TD3_BC` update equations while
conditioning both actor and critics on a geometric goal:

- state: 27-D `robot4 + attachments2 + object poses14 + container7`
- goal: another 27-D geometric state
- actor input: `[state, goal]` (54-D), output: four normalized actions
- critic input: `[state, goal, action]` (58-D)

No PDDL action, primitive one-hot, or curriculum-level identifier is provided to
the policy. `third_party/TD3_BC/` remains unchanged.

## Dataset semantics

`dataset.py` streams the planner JSON and reconstructs the action sequence used
by SCRL using the converter's MuJoCo alignment/place-ready checks. Curriculum 1 contains 74 original motion transitions and 35 repeated
holding transitions, for 109 transitions consumed per trajectory. The repeated
actions remain `[0, 0, 0, -1]`; they are not removed or down-weighted.

By default, every training minibatch dynamically samples a uniformly distributed
future geometric state from the same trajectory for each transition. Reward is
`0` when the next state achieves that sampled goal and `-1` otherwise. A sample
is terminal on goal achievement or at the loaded demonstration endpoint. The
same sampled goal is concatenated to both Bellman states. Use
`--future-goal-sampling fixed` to reproduce the original one-goal-per-transition
behavior for a controlled comparison.

Physical replay datasets can also be streamed directly from a directory of
`trajectory_*.pkl` files. Each file must contain `(T + 1, 27)` geometric states,
`(T, 4)` normalized actions, and a true `final_pddl_success` flag. The corrected
Curriculum-1 exact-length subset is selected with:

```bash
--dataset json_trajectories/sequence_pick_place_physical_contact_v1_4862720 \
--dataset-format physical_pkl \
--physical-expected-transitions 109
```

The achievement test checks robot configuration and attachment identity. It
checks the pose of an object only if that object's pose or attachment changed
between the source state and future goal. Container pose is supplied as policy
context but is not redundantly required to change or match.

## Validation run

The CPU smoke test does not render images, but it uses MuJoCo forward kinematics
to reproduce the historical converter's gripper triggers:

```bash
python experiments/train_td3_bc.py \
  --dataset json_trajectories/sequence_pick_place/sequence_pick_place_curriculum1_lama_4000trajs.json \
  --max-trajectories 2 \
  --max-timesteps 2 \
  --batch-size 8 \
  --output-dir /tmp/td3bc_gc_smoke
```

This is validation only. No revised Slurm curriculum pipeline has been submitted.
Deployment-time conversion from a LAMA action to a geometric goal is deliberately
outside this implementation.

## Difference from the original TD3+BC benchmark setup

The TD3+BC losses, twin critics, target smoothing, delayed policy updates, and
Q-scaled behavior-cloning actor objective are unchanged. This adaptation differs
in its data interface: it concatenates a goal to the state, relabels each offline
transition with a same-trajectory future state, recomputes sparse goal rewards and
terminals, and evaluates manipulation success with this project's curriculum
predicate signal rather than a D4RL normalized return.
