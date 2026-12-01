#!/usr/bin/env python3
"""Train goal-conditioned TD3+BC on Stretch planner demonstrations."""

import argparse
import json
import os
import random
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import numpy as np
import torch

from baselines.td3_bc.dataset import (
    DynamicFutureGoalReplayBuffer,
    GeometricGoalAchievement,
    HybridC2GoalAchievement,
    ObjectCentricGoalAchievement,
    load_goal_conditioned_json,
    load_goal_conditioned_physical_pkls,
)
from baselines.td3_bc.env import (
    BEST_CHECKPOINT_METRIC_LABEL,
    DemonstrationGoalSelector,
    GeometricStateWrapper,
    TERMINATE_EVALUATION_ON_CURRICULUM_SUCCESS,
    evaluation_checkpoint_score,
    evaluate_policy,
)
from baselines.td3_bc.metrics import (
    TD3BCMetricsAdapter,
    curriculum1_action_diagnostics,
)
from baselines.td3_bc.policy import (
    GoalConditionedBehaviorCloning,
    GoalConditionedTD3BC,
)
from baselines.td3_bc.state import StretchGeometricStateExtractor
from baselines.td3_bc.wandb_logging import OptionalWandbLogger
from third_party.TD3_BC.utils import ReplayBuffer

UPSTREAM_COMMIT = "8791ad7d7656cb8396f1b3ac8c37f170b2a2dd5f"
REWARD_MODE = "future_geometric_goal_minus_one_zero"
SUCCESS_SOURCE = "shared_curriculum_pddl_predicates"


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", required=True)
    parser.add_argument(
        "--dataset-format", choices=("auto", "json", "physical_pkl"), default="auto"
    )
    parser.add_argument("--scene-xml", default="simple_scene_two_objects_container.xml")
    parser.add_argument("--num-objects", type=int, default=2)
    parser.add_argument("--object-ids", default="0,1")
    parser.add_argument("--max-trajectories", type=int)
    parser.add_argument(
        "--physical-expected-transitions",
        type=int,
        help="Keep only physical PKLs with exactly this many transitions.",
    )
    parser.add_argument("--max-timesteps", type=int, default=1_000_000)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--future-goal-seed", type=int)
    parser.add_argument(
        "--future-goal-sampling",
        choices=("dynamic", "fixed"),
        default="dynamic",
        help="Resample a future goal per minibatch or retain one fixed goal per transition.",
    )
    parser.add_argument("--immediate-goal-probability", type=float, default=0.0)
    parser.add_argument(
        "--goal-achievement-mode",
        choices=("full_geometric", "object_centric", "hybrid_c2"),
        default="full_geometric",
    )
    parser.add_argument("--object-goal-position-threshold", type=float, default=0.03)
    parser.add_argument("--target-object-index", type=int, default=0)
    parser.add_argument("--event-focus-probability", type=float, default=0.0)
    parser.add_argument("--event-displacement-threshold", type=float, default=0.02)
    parser.add_argument("--event-lift-height-threshold", type=float, default=0.85)
    parser.add_argument(
        "--cross-trajectory-final-goal-probability", type=float, default=0.0
    )
    parser.add_argument(
        "--event-sampling-mode",
        choices=("legacy_three_event", "five_event"),
        default="legacy_three_event",
    )
    for event_name in ("displacement", "attachment", "lift", "release", "placement"):
        parser.add_argument(f"--event-{event_name}-weight", type=float, default=1.0)
    parser.add_argument("--extend-final-hold-to", type=int, default=110)
    parser.add_argument(
        "--terminal-mode",
        default="goal_achieved_or_demonstration_end",
        help="Deprecated compatibility flag; goal-conditioned terminals are fixed.",
    )
    parser.add_argument("--alpha", type=float, default=2.5)
    parser.add_argument(
        "--actor-objective",
        choices=("td3_bc", "pure_bc"),
        default="td3_bc",
    )
    parser.add_argument("--discount", type=float, default=0.99)
    parser.add_argument("--tau", type=float, default=0.005)
    parser.add_argument("--policy-noise", type=float, default=0.2)
    parser.add_argument("--noise-clip", type=float, default=0.5)
    parser.add_argument("--policy-freq", type=int, default=2)
    parser.add_argument("--output-dir", default="td3_bc_runs/debug")
    parser.add_argument("--pretrained-model")
    parser.add_argument("--normalization-path")

    parser.add_argument("--curriculum-stage", type=int, choices=(1, 2, 3, 4))
    parser.add_argument("--curriculum-problem-file")
    parser.add_argument("--comparison-curriculum-problem-file")
    parser.add_argument("--eval-goals")
    parser.add_argument("--eval-episodes", type=int, default=25)
    parser.add_argument("--eval-freq", type=int, default=10_000)
    parser.add_argument("--eval-max-path-length", type=int, default=300)
    parser.add_argument("--eval-seed", type=int, default=0)
    parser.add_argument("--task-stage", default="pick_grasp")
    parser.add_argument(
        "--suppress-eval-debug-logging",
        action="store_true",
        help="Disable unconditional per-step environment prints during evaluation.",
    )

    parser.add_argument("--wandb", action="store_true")
    parser.add_argument("--wandb-project", default="stretch_td3_bc")
    parser.add_argument("--wandb-entity")
    parser.add_argument("--wandb-group", default="td3_bc_full_sequence")
    parser.add_argument("--wandb-name")
    parser.add_argument("--wandb-tags", default="")
    parser.add_argument("--wandb-mode", choices=("online", "offline", "disabled"))
    parser.add_argument("--wandb-log-interval", type=int, default=100)
    return parser.parse_args()


def experiment_config(args, extractor, dataset, dataset_format, object_ids):
    dataset_path = Path(args.dataset)
    return {
        "algorithm": (
            "Behavior Cloning"
            if args.actor_objective == "pure_bc"
            else "TD3+BC"
        ),
        "algorithm_source": "sfujim/TD3_BC",
        "upstream_commit": UPSTREAM_COMMIT,
        "policy_type": "goal_conditioned",
        "observation_mode": "geometric_state_and_future_geometric_goal",
        "state_layout": "robot4_attachments2_objects14_container7",
        "state_dim": extractor.state_dim,
        "goal_dim": extractor.state_dim,
        "actor_input_dim": 2 * extractor.state_dim,
        "action_dim": 4,
        "object_ids": list(object_ids),
        "num_objects": args.num_objects,
        "scene_xml": args.scene_xml,
        "dataset/path": str(dataset_path),
        "dataset/format": dataset_format,
        "dataset/transitions": dataset.size,
        "dataset/file_bytes": dataset_path.stat().st_size if dataset_path.is_file() else None,
        "dataset/max_trajectories": args.max_trajectories,
        "dataset/physical_expected_transitions": args.physical_expected_transitions,
        "reward_mode": (
            "c2_hybrid_intermediate_object_final_region_minus_one_zero"
            if args.goal_achievement_mode == "hybrid_c2"
            else (
                "object_centric_position_attachment_minus_one_zero"
                if args.goal_achievement_mode == "object_centric"
                else REWARD_MODE
            )
        ),
        "goal_achievement_mode": args.goal_achievement_mode,
        "object_goal_position_threshold_m": args.object_goal_position_threshold,
        "target_object_index": args.target_object_index,
        "success_source": SUCCESS_SOURCE,
        "terminal_mode": "goal_achieved_or_demonstration_end",
        "future_goal_seed": (
            args.seed if args.future_goal_seed is None else args.future_goal_seed
        ),
        "future_goal_sampling": args.future_goal_sampling,
        "immediate_goal_probability": args.immediate_goal_probability,
        "event_focus_probability": args.event_focus_probability,
        "event_displacement_threshold_m": args.event_displacement_threshold,
        "event_lift_height_threshold_m": args.event_lift_height_threshold,
        "cross_trajectory_final_goal_probability": (
            args.cross_trajectory_final_goal_probability
        ),
        "cross_trajectory_final_goal_transform": (
            "donor_object0_pose_in_source_container_frame"
        ),
        "event_sampling_mode": args.event_sampling_mode,
        "event_category_weights": {
            name: getattr(args, f"event_{name}_weight")
            for name in ("displacement", "attachment", "lift", "release", "placement")
        },
        "event_motion_reference": "sampled_transition_current_state",
        "event_stationary_holds_excluded": True,
        "extend_final_hold_to": args.extend_final_hold_to,
        "seed": args.seed,
        "max_timesteps": args.max_timesteps,
        "batch_size": args.batch_size,
        "discount": args.discount,
        "tau": args.tau,
        "policy_noise": args.policy_noise,
        "noise_clip": args.noise_clip,
        "policy_freq": args.policy_freq,
        "alpha": args.alpha,
        "actor_objective": args.actor_objective,
        "state_normalization": "dataset_mean_std_eps_1e-3",
        "uses_lama": False,
        "uses_pddl_policy_input": False,
        "uses_primitive_labels": False,
        "uses_curriculum_stage_input": False,
        "uses_intermediate_subgoals": True,
        "curriculum_stage": args.curriculum_stage,
        "curriculum_problem_file": args.curriculum_problem_file,
        "comparison_curriculum_problem_file": args.comparison_curriculum_problem_file,
        "evaluation/goals": args.eval_goals,
        "evaluation/episodes": args.eval_episodes,
        "evaluation/frequency": args.eval_freq,
        "evaluation/max_path_length": args.eval_max_path_length,
        "evaluation/reset_seed_rule": "eval_seed_plus_episode_index",
        "pretrained_model": args.pretrained_model,
        "normalization/path": args.normalization_path,
        "slurm_job_id": os.environ.get("SLURM_JOB_ID"),
        **dataset.diagnostics(),
    }


def main():
    args = parse_args()
    if args.wandb_log_interval < 1:
        raise ValueError("--wandb-log-interval must be at least 1")
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)

    object_ids = tuple(int(value) for value in args.object_ids.split(",") if value)
    if args.curriculum_stage is not None and not args.curriculum_problem_file:
        raise ValueError("--curriculum-problem-file is required for curriculum training")
    if args.curriculum_stage is not None and not args.eval_goals:
        raise ValueError("--eval-goals is required for curriculum training")

    if object_ids != (0, 1) or args.num_objects != 2:
        raise ValueError("The validated curriculum state layout requires objects 0,1")
    extractor = StretchGeometricStateExtractor(
        object_ids=object_ids,
        object_qpos_addrs=(21, 28),
        container_qpos_addr=35,
    )
    if extractor.state_dim != 27:
        raise ValueError(
            f"Goal-conditioned configuration is 27-D for two objects; got "
            f"{extractor.state_dim}"
        )
    if args.goal_achievement_mode == "object_centric":
        achievement = ObjectCentricGoalAchievement(
            num_objects=len(object_ids),
            target_object_index=args.target_object_index,
            position_threshold=args.object_goal_position_threshold,
        )
    elif args.goal_achievement_mode == "hybrid_c2":
        if args.curriculum_stage != 2:
            raise ValueError("hybrid_c2 goal achievement is valid only for Curriculum 2")
        achievement = HybridC2GoalAchievement(
            num_objects=len(object_ids),
            target_object_index=args.target_object_index,
            position_threshold=args.object_goal_position_threshold,
        )
    else:
        achievement = GeometricGoalAchievement(num_objects=len(object_ids))

    dataset_format = args.dataset_format
    if dataset_format == "auto":
        dataset_path = Path(args.dataset)
        dataset_format = (
            "physical_pkl"
            if dataset_path.is_dir() or dataset_path.suffix.lower() in {".pkl", ".pickle"}
            else "json"
        )
    if dataset_format == "json":
        if Path(args.dataset).suffix.lower() != ".json":
            raise ValueError("JSON dataset format requires a .json file")
        from scripts.stretch_env_factory import make_stretch_pick_env

        semantics_env = make_stretch_pick_env(
            num_objects=args.num_objects,
            scene_xml=args.scene_xml,
        )
        try:
            dataset = load_goal_conditioned_json(
                args.dataset,
                extractor,
                seed=args.seed if args.future_goal_seed is None else args.future_goal_seed,
                immediate_goal_probability=args.immediate_goal_probability,
                extend_final_hold_to=args.extend_final_hold_to,
                max_trajectories=args.max_trajectories,
                curriculum_stage=args.curriculum_stage,
                scrl_env=semantics_env,
                achievement=achievement,
            )
        finally:
            semantics_env.close()
    else:
        dataset = load_goal_conditioned_physical_pkls(
            args.dataset,
            seed=args.seed if args.future_goal_seed is None else args.future_goal_seed,
            immediate_goal_probability=args.immediate_goal_probability,
            max_trajectories=args.max_trajectories,
            expected_transitions=args.physical_expected_transitions,
            achievement=achievement,
        )
    goal_selector = DemonstrationGoalSelector(
        dataset.trajectory_initial_states,
        dataset.trajectory_final_states,
        num_objects=len(object_ids),
    )
    if args.normalization_path:
        normalization = np.load(args.normalization_path)
        state_mean = np.asarray(normalization["mean"], dtype=np.float32).reshape(1, -1)
        state_std = np.asarray(normalization["std"], dtype=np.float32).reshape(1, -1)
    else:
        state_mean = dataset.observations.mean(0, keepdims=True).astype(np.float32)
        state_std = (
            dataset.observations.std(0, keepdims=True) + 1e-3
        ).astype(np.float32)

    if args.future_goal_sampling == "dynamic":
        replay_buffer = DynamicFutureGoalReplayBuffer(
            dataset,
            state_mean,
            state_std,
            seed=args.seed if args.future_goal_seed is None else args.future_goal_seed,
            immediate_goal_probability=args.immediate_goal_probability,
            achievement=achievement,
            event_focus_probability=args.event_focus_probability,
            event_displacement_threshold=args.event_displacement_threshold,
            event_lift_height_threshold=args.event_lift_height_threshold,
            cross_trajectory_final_goal_probability=(
                args.cross_trajectory_final_goal_probability
            ),
            event_sampling_mode=args.event_sampling_mode,
            event_category_weights={
                name: getattr(args, f"event_{name}_weight")
                for name in (
                    "displacement", "attachment", "lift", "release", "placement"
                )
            },
            target_object_index=args.target_object_index,
        )
        dataset.normalize_states(state_mean, state_std)
    else:
        dataset.normalize_states(state_mean, state_std)
        replay_buffer = ReplayBuffer(
            2 * extractor.state_dim, 4, max_size=max(dataset.size, 1)
        )
        dataset.load_replay_buffer(replay_buffer)
    if args.actor_objective == "pure_bc":
        policy = GoalConditionedBehaviorCloning(
            geometric_state_dim=extractor.state_dim,
            action_dim=4,
        )
        if args.pretrained_model:
            policy.load(args.pretrained_model)
    else:
        upstream_policy = GoalConditionedTD3BC(
            geometric_state_dim=extractor.state_dim,
            action_dim=4,
            max_action=1.0,
            discount=args.discount,
            tau=args.tau,
            policy_noise=args.policy_noise,
            noise_clip=args.noise_clip,
            policy_freq=args.policy_freq,
            alpha=args.alpha,
        )
        if args.pretrained_model:
            upstream_policy.load(args.pretrained_model)
        policy = TD3BCMetricsAdapter(upstream_policy)
    config = experiment_config(args, extractor, dataset, dataset_format, object_ids)
    wandb_name = args.wandb_name or (
        f"{os.environ['SLURM_JOB_ID']}_td3_bc"
        if os.environ.get("SLURM_JOB_ID")
        else None
    )
    logger = OptionalWandbLogger(
        enabled=args.wandb,
        project=args.wandb_project,
        entity=args.wandb_entity,
        group=args.wandb_group,
        name=wandb_name,
        mode=args.wandb_mode,
        tags=[tag.strip() for tag in args.wandb_tags.split(",") if tag.strip()],
        config=config,
    )

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    np.savez(
        output_dir / "state_normalization.npz",
        mean=state_mean,
        std=state_std,
    )
    np.savez_compressed(
        output_dir / "demonstration_goal_bank.npz",
        initial_states=goal_selector.initial_states,
        final_states=goal_selector.final_states,
    )

    eval_env = None
    comparison_eval_env = None
    eval_goal_indices = None
    eval_goals = None
    if args.eval_goals:
        import pickle
        from scripts.stretch_env_factory import make_stretch_pick_env

        with Path(args.eval_goals).open("rb") as handle:
            eval_goals = pickle.load(handle)
        goal_count = len(eval_goals["reset_objects_xyz"])
        if args.eval_episodes > goal_count:
            raise ValueError(
                f"Requested {args.eval_episodes} episodes from {goal_count} goals"
            )
        rng = np.random.RandomState(args.eval_seed)
        eval_goal_indices = rng.choice(
            goal_count, size=args.eval_episodes, replace=False
        ).tolist()
        eval_reset_seeds = [args.eval_seed + index for index in range(args.eval_episodes)]
        def make_eval_env(problem_file):
            base_env = make_stretch_pick_env(
                num_objects=args.num_objects,
                scene_xml=args.scene_xml,
                render_mode="rgb_array",
                task_stage=args.task_stage,
                curriculum_problem_file=problem_file,
                target_obj_id=0,
                force_pick_grasp_gripper=False,
                force_place_move_align_gripper=True,
                pick_grasp_reset_to_pregrasp=False,
                pick_grasp_attach_mode="contact",
                terminate_on_curriculum_success=(
                    TERMINATE_EVALUATION_ON_CURRICULUM_SUCCESS
                ),
                debug_step_logging=not args.suppress_eval_debug_logging,
            )
            return GeometricStateWrapper(base_env, extractor)

        eval_env = make_eval_env(args.curriculum_problem_file)
        if args.comparison_curriculum_problem_file:
            comparison_eval_env = make_eval_env(
                args.comparison_curriculum_problem_file
            )

    def configure_eval_reset(episode, wrapped_env):
        goal_index = eval_goal_indices[episode]
        base_env = wrapped_env.env
        base_env.set_next_reset_objects_pose(
            eval_goals["reset_objects_xyz"][goal_index],
            mask=eval_goals["reset_objects_mask"][goal_index],
        )
        base_env.set_next_reset_container_pose(
            eval_goals["container_xyz"][goal_index]
        )

    def curriculum_success(_wrapped_env, info):
        return bool(info.get("curriculum_goal_success", False))

    best_score = float("-inf")
    best_step = None
    evaluation_records = []

    def run_evaluation(step):
        nonlocal best_score, best_step
        if eval_env is None:
            return None
        metrics = evaluate_policy(
            policy,
            eval_env,
            state_mean,
            state_std,
            goal_selector,
            curriculum_success,
            episodes=args.eval_episodes,
            max_path_length=args.eval_max_path_length,
            before_reset=configure_eval_reset,
            episode_reset_seeds=eval_reset_seeds,
        )
        if comparison_eval_env is not None:
            comparison = evaluate_policy(
                policy,
                comparison_eval_env,
                state_mean,
                state_std,
                goal_selector,
                curriculum_success,
                episodes=args.eval_episodes,
                max_path_length=args.eval_max_path_length,
                before_reset=configure_eval_reset,
                episode_reset_seeds=eval_reset_seeds,
            )
            metrics.update({
                f"historical_p0/{key}": value
                for key, value in comparison.items()
            })
        if args.curriculum_stage == 1:
            metrics.update(curriculum1_action_diagnostics(policy, dataset))
        record = {"training_step": int(step), **metrics}
        evaluation_records.append(record)
        with (output_dir / "evaluations.jsonl").open("a") as handle:
            handle.write(json.dumps(record, sort_keys=True) + "\n")
        logger.log_evaluation(metrics, step)
        score = evaluation_checkpoint_score(metrics)
        print(
            f"{args.actor_objective} evaluation {step}: "
            f"{json.dumps(metrics, sort_keys=True)}"
        )
        checkpoint_prefix = output_dir / f"checkpoint_step_{int(step)}"
        policy.save(str(checkpoint_prefix))
        if score > best_score:
            best_score = score
            best_step = int(step)
            policy.save(str(output_dir / "best"))
            (output_dir / "best_checkpoint.json").write_text(
                json.dumps(
                    {
                        "model_prefix": str((output_dir / "best").resolve()),
                        "normalization_path": str(
                            (output_dir / "state_normalization.npz").resolve()
                        ),
                        "step": best_step,
                        "score": best_score,
                        "metric": BEST_CHECKPOINT_METRIC_LABEL,
                        "episodes": args.eval_episodes,
                    },
                    indent=2,
                ) + "\n"
            )
        return metrics

    try:
        run_evaluation(0)
        for step in range(1, args.max_timesteps + 1):
            metrics = policy.train(replay_buffer, args.batch_size)
            should_log = (
                step <= 2
                or step % args.wandb_log_interval == 0
                or step == args.max_timesteps
            )
            if should_log:
                logger.log_training(metrics, step)
            if step == 1 or step % 10_000 == 0:
                print(f"TD3+BC update {step}/{args.max_timesteps}: {metrics}")

            if step % args.eval_freq == 0 or step == args.max_timesteps:
                run_evaluation(step)

        policy.save(str(output_dir / "model"))
        metadata = {
            **config,
            "wandb_enabled": args.wandb,
            "wandb_run_id": logger.run_id,
            "evaluation_goal_indices": eval_goal_indices,
            "best_evaluation_score": best_score if eval_env is not None else None,
            "best_evaluation_step": best_step,
        }
        (output_dir / "metadata.json").write_text(
            json.dumps(metadata, indent=2) + "\n"
        )
        print(json.dumps(metadata, indent=2))
    finally:
        logger.finish()
        if eval_env is not None:
            eval_env.close()
        if comparison_eval_env is not None:
            comparison_eval_env.close()


if __name__ == "__main__":
    main()
