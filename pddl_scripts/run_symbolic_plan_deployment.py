#!/usr/bin/env python3
"""Run one persistent LAMA block-curriculum deployment episode."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from pddl_modules.align_deployment import (
    GenericActionExecutor,
    PostconditionMonitor,
    RGBObservationRenderer,
    SCRLController,
    SCRLPolicyRunner,
    build_block_curriculum_goal_renderer_registry,
)
from pddl_modules.lama_planner import DEFAULT_LAMA_ALIAS
from pddl_modules.pddl_problem import load_problem_goal_literals
from pddl_modules.pddl_state_manager import PDDLStateManager
from pddl_modules.runtime_problem import RuntimePDDLProblemBuilder
from pddl_modules.symbolic_plan_executor import (
    SymbolicPlanExecutor,
    prefer_macro_object_first,
)


DEFAULT_PRIMITIVE_HORIZONS = {
    "align": 225,
    "pick": 330,
    "move_align": 225,
    "place": 330,
    "cluttered_pick": 600,
    "place_sequence": 600,
}

SPECIALIST_PRIMITIVES = {"align", "pick", "move_align", "place"}


def deployment_environment_kwargs(args):
    """Build the shared physical environment used by every low-level policy."""
    return {
        "num_objects": args.num_objects,
        "scene_xml": args.scene_xml,
        "task_stage": "sequence_pick_place",
        "curriculum_problem_file": args.goal_problem,
        "target_obj_id": 0,
        "force_pick_grasp_gripper": False,
        "force_place_move_align_gripper": True,
        "pick_grasp_reset_to_pregrasp": False,
        "pick_grasp_attach_mode": "contact",
        "terminate_on_curriculum_success": False,
        "render_mode": "rgb_array",
        "camera_name": "left_front_view",
    }


def parse_primitive_horizons(values):
    horizons = dict(DEFAULT_PRIMITIVE_HORIZONS)
    for value in values:
        try:
            action_name, raw_horizon = value.split("=", maxsplit=1)
            action_name = action_name.strip().lower()
            horizon = int(raw_horizon)
        except (TypeError, ValueError) as error:
            raise argparse.ArgumentTypeError(
                f"Invalid primitive horizon {value!r}; expected ACTION=STEPS"
            ) from error
        if not action_name or horizon <= 0:
            raise argparse.ArgumentTypeError(
                f"Invalid primitive horizon {value!r}; steps must be positive"
            )
        horizons[action_name] = horizon
    return horizons


def parse_checkpoint_bindings(values):
    bindings = {}
    for value in values:
        try:
            action_name, checkpoint = value.split("=", maxsplit=1)
        except (TypeError, ValueError) as error:
            raise argparse.ArgumentTypeError(
                f"Invalid primitive checkpoint {value!r}; expected ACTION=PATH"
            ) from error
        action_name = action_name.strip().lower()
        checkpoint = checkpoint.strip()
        if not action_name or not checkpoint:
            raise argparse.ArgumentTypeError(
                f"Invalid primitive checkpoint {value!r}; expected ACTION=PATH"
            )
        bindings[action_name] = checkpoint
    return bindings


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--policy",
        choices=("scrl", "td3_bc"),
        default="scrl",
        help="Low-level controller used by the shared symbolic execution loop.",
    )
    parser.add_argument(
        "--checkpoint",
        help=(
            "Shared SCRL checkpoint or TD3+BC checkpoint prefix used for every "
            "primitive unless overridden."
        ),
    )
    parser.add_argument(
        "--normalization-path",
        help="Saved state_normalization.npz required by --policy td3_bc.",
    )
    parser.add_argument(
        "--td3-ood-threshold",
        type=float,
        default=10.0,
        help="Absolute normalized-input threshold used only for TD3+BC logging.",
    )
    parser.add_argument(
        "--primitive-checkpoint",
        action="append",
        default=[],
        metavar="ACTION=PATH",
        help=(
            "Route one primitive to a specialist checkpoint. May be repeated; "
            "this is an explicit deviation from shared-policy deployment."
        ),
    )
    parser.add_argument(
        "--domain", default="pddl_file/curriculum_domain.pddl"
    )
    parser.add_argument(
        "--goal-problem",
        default="pddl_file/curriculum_problem_delta8.pddl",
        help="PDDL problem whose :goal defines the final symbolic task goal.",
    )
    parser.add_argument(
        "--runtime-problem", default="/tmp/stretch_runtime_deployment.pddl"
    )
    parser.add_argument(
        "--plan-file", default="/tmp/stretch_runtime_deployment.sas_plan"
    )
    parser.add_argument(
        "--scene-xml", default="simple_scene_two_objects_container.xml"
    )
    parser.add_argument("--num-objects", type=int, default=2)
    parser.add_argument("--num-containers", type=int, default=1)
    parser.add_argument("--planner-cmd")
    parser.add_argument("--lama-alias", default=DEFAULT_LAMA_ALIAS)
    parser.add_argument("--planner-timeout", type=float, default=120.0)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument(
        "--preferred-first-object",
        type=int,
        help=(
            "Diagnostic-only: execute this object's complete pick/place macro "
            "pair first when LAMA returns independent macro pairs."
        ),
    )
    parser.add_argument("--total-horizon", type=int, default=1800)
    parser.add_argument(
        "--max-replans",
        type=int,
        default=3,
        help="Maximum number of LAMA replans after the initial plan.",
    )
    parser.add_argument(
        "--primitive-horizon",
        action="append",
        default=[],
        metavar="ACTION=STEPS",
        help=(
            "Override a primitive horizon. May be repeated; defaults are "
            "align=225, pick=330, move_align=225, place=330."
            " Macro defaults are cluttered_pick=600 and place_sequence=600."
        ),
    )
    parser.add_argument(
        "--disable-gripper-constraints",
        action="store_true",
        help=(
            "Pass policy gripper outputs through unchanged. By default, PDDL "
            "effects prevent within-primitive gripper reversals."
        ),
    )
    parser.add_argument("--result-json")
    parser.add_argument("--evaluation-configuration")
    parser.add_argument(
        "--evaluation-replanning",
        choices=("with_replanning", "without_replanning"),
    )
    args = parser.parse_args()
    primitive_checkpoints = parse_checkpoint_bindings(args.primitive_checkpoint)
    required_actions = SPECIALIST_PRIMITIVES
    unknown_actions = set(primitive_checkpoints) - set(DEFAULT_PRIMITIVE_HORIZONS)
    if unknown_actions:
        parser.error(
            "Unknown --primitive-checkpoint actions: "
            + ", ".join(sorted(unknown_actions))
        )
    if args.policy == "td3_bc":
        if primitive_checkpoints:
            parser.error("--primitive-checkpoint is supported only by --policy scrl")
        if not args.checkpoint:
            parser.error("--policy td3_bc requires --checkpoint")
        if not args.normalization_path:
            parser.error("--policy td3_bc requires --normalization-path")
        if args.td3_ood_threshold <= 0.0:
            parser.error("--td3-ood-threshold must be positive")
    elif args.normalization_path:
        parser.error("--normalization-path is used only by --policy td3_bc")
    if (
        args.policy == "scrl"
        and not args.checkpoint
        and set(primitive_checkpoints) != required_actions
    ):
        missing = required_actions - set(primitive_checkpoints)
        parser.error(
            "Without --checkpoint, provide specialist checkpoints for: "
            + ", ".join(sorted(missing))
        )
    args.primitive_checkpoints = primitive_checkpoints
    return args


def _literal_to_dict(literal):
    return {
        "text": str(literal),
        "predicate": literal.predicate,
        "args": list(literal.args),
        "negated": bool(literal.negated),
    }


def _check_to_dict(check):
    return {
        "literal": _literal_to_dict(check.literal),
        "satisfied": bool(check.value),
    }


def _state_to_dict(state):
    return {
        "on_table": sorted(state.on_table),
        "gripper_aligned": sorted(state.gripper_aligned),
        "holding": sorted(state.holding),
        "handempty": bool(state.handempty),
        "container_aligned": [list(pair) for pair in sorted(state.container_aligned)],
        "in_container": [list(pair) for pair in sorted(state.in_container)],
    }


def result_to_dict(result):
    planner = result.planner_result
    return {
        "initial_symbolic_state": _state_to_dict(result.initial_symbolic_state),
        "configured_goal": [
            _literal_to_dict(literal) for literal in result.configured_goal
        ],
        "runtime_problem_path": str(result.runtime_problem_path),
        "planner": None
        if planner is None
        else {
            "returncode": int(planner.returncode),
            "command": list(planner.command),
            "plan_file": str(planner.plan_file),
        },
        "plan": [str(action) for action in result.plan],
        "replan_count": result.replan_count,
        "planning_attempts": [
            {
                "attempt_index": attempt.attempt_index,
                "replan_index": attempt.replan_index,
                "reason": attempt.reason,
                "symbolic_state": _state_to_dict(attempt.symbolic_state),
                "runtime_problem_path": str(attempt.runtime_problem_path),
                "plan": [str(action) for action in attempt.plan],
                "planner_plan": (
                    []
                    if attempt.planner_result is None
                    else [str(action) for action in attempt.planner_result.actions]
                ),
                "abandoned_action_index": attempt.abandoned_action_index,
                "abandoned_action": (
                    None
                    if attempt.abandoned_action is None
                    else str(attempt.abandoned_action)
                ),
                "cumulative_steps": attempt.cumulative_steps,
                "precondition_checks": [
                    _check_to_dict(check)
                    for check in attempt.precondition_checks
                ],
                "planner_error": attempt.planner_error,
            }
            for attempt in result.planning_attempts
        ],
        "current_action_index": result.current_action_index,
        "current_action": (
            None if result.current_action is None else str(result.current_action)
        ),
        "actions": [
            {
                "index": record.index,
                "planning_attempt_index": record.planning_attempt_index,
                "plan_action_index": record.plan_action_index,
                "action": str(record.action),
                "configured_horizon": record.configured_horizon,
                "effective_horizon": record.effective_horizon,
                "steps": record.steps,
                "success": record.success,
                "precondition_checks": [
                    _check_to_dict(check)
                    for check in record.precondition_checks
                ],
                "effect_checks": [
                    _check_to_dict(check) for check in record.effect_checks
                ],
                "failure_reason": record.failure_reason,
                "gripper_constraint": (
                    None
                    if record.gripper_constraint is None
                    else {
                        "mode": record.gripper_constraint.mode,
                        "policy_commands": record.gripper_constraint.policy_commands,
                        "blocked_commands": record.gripper_constraint.blocked_commands,
                        "transition_committed": record.gripper_constraint.transition_committed,
                        "transition_step": record.gripper_constraint.transition_step,
                    }
                ),
                "controller_diagnostics": (
                    None
                    if record.controller_diagnostics is None
                    else dict(record.controller_diagnostics)
                ),
                "physical_diagnostics": (
                    None
                    if record.physical_diagnostics is None
                    else {
                        "target_object_id": record.physical_diagnostics.target_object_id,
                        "attachment_observed": record.physical_diagnostics.attachment_observed,
                        "attachment_first_step": record.physical_diagnostics.attachment_first_step,
                        "placement_observed": record.physical_diagnostics.placement_observed,
                        "placement_first_step": record.physical_diagnostics.placement_first_step,
                    }
                ),
            }
            for record in result.action_records
        ],
        "total_steps": result.total_steps,
        "plan_completed": result.plan_completed,
        "final_goal_checks": [
            _check_to_dict(check) for check in result.final_goal_checks
        ],
        "canonical_full_task_success": result.canonical_full_task_success,
        "failure_reason": result.failure_reason,
        "failure_detail": result.failure_detail,
    }


def main():
    args = parse_args()

    from stretch_env.stretch_pick_env import StretchPickEnv
    primitive_horizons = parse_primitive_horizons(args.primitive_horizon)
    object_ids = tuple(range(args.num_objects))
    container_ids = tuple(range(args.num_containers))
    goal_literals = load_problem_goal_literals(args.goal_problem)
    if (
        args.preferred_first_object is not None
        and args.preferred_first_object not in object_ids
    ):
        raise ValueError(
            f"--preferred-first-object must be one of {object_ids}"
        )

    env = StretchPickEnv(**deployment_environment_kwargs(args))
    try:
        state_manager = PDDLStateManager.from_env(
            env, verbose=True, container_ids=container_ids
        )
        observation_renderer = RGBObservationRenderer(env)
        goal_renderers = build_block_curriculum_goal_renderer_registry(
            env,
            observation_renderer,
            rng=np.random.RandomState(args.seed),
        )
        runner_cache = {}

        def load_runner(checkpoint):
            checkpoint = str(Path(checkpoint).expanduser().resolve())
            if checkpoint not in runner_cache:
                runner_cache[checkpoint] = SCRLPolicyRunner.from_checkpoint(
                    checkpoint, device=args.device
                )
            return runner_cache[checkpoint]

        if args.policy == "scrl":
            shared_runner = load_runner(args.checkpoint) if args.checkpoint else None
            primitive_runners = {
                action_name: load_runner(checkpoint)
                for action_name, checkpoint in args.primitive_checkpoints.items()
            }
            controller = SCRLController(
                goal_renderers=goal_renderers,
                observation_renderer=observation_renderer,
                policy_runner=shared_runner,
                policy_runners=primitive_runners,
            )
        else:
            from pddl_modules.td3_bc_deployment import TD3BCController

            shared_runner = None
            primitive_runners = {}
            controller = TD3BCController.from_checkpoint(
                env=env,
                goal_renderers=goal_renderers,
                checkpoint_prefix=args.checkpoint,
                normalization_path=args.normalization_path,
                device=args.device,
                object_ids=object_ids,
                ood_threshold=args.td3_ood_threshold,
            )
        postcondition_monitor = PostconditionMonitor(
            state_manager.predicate_evaluator,
            domain_file=args.domain,
        )
        action_executor = GenericActionExecutor(
            env=env,
            goal_renderers=goal_renderers,
            policy_runner=shared_runner,
            policy_runners=primitive_runners,
            postcondition_monitor=postcondition_monitor,
            observation_renderer=observation_renderer,
            constrain_gripper=not args.disable_gripper_constraints,
            controller=controller,
        )
        executor = SymbolicPlanExecutor(
            env=env,
            state_manager=state_manager,
            problem_builder=RuntimePDDLProblemBuilder(),
            action_executor=action_executor,
            goal_literals=goal_literals,
            object_ids=object_ids,
            container_ids=container_ids,
            domain_file=args.domain,
            runtime_problem_path=args.runtime_problem,
            plan_file=args.plan_file,
            primitive_horizons=primitive_horizons,
            total_episode_horizon=args.total_horizon,
            max_replans=args.max_replans,
            planner_cmd=args.planner_cmd,
            lama_alias=args.lama_alias,
            planner_timeout=args.planner_timeout,
            plan_transform=(
                None
                if args.preferred_first_object is None
                else lambda plan, _state: prefer_macro_object_first(
                    plan, args.preferred_first_object
                )
            ),
        )
        result = executor.run(seed=args.seed)
        output = result_to_dict(result)
        if args.evaluation_configuration and args.evaluation_replanning:
            output["batch_metadata"] = {
                "configuration": args.evaluation_configuration,
                "replanning": args.evaluation_replanning,
            }
        output["evaluation_config"] = {
            "policy": args.policy,
            "seed": args.seed,
            "shared_checkpoint": (
                None
                if args.checkpoint is None
                else str(Path(args.checkpoint).expanduser().resolve())
            ),
            "primitive_checkpoints": {
                action_name: str(Path(checkpoint).expanduser().resolve())
                for action_name, checkpoint in args.primitive_checkpoints.items()
            },
            "per_skill_deviation_from_shared_policy": bool(
                args.primitive_checkpoints
            ),
            "normalization_path": (
                None
                if args.normalization_path is None
                else str(Path(args.normalization_path).expanduser().resolve())
            ),
            "controller_diagnostics": dict(controller.diagnostics()),
            "max_replans": args.max_replans,
            "total_horizon": args.total_horizon,
            "primitive_horizons": primitive_horizons,
            "gripper_constraints_enabled": not args.disable_gripper_constraints,
            "preferred_first_object": args.preferred_first_object,
            "curriculum_problem_file": str(
                Path(args.goal_problem).expanduser().resolve()
            ),
            "contact_attachment_enabled": True,
            "goal_generation_seed": args.seed,
        }
        output_text = json.dumps(output, indent=2)
        print(output_text)

        if args.result_json:
            result_path = Path(args.result_json).expanduser()
            result_path.parent.mkdir(parents=True, exist_ok=True)
            result_path.write_text(output_text + "\n")
    finally:
        env.close()


if __name__ == "__main__":
    main()
