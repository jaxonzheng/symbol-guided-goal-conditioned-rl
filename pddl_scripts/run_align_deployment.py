#!/usr/bin/env python3
"""Exercise align through the generic SCRL deployment infrastructure."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from pddl_modules.align_deployment import (
    TEMPORARY_DELTA1_ALIGN_CHECKPOINT,
    AlignActionExecutor,
    GenericActionExecutor,
    PostconditionMonitor,
    RGBObservationRenderer,
    RuntimeAlignGoalRenderer,
    SCRLPolicyRunner,
    build_block_curriculum_goal_renderer_registry,
)
from pddl_modules.pddl_descriptor_bridge import parse_ground_action
from pddl_modules.pddl_predicate_evaluator import MuJoCoPredicateEvaluator
from stretch_env.stretch_pick_env import StretchPickEnv


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--action", default="(align object0)")
    parser.add_argument(
        "--checkpoint",
        default=str(TEMPORARY_DELTA1_ALIGN_CHECKPOINT),
        help=(
            "SCRL checkpoint. The default Delta-1 checkpoint is only an "
            "infrastructure placeholder until Delta-8 training finishes."
        ),
    )
    parser.add_argument("--scene-xml", default="simple_scene_two_objects_container.xml")
    parser.add_argument("--num-objects", type=int, default=2)
    parser.add_argument("--max-steps", type=int, default=225)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--device", default="auto", help="auto, cpu, cuda, or cuda:N")
    parser.add_argument(
        "--force-open-gripper-smoke",
        action="store_true",
        help="Use the old Delta-1 forced-open align compatibility path.",
    )
    return parser.parse_args()


def _checks_to_json(checks):
    return [
        {"literal": str(check.literal), "satisfied": bool(check.value)}
        for check in checks
    ]


def main():
    args = parse_args()
    action = parse_ground_action(args.action)
    if action.name != "align" or len(action.args) != 1:
        raise ValueError(
            "This Delta-1 compatibility CLI executes only '(align object_i)'"
        )
    target_obj_id = int(action.args[0].removeprefix("object"))

    env = StretchPickEnv(
        num_objects=args.num_objects,
        scene_xml=args.scene_xml,
        task_stage="sequence_pick_place",
        target_obj_id=target_obj_id,
        render_mode="rgb_array",
        camera_name="left_front_view",
    )
    try:
        env.reset(seed=args.seed)
        # Loaded exactly once and reusable for every future action in an episode.
        policy_runner = SCRLPolicyRunner.from_checkpoint(
            args.checkpoint, device=args.device
        )

        if args.force_open_gripper_smoke:
            executor = AlignActionExecutor(
                env=env,
                policy=policy_runner,
                goal_renderer=RuntimeAlignGoalRenderer(env),
            )
            result = executor.execute(action, max_steps=args.max_steps)
            output = {
                "architecture": "delta1_forced_open_compatibility",
                "checkpoint_role": "temporary_delta1_infrastructure_placeholder",
                "action": str(result.action),
                "success": result.success,
                "steps": result.steps,
                "final_alignment_details": result.final_alignment_details,
            }
        else:
            observation_renderer = RGBObservationRenderer(env)
            registry = build_block_curriculum_goal_renderer_registry(
                env, observation_renderer
            )
            evaluator = MuJoCoPredicateEvaluator(env)
            monitor = PostconditionMonitor(evaluator)
            executor = GenericActionExecutor(
                env=env,
                goal_renderers=registry,
                policy_runner=policy_runner,
                postcondition_monitor=monitor,
                observation_renderer=observation_renderer,
            )
            result = executor.execute(action, max_steps=args.max_steps)
            output = {
                "architecture": "generic_production_path",
                "checkpoint_role": "temporary_delta1_infrastructure_placeholder",
                "action": str(result.action),
                "success": result.success,
                "steps": result.steps,
                "effect_checks": _checks_to_json(result.effect_checks),
                "last_control": (
                    None if result.last_control is None else result.last_control.tolist()
                ),
            }

        print(json.dumps(output, indent=2, default=float))
    finally:
        env.close()


if __name__ == "__main__":
    main()
