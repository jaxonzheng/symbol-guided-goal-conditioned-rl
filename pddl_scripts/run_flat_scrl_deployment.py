#!/usr/bin/env python3
"""Evaluate one planner-free, fixed-full-goal SCRL episode."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

from PIL import Image

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from pddl_modules.align_deployment import RGBObservationRenderer, SCRLPolicyRunner
from pddl_modules.flat_scrl_deployment import (
    FlatSCRLEpisodeRunner,
    decode_scrl_rgb,
    flat_deployment_environment_kwargs,
)


DEFAULT_CHECKPOINT = REPO_ROOT / (
    "sbatch/slurm_train_logs/sequence_pick_place_curriculum2_lama_h1200_"
    "threshold0p1/4558536/experiments/train_eval_stable_contrastive_rl/"
    "run0/id0/best.pt"
)
DEFAULT_GOAL_PROBLEM = REPO_ROOT / "pddl_file/curriculum_problem_delta8.pddl"


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, default=DEFAULT_CHECKPOINT)
    parser.add_argument("--goal-problem", type=Path, default=DEFAULT_GOAL_PROBLEM)
    parser.add_argument(
        "--scene-xml", default="simple_scene_two_objects_container.xml"
    )
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--total-horizon", type=int, default=2400)
    parser.add_argument("--trace-stride", type=int, default=25)
    parser.add_argument("--result-json", type=Path, required=True)
    parser.add_argument("--goal-image", type=Path)
    return parser.parse_args()


def main():
    args = parse_args()
    from stretch_env.stretch_pick_env import StretchPickEnv

    checkpoint = args.checkpoint.expanduser().resolve()
    goal_problem = args.goal_problem.expanduser().resolve()
    if not checkpoint.is_file():
        raise FileNotFoundError(checkpoint)
    if not goal_problem.is_file():
        raise FileNotFoundError(goal_problem)

    env = StretchPickEnv(
        **flat_deployment_environment_kwargs(
            num_objects=2,
            scene_xml=args.scene_xml,
            goal_problem=str(goal_problem),
        )
    )
    try:
        observation_renderer = RGBObservationRenderer(env)
        policy = SCRLPolicyRunner.from_checkpoint(checkpoint, device=args.device)
        evaluator = FlatSCRLEpisodeRunner(
            env,
            policy,
            observation_renderer,
            total_horizon=args.total_horizon,
            trace_stride=args.trace_stride,
        )
        result, encoded_goal = evaluator.run(args.seed)
        result["evaluation_config"] = {
            "name": "flat_scrl_complete_two_object_fixed_goal",
            "seed": args.seed,
            "num_objects": 2,
            "total_horizon": args.total_horizon,
            "rgb_image_size": 48,
            "camera": "left_front_view",
            "task_stage": "sequence_pick_place",
            "attachment_mode": "contact",
            "terminate_on_curriculum_success": False,
        }

        args.result_json.parent.mkdir(parents=True, exist_ok=True)
        args.result_json.write_text(json.dumps(result, indent=2) + "\n")
        goal_image = args.goal_image or args.result_json.with_name("full_task_goal.png")
        goal_image.parent.mkdir(parents=True, exist_ok=True)
        Image.fromarray(decode_scrl_rgb(encoded_goal)).save(goal_image)
        print(json.dumps({
            "result_json": str(args.result_json),
            "goal_image": str(goal_image),
            "seed": args.seed,
            "total_steps": result["total_steps"],
            "metrics": result["metrics"],
        }, indent=2))
    finally:
        env.close()


if __name__ == "__main__":
    main()
