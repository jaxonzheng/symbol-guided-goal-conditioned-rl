#!/usr/bin/env python3
"""Validate live MuJoCo state extraction and LAMA planning without control."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

from pddl_modules.lama_planner import DEFAULT_LAMA_ALIAS, run_lama_planner
from pddl_modules.pddl_problem import load_problem_goal_literals
from pddl_modules.pddl_state_manager import PDDLStateManager
from pddl_modules.runtime_problem import RuntimePDDLProblemBuilder
from stretch_env.stretch_pick_env import StretchPickEnv


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--domain",
        default="pddl_file/curriculum_domain.pddl",
        help="Curriculum PDDL domain.",
    )
    parser.add_argument(
        "--goal-problem",
        default="pddl_file/curriculum_problem_delta8.pddl",
        help="PDDL problem whose goal section defines the runtime task goal.",
    )
    parser.add_argument(
        "--runtime-problem",
        default="/tmp/stretch_runtime_problem.pddl",
        help="Generated PDDL problem path.",
    )
    parser.add_argument(
        "--plan-file",
        default="/tmp/stretch_runtime_problem.sas_plan",
        help="Fast Downward output plan path.",
    )
    parser.add_argument(
        "--scene-xml",
        default="simple_scene_two_objects_container.xml",
    )
    parser.add_argument("--num-objects", type=int, default=2)
    parser.add_argument("--num-containers", type=int, default=1)
    parser.add_argument("--planner-cmd")
    parser.add_argument("--lama-alias", default=DEFAULT_LAMA_ALIAS)
    parser.add_argument("--planner-timeout", type=float, default=120.0)
    parser.add_argument("--seed", type=int, default=0)
    return parser.parse_args()


def main():
    args = parse_args()
    object_ids = tuple(range(args.num_objects))
    container_ids = tuple(range(args.num_containers))

    env = StretchPickEnv(
        num_objects=args.num_objects,
        scene_xml=args.scene_xml,
    )
    try:
        env.reset(seed=args.seed)
        manager = PDDLStateManager.from_env(
            env,
            verbose=True,
            container_ids=container_ids,
        )
        state = manager.extract_state_from_mujoco(
            env.model,
            env.data,
            object_ids=list(object_ids),
            container_ids=container_ids,
        )
        facts = manager.predicates_to_pddl_format(
            state,
            vocabulary="curriculum",
        )

        goal_literals = load_problem_goal_literals(args.goal_problem)
        problem_path = RuntimePDDLProblemBuilder().write(
            args.runtime_problem,
            state_manager=manager,
            state=state,
            object_ids=object_ids,
            container_ids=container_ids,
            goal_literals=goal_literals,
        )

        print("\nLive symbolic facts:")
        for predicate, groundings in facts.items():
            for grounding in groundings:
                suffix = f" {' '.join(grounding)}" if grounding else ""
                print(f"  ({predicate}{suffix})")
        print(f"\nRuntime problem: {problem_path}")
        print("Configured goal:")
        for literal in goal_literals:
            print(f"  {literal}")

        result = run_lama_planner(
            domain_file=Path(args.domain),
            problem_file=problem_path,
            planner_cmd=args.planner_cmd,
            alias=args.lama_alias,
            plan_file=Path(args.plan_file),
            timeout=args.planner_timeout,
        )

        print(f"\nParsed GroundAction plan ({len(result.actions)} actions):")
        for index, action in enumerate(result.actions, start=1):
            print(f"  {index}. {action}")
    finally:
        env.close()


if __name__ == "__main__":
    main()
