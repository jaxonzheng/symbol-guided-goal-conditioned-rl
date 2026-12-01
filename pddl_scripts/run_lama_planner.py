#!/usr/bin/env python3
"""
Run LAMA/Fast Downward on a PDDL domain/problem pair and print the symbolic plan.

Example:
    python pddl_scripts/run_lama_planner.py \
        --domain pddl_file/pick_domain.pddl \
        --problem pddl_file/pick01_problem.pddl
"""

import argparse
from pathlib import Path
import sys

repo_root = Path(__file__).parent.parent
sys.path.insert(0, str(repo_root))

from pddl_modules import DEFAULT_LAMA_ALIAS, run_lama_planner


def main() -> None:
    parser = argparse.ArgumentParser(description="Run LAMA on PDDL files.")
    parser.add_argument("--domain", required=True, type=Path, help="PDDL domain file.")
    parser.add_argument("--problem", required=True, type=Path, help="PDDL problem file.")
    parser.add_argument(
        "--planner-cmd",
        default=None,
        help="Path to fast-downward.py/fast-downward. Auto-detected if omitted.",
    )
    parser.add_argument(
        "--alias",
        default=DEFAULT_LAMA_ALIAS,
        help=f"Fast Downward alias to use. Default: {DEFAULT_LAMA_ALIAS}",
    )
    parser.add_argument(
        "--plan-file",
        type=Path,
        default=None,
        help="Output plan path. Default: <problem-stem>.sas_plan next to problem.",
    )
    parser.add_argument("--timeout", type=float, default=None, help="Planner timeout in seconds.")
    args = parser.parse_args()

    result = run_lama_planner(
        domain_file=args.domain,
        problem_file=args.problem,
        planner_cmd=args.planner_cmd,
        alias=args.alias,
        plan_file=args.plan_file,
        timeout=args.timeout,
    )

    print(f"Plan file: {result.plan_file}")
    if not result.actions:
        print("No actions found in plan.")
        return

    print("Plan:")
    for idx, action in enumerate(result.actions, start=1):
        print(f"{idx}. {action}")


if __name__ == "__main__":
    main()
