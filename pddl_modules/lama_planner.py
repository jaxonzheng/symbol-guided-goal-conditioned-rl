"""
Small wrapper around Fast Downward's LAMA planner aliases.

The deployment code should not need to know where Fast Downward writes plans or
how to parse planner output. This module keeps that interface narrow:
PDDL domain/problem files in, grounded symbolic actions out.
"""

from dataclasses import dataclass
import os
from pathlib import Path
import shutil
import subprocess
import tempfile
from typing import List, Optional, Sequence

from pddl_modules.pddl_descriptor_bridge import GroundAction, parse_ground_action


DEFAULT_LAMA_ALIAS = "seq-sat-lama-2011"


@dataclass
class LAMAPlanResult:
    """Result from one LAMA planner invocation."""

    actions: List[GroundAction]
    plan_file: Path
    stdout: str
    stderr: str
    returncode: int
    command: List[str]


def find_fast_downward(explicit_cmd: Optional[str] = None) -> str:
    """
    Find a Fast Downward executable.

    Search order:
    1. Explicit CLI argument.
    2. LAMA_PLANNER or FAST_DOWNWARD environment variable.
    3. Common executable names on PATH.
    """
    candidates = [
        explicit_cmd,
        os.environ.get("LAMA_PLANNER"),
        os.environ.get("FAST_DOWNWARD"),
        shutil.which("fast-downward.py"),
        shutil.which("fast-downward"),
        shutil.which("downward.py"),
    ]

    for candidate in candidates:
        if candidate:
            return str(candidate)

    raise FileNotFoundError(
        "Could not find Fast Downward/LAMA. Install Fast Downward or pass "
        "--planner-cmd /path/to/fast-downward.py. You can also set "
        "LAMA_PLANNER or FAST_DOWNWARD."
    )


def parse_plan_file(plan_file: Path) -> List[GroundAction]:
    """Parse a Fast Downward sas_plan file into grounded symbolic actions."""
    if not plan_file.exists():
        raise FileNotFoundError(f"LAMA did not produce a plan file: {plan_file}")

    actions: List[GroundAction] = []
    for raw_line in plan_file.read_text().splitlines():
        line = raw_line.strip()
        if not line or line.startswith(";"):
            continue
        if line.startswith("(") and line.endswith(")"):
            actions.append(parse_ground_action(line))
            continue
        # Be permissive for planner variants that omit parentheses.
        if not line.startswith("cost"):
            actions.append(parse_ground_action(line))

    return actions


def resolve_fast_downward_plan_file(plan_file: Path) -> Path:
    """
    Return the plan file Fast Downward actually wrote.

    With satisficing aliases such as LAMA, Fast Downward may write numbered
    anytime plans like ``sas_plan.1`` instead of the exact ``sas_plan`` path.
    Prefer the exact file, then the highest numbered sibling.
    """
    plan_file = Path(plan_file)
    if plan_file.exists():
        return plan_file

    candidates = sorted(
        plan_file.parent.glob(plan_file.name + ".*"),
        key=lambda path: (
            int(path.name.rsplit(".", 1)[-1])
            if path.name.rsplit(".", 1)[-1].isdigit()
            else -1
        ),
    )
    if candidates:
        return candidates[-1]

    raise FileNotFoundError(f"LAMA did not produce a plan file: {plan_file}")


def run_lama_planner(
    domain_file: Path,
    problem_file: Path,
    planner_cmd: Optional[str] = None,
    alias: str = DEFAULT_LAMA_ALIAS,
    plan_file: Optional[Path] = None,
    extra_args: Optional[Sequence[str]] = None,
    timeout: Optional[float] = None,
) -> LAMAPlanResult:
    """
    Run Fast Downward with a LAMA alias and return parsed grounded actions.

    Args:
        domain_file: PDDL domain path.
        problem_file: PDDL problem path.
        planner_cmd: Path to fast-downward.py/fast-downward. Auto-detected if omitted.
        alias: Fast Downward alias, defaulting to seq-sat-lama-2011.
        plan_file: Where Fast Downward should write the plan.
        extra_args: Additional driver arguments, if needed.
        timeout: Optional subprocess timeout in seconds.
    """
    domain_file = Path(domain_file).resolve()
    problem_file = Path(problem_file).resolve()
    if not domain_file.exists():
        raise FileNotFoundError(f"Domain file not found: {domain_file}")
    if not problem_file.exists():
        raise FileNotFoundError(f"Problem file not found: {problem_file}")

    executable = find_fast_downward(planner_cmd)
    if plan_file is None:
        plan_file = problem_file.with_name(problem_file.stem + ".sas_plan")
    plan_file = Path(plan_file).resolve()
    plan_file.parent.mkdir(parents=True, exist_ok=True)
    if plan_file.exists():
        plan_file.unlink()
    for stale_plan in plan_file.parent.glob(plan_file.name + ".*"):
        if stale_plan.name.rsplit(".", 1)[-1].isdigit():
            stale_plan.unlink()

    command = [
        executable,
        "--alias",
        alias,
        "--plan-file",
        str(plan_file),
        str(domain_file),
        str(problem_file),
    ]
    if extra_args:
        command.extend(extra_args)

    # Fast Downward writes intermediate files such as output.sas in its CWD.
    # Isolate each invocation so concurrent planner jobs cannot remove them.
    with tempfile.TemporaryDirectory(prefix="fast-downward-") as planner_cwd:
        completed = subprocess.run(
            command,
            cwd=planner_cwd,
            text=True,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            timeout=timeout,
            check=False,
        )

    if completed.returncode != 0:
        raise RuntimeError(
            "LAMA planner failed with return code "
            f"{completed.returncode}.\nCommand: {' '.join(command)}\n"
            f"STDOUT:\n{completed.stdout}\nSTDERR:\n{completed.stderr}"
        )

    try:
        actual_plan_file = resolve_fast_downward_plan_file(plan_file)
    except FileNotFoundError:
        # Fast Downward can return successfully without writing a plan when
        # the problem is unsolvable. Represent that as an empty planner result
        # so the executor can distinguish `no_plan` from invocation failure.
        actual_plan_file = plan_file
        actions = []
    else:
        actions = parse_plan_file(actual_plan_file)
    return LAMAPlanResult(
        actions=actions,
        plan_file=actual_plan_file,
        stdout=completed.stdout,
        stderr=completed.stderr,
        returncode=completed.returncode,
        command=command,
    )
