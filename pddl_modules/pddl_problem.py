"""Small, reusable helpers for reading STRIPS problem goals."""

from pathlib import Path
from typing import List, Union

from pddl_modules.pddl_descriptor_bridge import (
    GroundLiteral,
    PDDLSymbolicActionBridge,
)


def load_problem_goal_literals(
    problem_file: Union[str, Path],
) -> List[GroundLiteral]:
    """Return the grounded literals in a PDDL problem's ``:goal`` section."""
    path = Path(problem_file).expanduser()
    if not path.exists():
        raise FileNotFoundError(f"PDDL problem file does not exist: {path}")

    parsed = PDDLSymbolicActionBridge._parse_pddl_sexpr(path.read_text())
    if not isinstance(parsed, list):
        raise ValueError(f"Invalid PDDL problem structure: {path}")

    goal_expr = None
    for section in parsed:
        if isinstance(section, list) and section and section[0] == ":goal":
            if len(section) != 2:
                raise ValueError(f"Expected exactly one :goal expression in {path}")
            goal_expr = section[1]
            break

    if goal_expr is None:
        raise ValueError(f"PDDL problem has no :goal section: {path}")

    literals = PDDLSymbolicActionBridge._extract_literals(goal_expr)
    if not literals:
        raise ValueError(f"PDDL problem has an empty :goal section: {path}")
    return literals
