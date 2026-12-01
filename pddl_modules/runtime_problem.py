"""Build runtime PDDL problems from live symbolic state."""

from __future__ import annotations

from pathlib import Path
from typing import Iterable, Sequence, Union

from pddl_modules.pddl_descriptor_bridge import GroundLiteral
from pddl_modules.pddl_state_manager import PDDLState, PDDLStateManager


def format_ground_literal(literal: GroundLiteral) -> str:
    inner = (
        f"({literal.predicate} {' '.join(literal.args)})"
        if literal.args
        else f"({literal.predicate})"
    )
    return f"(not {inner})" if literal.negated else inner


class RuntimePDDLProblemBuilder:
    """Keep live initial facts separate from the configured task goal."""

    def __init__(
        self,
        domain_name: str = "sequence_pick_place",
        problem_name: str = "runtime-sequence-pick-place",
    ):
        self.domain_name = domain_name
        self.problem_name = problem_name

    def build(
        self,
        state_manager: PDDLStateManager,
        state: PDDLState,
        object_ids: Iterable[int],
        container_ids: Iterable[int],
        goal_literals: Sequence[GroundLiteral],
    ) -> str:
        object_ids = tuple(sorted(int(i) for i in object_ids))
        container_ids = tuple(sorted(int(i) for i in container_ids))
        if not object_ids:
            raise ValueError("At least one object is required")
        if not container_ids:
            raise ValueError("At least one container is required")
        if not goal_literals:
            raise ValueError("At least one goal literal is required")

        objects = " ".join(f"object{i}" for i in object_ids)
        containers = " ".join(f"container{i}" for i in container_ids)
        init_text = state_manager.state_to_pddl_init_string(
            state,
            vocabulary="curriculum",
        )
        goal_text = "\n      ".join(
            format_ground_literal(literal) for literal in goal_literals
        )

        return (
            f"(define (problem {self.problem_name})\n"
            f"  (:domain {self.domain_name})\n\n"
            "  (:objects\n"
            f"    {objects} - object\n"
            f"    {containers} - container\n"
            "  )\n\n"
            "  (:init\n"
            f"    {init_text}\n"
            "  )\n\n"
            "  (:goal\n"
            "    (and\n"
            f"      {goal_text}\n"
            "    )\n"
            "  )\n"
            ")\n"
        )

    def write(
        self,
        output_file: Union[str, Path],
        state_manager: PDDLStateManager,
        state: PDDLState,
        object_ids: Iterable[int],
        container_ids: Iterable[int],
        goal_literals: Sequence[GroundLiteral],
    ) -> Path:
        path = Path(output_file).expanduser()
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(
            self.build(
                state_manager=state_manager,
                state=state,
                object_ids=object_ids,
                container_ids=container_ids,
                goal_literals=goal_literals,
            )
        )
        return path
