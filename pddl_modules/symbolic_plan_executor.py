"""State-aware execution and replanning for one persistent MuJoCo episode."""

from __future__ import annotations

import copy
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Mapping, Optional, Sequence, Tuple, Union

from pddl_modules.align_deployment import (
    GenericActionExecutor,
    GenericExecutionResult,
    GripperConstraintSummary,
    PhysicalExecutionDiagnostics,
)
from pddl_modules.lama_planner import (
    DEFAULT_LAMA_ALIAS,
    LAMAPlanResult,
    run_lama_planner,
)
from pddl_modules.pddl_descriptor_bridge import (
    GroundAction,
    GroundLiteral,
    PredicateCheck,
)
from pddl_modules.pddl_state_manager import PDDLState, PDDLStateManager
from pddl_modules.runtime_problem import RuntimePDDLProblemBuilder


def prefer_macro_object_first(
    actions: Sequence[GroundAction], object_id: int
) -> Tuple[GroundAction, ...]:
    """Prefer one object only when the full plan is independent macro pairs.

    Recovery plans can legitimately begin with ``place_sequence`` or contain
    only the actions still needed from the current symbolic state.  Those plans
    must retain LAMA's ordering rather than being rejected or rewritten using
    assumptions that hold only for the initial task state.
    """
    actions = tuple(actions)
    pairs = []
    for index in range(0, len(actions), 2):
        pair = actions[index:index + 2]
        if (
            len(pair) != 2
            or pair[0].name != "cluttered_pick"
            or pair[1].name != "place_sequence"
            or not pair[0].args
            or not pair[1].args
            or pair[0].args[0] != pair[1].args[0]
        ):
            return actions
        pairs.append(pair)

    object_name = f"object{int(object_id)}"
    target_index = next(
        (index for index, pair in enumerate(pairs) if pair[0].args[0] == object_name),
        None,
    )
    if target_index is None or target_index == 0:
        return actions
    preferred = pairs.pop(target_index)
    return tuple(action for pair in (preferred, *pairs) for action in pair)


@dataclass(frozen=True)
class PlanningAttemptRecord:
    """One initial planning or replanning request and its input/output."""

    attempt_index: int
    replan_index: int
    reason: str
    symbolic_state: PDDLState
    runtime_problem_path: Path
    planner_result: Optional[LAMAPlanResult]
    plan: Tuple[GroundAction, ...]
    abandoned_action_index: Optional[int]
    abandoned_action: Optional[GroundAction]
    cumulative_steps: int
    precondition_checks: Tuple[PredicateCheck, ...] = ()
    planner_error: Optional[str] = None


@dataclass(frozen=True)
class ActionExecutionRecord:
    """Outcome of one grounded action in the persistent physical episode."""

    index: int
    planning_attempt_index: int
    plan_action_index: int
    action: GroundAction
    configured_horizon: int
    effective_horizon: int
    steps: int
    success: bool
    precondition_checks: Tuple[PredicateCheck, ...]
    effect_checks: Tuple[PredicateCheck, ...]
    failure_reason: Optional[str] = None
    gripper_constraint: Optional[GripperConstraintSummary] = None
    controller_diagnostics: Optional[Mapping[str, Any]] = None
    physical_diagnostics: Optional[PhysicalExecutionDiagnostics] = None


@dataclass(frozen=True)
class SymbolicPlanExecutionResult:
    """Structured result of state-aware planning in one physical episode."""

    initial_symbolic_state: PDDLState
    configured_goal: Tuple[GroundLiteral, ...]
    runtime_problem_path: Path
    planner_result: Optional[LAMAPlanResult]
    plan: Tuple[GroundAction, ...]
    planning_attempts: Tuple[PlanningAttemptRecord, ...]
    replan_count: int
    action_records: Tuple[ActionExecutionRecord, ...]
    current_action_index: Optional[int]
    current_action: Optional[GroundAction]
    total_steps: int
    plan_completed: bool
    final_goal_checks: Tuple[PredicateCheck, ...]
    canonical_full_task_success: None = None
    failure_reason: Optional[str] = None
    failure_detail: Optional[str] = None


class SymbolicPlanExecutor:
    """Execute LAMA plans persistently and replan only when symbolically needed."""

    def __init__(
        self,
        env,
        state_manager: PDDLStateManager,
        problem_builder: RuntimePDDLProblemBuilder,
        action_executor: GenericActionExecutor,
        goal_literals: Sequence[GroundLiteral],
        object_ids: Sequence[int],
        container_ids: Sequence[int],
        domain_file: Union[str, Path],
        runtime_problem_path: Union[str, Path],
        plan_file: Union[str, Path],
        primitive_horizons: Mapping[str, int],
        total_episode_horizon: int,
        max_replans: int = 3,
        planner: Callable[..., LAMAPlanResult] = run_lama_planner,
        planner_cmd: Optional[str] = None,
        lama_alias: str = DEFAULT_LAMA_ALIAS,
        planner_timeout: Optional[float] = None,
        plan_transform: Optional[
            Callable[[Sequence[GroundAction], PDDLState], Sequence[GroundAction]]
        ] = None,
    ):
        if not goal_literals:
            raise ValueError("goal_literals must not be empty")
        if total_episode_horizon <= 0:
            raise ValueError("total_episode_horizon must be positive")
        if max_replans < 0:
            raise ValueError("max_replans must be non-negative")

        normalized_horizons = {
            str(name).lower(): int(horizon)
            for name, horizon in primitive_horizons.items()
        }
        invalid = {
            name: horizon
            for name, horizon in normalized_horizons.items()
            if horizon <= 0
        }
        if invalid:
            raise ValueError(f"Primitive horizons must be positive: {invalid}")

        self.env = env
        self.state_manager = state_manager
        self.problem_builder = problem_builder
        self.action_executor = action_executor
        self.goal_literals = tuple(goal_literals)
        self.object_ids = tuple(int(i) for i in object_ids)
        self.container_ids = tuple(int(i) for i in container_ids)
        self.domain_file = Path(domain_file).expanduser()
        self.runtime_problem_path = Path(runtime_problem_path).expanduser()
        self.plan_file = Path(plan_file).expanduser()
        self.primitive_horizons = normalized_horizons
        self.total_episode_horizon = int(total_episode_horizon)
        self.max_replans = int(max_replans)
        self.planner = planner
        self.planner_cmd = planner_cmd
        self.lama_alias = str(lama_alias)
        self.planner_timeout = planner_timeout
        self.plan_transform = plan_transform

    def _extract_symbolic_state(self) -> PDDLState:
        return self.state_manager.extract_state_from_mujoco(
            self.env.model,
            self.env.data,
            object_ids=list(self.object_ids),
            container_ids=self.container_ids,
        )

    def _evaluate_configured_goal(self) -> Tuple[PredicateCheck, ...]:
        evaluator = self.state_manager.predicate_evaluator
        if evaluator is None:
            raise RuntimeError(
                "Configured-goal evaluation requires an authoritative predicate "
                "evaluator bound to PDDLStateManager"
            )
        return tuple(
            PredicateCheck(
                literal=literal,
                value=bool(evaluator.evaluate_literal(literal)),
            )
            for literal in self.goal_literals
        )

    @staticmethod
    def _all_satisfied(checks: Sequence[PredicateCheck]) -> bool:
        return bool(checks) and all(check.value for check in checks)

    @staticmethod
    def _preconditions_satisfied(checks: Sequence[PredicateCheck]) -> bool:
        # An action with no declared preconditions is applicable.
        return all(check.value for check in checks)

    @staticmethod
    def _attempt_path(path: Path, replan_index: int) -> Path:
        if replan_index == 0:
            return path
        if path.suffix:
            return path.with_name(
                f"{path.stem}.replan{replan_index}{path.suffix}"
            )
        return path.with_name(f"{path.name}.replan{replan_index}")

    def _plan_from_state(
        self,
        state: PDDLState,
        reason: str,
        replan_index: int,
        cumulative_steps: int,
        abandoned_action_index: Optional[int] = None,
        abandoned_action: Optional[GroundAction] = None,
        precondition_checks: Sequence[PredicateCheck] = (),
    ) -> PlanningAttemptRecord:
        problem_path = self._attempt_path(self.runtime_problem_path, replan_index)
        plan_path = self._attempt_path(self.plan_file, replan_index)
        problem_path = self.problem_builder.write(
            problem_path,
            state_manager=self.state_manager,
            state=state,
            object_ids=self.object_ids,
            container_ids=self.container_ids,
            goal_literals=self.goal_literals,
        )

        planner_result = None
        planner_error = None
        plan: Tuple[GroundAction, ...] = ()
        try:
            planner_result = self.planner(
                domain_file=self.domain_file,
                problem_file=problem_path,
                planner_cmd=self.planner_cmd,
                alias=self.lama_alias,
                plan_file=plan_path,
                timeout=self.planner_timeout,
            )
            plan = tuple(planner_result.actions)
            if self.plan_transform is not None:
                plan = tuple(self.plan_transform(plan, state))
        except Exception as error:
            planner_error = f"{type(error).__name__}: {error}"

        return PlanningAttemptRecord(
            attempt_index=replan_index,
            replan_index=replan_index,
            reason=reason,
            symbolic_state=copy.deepcopy(state),
            runtime_problem_path=problem_path,
            planner_result=planner_result,
            plan=plan,
            abandoned_action_index=abandoned_action_index,
            abandoned_action=abandoned_action,
            cumulative_steps=int(cumulative_steps),
            precondition_checks=tuple(precondition_checks),
            planner_error=planner_error,
        )

    def _result(
        self,
        initial_state: PDDLState,
        attempts: Sequence[PlanningAttemptRecord],
        records: Sequence[ActionExecutionRecord],
        current_action_index: Optional[int],
        current_action: Optional[GroundAction],
        total_steps: int,
        plan_completed: bool,
        failure_reason: Optional[str] = None,
        failure_detail: Optional[str] = None,
    ) -> SymbolicPlanExecutionResult:
        latest = attempts[-1] if attempts else None
        final_goal_checks = self._evaluate_configured_goal()
        return SymbolicPlanExecutionResult(
            initial_symbolic_state=copy.deepcopy(initial_state),
            configured_goal=self.goal_literals,
            runtime_problem_path=(
                latest.runtime_problem_path
                if latest is not None
                else self.runtime_problem_path
            ),
            planner_result=(latest.planner_result if latest is not None else None),
            plan=(latest.plan if latest is not None else ()),
            planning_attempts=tuple(attempts),
            replan_count=max(0, len(attempts) - 1),
            action_records=tuple(records),
            current_action_index=current_action_index,
            current_action=current_action,
            total_steps=int(total_steps),
            plan_completed=bool(plan_completed),
            final_goal_checks=final_goal_checks,
            canonical_full_task_success=self._all_satisfied(final_goal_checks),
            failure_reason=failure_reason,
            failure_detail=failure_detail,
        )

    def run(self, seed: Optional[int] = None) -> SymbolicPlanExecutionResult:
        """Reset once, then execute and replan without resetting physical state."""
        self.env.reset(seed=seed)
        initial_state = self._extract_symbolic_state()
        attempts = []
        records = []
        total_steps = 0
        replan_count = 0

        attempt = self._plan_from_state(
            initial_state,
            reason="initial",
            replan_index=0,
            cumulative_steps=0,
        )
        attempts.append(attempt)
        current_plan = attempt.plan
        current_index = 0

        while True:
            if attempt.planner_error is not None:
                return self._result(
                    initial_state,
                    attempts,
                    records,
                    current_index if current_plan else None,
                    current_plan[current_index]
                    if current_index < len(current_plan)
                    else None,
                    total_steps,
                    plan_completed=False,
                    failure_reason="planner_error",
                    failure_detail=attempt.planner_error,
                )

            if self._all_satisfied(self._evaluate_configured_goal()):
                return self._result(
                    initial_state,
                    attempts,
                    records,
                    current_action_index=None,
                    current_action=None,
                    total_steps=total_steps,
                    plan_completed=True,
                )

            # An empty planner response is definitive for this unchanged state.
            if not current_plan:
                return self._result(
                    initial_state,
                    attempts,
                    records,
                    current_action_index=None,
                    current_action=None,
                    total_steps=total_steps,
                    plan_completed=False,
                    failure_reason="no_plan",
                )

            if total_steps >= self.total_episode_horizon:
                return self._result(
                    initial_state,
                    attempts,
                    records,
                    current_index if current_index < len(current_plan) else None,
                    current_plan[current_index]
                    if current_index < len(current_plan)
                    else None,
                    total_steps,
                    plan_completed=False,
                    failure_reason="total_episode_horizon_exhausted",
                )

            replan_reason = None
            abandoned_action = None
            abandoned_index = None
            precondition_checks: Tuple[PredicateCheck, ...] = ()
            current_state = None

            if current_index >= len(current_plan):
                replan_reason = "plan_exhausted_goal_unsatisfied"
                abandoned_index = current_index
            else:
                next_action = current_plan[current_index]
                # This fresh snapshot is also reused as the next :init if the
                # applicability check invalidates the current plan.
                current_state = self._extract_symbolic_state()
                try:
                    precondition_checks = tuple(
                        self.action_executor.postcondition_monitor.evaluate_preconditions(
                            next_action
                        )
                    )
                except Exception as error:
                    return self._result(
                        initial_state,
                        attempts,
                        records,
                        current_index,
                        next_action,
                        total_steps,
                        plan_completed=False,
                        failure_reason="precondition_evaluation_error",
                        failure_detail=f"{type(error).__name__}: {error}",
                    )
                if not self._preconditions_satisfied(precondition_checks):
                    replan_reason = "precondition_invalid"
                    abandoned_action = next_action
                    abandoned_index = current_index

            if replan_reason is not None:
                if replan_count >= self.max_replans:
                    return self._result(
                        initial_state,
                        attempts,
                        records,
                        abandoned_index,
                        abandoned_action,
                        total_steps,
                        plan_completed=False,
                        failure_reason="max_replans_exceeded",
                    )
                replan_count += 1
                state_for_plan = (
                    current_state
                    if current_state is not None
                    else self._extract_symbolic_state()
                )
                attempt = self._plan_from_state(
                    state_for_plan,
                    reason=replan_reason,
                    replan_index=replan_count,
                    cumulative_steps=total_steps,
                    abandoned_action_index=abandoned_index,
                    abandoned_action=abandoned_action,
                    precondition_checks=precondition_checks,
                )
                attempts.append(attempt)
                current_plan = attempt.plan
                current_index = 0
                continue

            action = current_plan[current_index]
            configured_horizon = self.primitive_horizons.get(action.name)
            if configured_horizon is None:
                return self._result(
                    initial_state,
                    attempts,
                    records,
                    current_index,
                    action,
                    total_steps,
                    plan_completed=False,
                    failure_reason="missing_primitive_horizon",
                    failure_detail=f"No horizon configured for {action.name!r}",
                )

            remaining_steps = self.total_episode_horizon - total_steps
            if remaining_steps <= 0:
                return self._result(
                    initial_state,
                    attempts,
                    records,
                    current_index,
                    action,
                    total_steps,
                    plan_completed=False,
                    failure_reason="total_episode_horizon_exhausted",
                )
            effective_horizon = min(configured_horizon, remaining_steps)

            try:
                action_result: GenericExecutionResult = self.action_executor.execute(
                    action, max_steps=effective_horizon
                )
            except Exception as error:
                return self._result(
                    initial_state,
                    attempts,
                    records,
                    current_index,
                    action,
                    total_steps,
                    plan_completed=False,
                    failure_reason="execution_error",
                    failure_detail=f"{type(error).__name__}: {error}",
                )

            total_steps += int(action_result.steps)
            action_failure = None
            if not action_result.success:
                action_failure = (
                    "total_episode_horizon_exhausted"
                    if total_steps >= self.total_episode_horizon
                    else "primitive_timeout"
                )
            records.append(
                ActionExecutionRecord(
                    index=len(records),
                    planning_attempt_index=attempt.attempt_index,
                    plan_action_index=current_index,
                    action=action,
                    configured_horizon=configured_horizon,
                    effective_horizon=effective_horizon,
                    steps=int(action_result.steps),
                    success=bool(action_result.success),
                    precondition_checks=precondition_checks,
                    effect_checks=tuple(action_result.effect_checks),
                    failure_reason=action_failure,
                    gripper_constraint=action_result.gripper_constraint,
                    controller_diagnostics=action_result.controller_diagnostics,
                    physical_diagnostics=action_result.physical_diagnostics,
                )
            )

            if action_result.success:
                current_index += 1
                # Check the final task immediately, without planning or running
                # an unnecessary remaining primitive.
                self._extract_symbolic_state()
                if self._all_satisfied(self._evaluate_configured_goal()):
                    return self._result(
                        initial_state,
                        attempts,
                        records,
                        current_action_index=None,
                        current_action=None,
                        total_steps=total_steps,
                        plan_completed=True,
                    )
                continue

            if action_failure == "total_episode_horizon_exhausted":
                return self._result(
                    initial_state,
                    attempts,
                    records,
                    current_index,
                    action,
                    total_steps,
                    plan_completed=False,
                    failure_reason=action_failure,
                )

            # A primitive timeout is recoverable. This state is extracted only
            # after failed physical execution and becomes the next PDDL :init.
            if replan_count >= self.max_replans:
                return self._result(
                    initial_state,
                    attempts,
                    records,
                    current_index,
                    action,
                    total_steps,
                    plan_completed=False,
                    failure_reason="max_replans_exceeded",
                )
            replan_count += 1
            post_failure_state = self._extract_symbolic_state()
            attempt = self._plan_from_state(
                post_failure_state,
                reason="primitive_timeout",
                replan_index=replan_count,
                cumulative_steps=total_steps,
                abandoned_action_index=current_index,
                abandoned_action=action,
            )
            attempts.append(attempt)
            current_plan = attempt.plan
            current_index = 0
