import tempfile
import unittest
from pathlib import Path

from pddl_modules.align_deployment import GenericExecutionResult
from pddl_modules.lama_planner import LAMAPlanResult
from pddl_modules.pddl_descriptor_bridge import (
    GroundAction,
    GroundLiteral,
    PredicateCheck,
)
from pddl_modules.pddl_state_manager import PDDLState
from pddl_modules.symbolic_plan_executor import (
    SymbolicPlanExecutor,
    prefer_macro_object_first,
)


GOAL = GroundLiteral("in", ("object1", "container0"))
ALIGN0 = GroundAction("align", ("object0",))
PICK0 = GroundAction("pick", ("object0",))
MOVE0 = GroundAction("move_align", ("object0", "container0"))
PLACE0 = GroundAction("place", ("object0", "container0"))
MACRO_PICK1 = GroundAction("cluttered_pick", ("object1",))
MACRO_PLACE0 = GroundAction("place_sequence", ("object0", "container0"))
MACRO_PLACE1 = GroundAction("place_sequence", ("object1", "container0"))


class FakeEnv:
    def __init__(self):
        self.model = object()
        self.data = object()
        self.reset_calls = []
        self.state_version = 999
        self.goal_satisfied = False
        self.applicable = {}

    def reset(self, seed=None):
        self.reset_calls.append(seed)
        self.state_version = 0
        self.goal_satisfied = False
        self.applicable = {}


class FakePredicateEvaluator:
    def __init__(self, env):
        self.env = env
        self.calls = []

    def evaluate_literal(self, literal):
        self.calls.append(literal)
        value = self.env.goal_satisfied if literal.predicate == "in" else False
        return not value if literal.negated else value


class FakeStateManager:
    def __init__(self, env):
        self.env = env
        self.predicate_evaluator = FakePredicateEvaluator(env)
        self.extract_calls = 0

    def extract_state_from_mujoco(
        self, model, data, object_ids=None, container_ids=None
    ):
        self.extract_calls += 1
        return PDDLState(
            on_table={self.env.state_version},
            handempty=not self.env.goal_satisfied,
            in_container={(1, 0)} if self.env.goal_satisfied else set(),
        )


class FakeProblemBuilder:
    def __init__(self):
        self.calls = []

    def write(self, output_file, **kwargs):
        path = Path(output_file)
        path.write_text("(runtime problem)\n")
        self.calls.append((path, kwargs))
        return path


class FakePreconditionMonitor:
    def __init__(self, env):
        self.env = env
        self.calls = []

    def evaluate_preconditions(self, action):
        self.calls.append((action, self.env.state_version))
        value = self.env.applicable.get(action, True)
        return (
            PredicateCheck(
                GroundLiteral(f"applicable-{action.name}", action.args), value
            ),
        )


class FakeActionExecutor:
    def __init__(self, env, outcomes):
        self.env = env
        self.outcomes = list(outcomes)
        self.calls = []
        self.states_before = []
        self.postcondition_monitor = FakePreconditionMonitor(env)

    def execute(self, action, max_steps):
        self.calls.append((action, max_steps))
        self.states_before.append(self.env.state_version)
        success, steps, mutation = self.outcomes.pop(0)
        self.env.state_version += steps
        if mutation is not None:
            mutation(self.env)
        return GenericExecutionResult(
            action=action,
            success=success,
            steps=steps,
            effect_checks=(
                PredicateCheck(
                    GroundLiteral(f"effect-{action.name}", action.args), success
                ),
            ),
        )


def planner_result(actions, plan_file):
    return LAMAPlanResult(
        actions=list(actions),
        plan_file=Path(plan_file),
        stdout="planner stdout",
        stderr="",
        returncode=0,
        command=["fast-downward", "problem.pddl"],
    )


class PlannerStub:
    def __init__(self, plans):
        self.plans = list(plans)
        self.calls = []

    def __call__(self, **kwargs):
        self.calls.append(kwargs)
        outcome = self.plans.pop(0)
        if isinstance(outcome, Exception):
            raise outcome
        return planner_result(outcome, kwargs["plan_file"])


class SymbolicPlanExecutorTest(unittest.TestCase):
    def make_executor(
        self,
        tmp_dir,
        plans,
        outcomes=(),
        primitive_horizons=None,
        total_horizon=20,
        max_replans=3,
        plan_transform=None,
    ):
        env = FakeEnv()
        manager = FakeStateManager(env)
        builder = FakeProblemBuilder()
        action_executor = FakeActionExecutor(env, outcomes)
        planner = PlannerStub(plans)
        executor = SymbolicPlanExecutor(
            env=env,
            state_manager=manager,
            problem_builder=builder,
            action_executor=action_executor,
            goal_literals=(GOAL,),
            object_ids=(0, 1),
            container_ids=(0,),
            domain_file=Path(tmp_dir) / "domain.pddl",
            runtime_problem_path=Path(tmp_dir) / "runtime.pddl",
            plan_file=Path(tmp_dir) / "sas_plan",
            primitive_horizons=primitive_horizons
            or {"align": 8, "pick": 9, "move_align": 10, "place": 11},
            total_episode_horizon=total_horizon,
            max_replans=max_replans,
            planner=planner,
            planner_timeout=12.0,
            plan_transform=plan_transform,
        )
        return executor, env, manager, builder, action_executor, planner

    @staticmethod
    def set_goal(env):
        env.goal_satisfied = True

    def test_normal_valid_plan_has_no_unnecessary_replanning(self):
        with tempfile.TemporaryDirectory() as tmp_dir:
            executor, env, _, _, actions, planner = self.make_executor(
                tmp_dir,
                plans=((ALIGN0, PICK0),),
                outcomes=((True, 2, None), (True, 3, self.set_goal)),
            )
            result = executor.run(seed=17)

        self.assertEqual(env.reset_calls, [17])
        self.assertEqual(len(planner.calls), 1)
        self.assertEqual(result.replan_count, 0)
        self.assertEqual([call[0] for call in actions.calls], [ALIGN0, PICK0])
        self.assertEqual([record.steps for record in result.action_records], [2, 3])
        self.assertTrue(result.plan_completed)
        self.assertIsNone(result.failure_reason)
        self.assertTrue(result.canonical_full_task_success)

    def test_preferred_ordering_accepts_executable_partial_recovery_plan(self):
        recovery_plan = (MACRO_PLACE0, MACRO_PICK1, MACRO_PLACE1)
        with tempfile.TemporaryDirectory() as tmp_dir:
            executor, _, _, _, actions, _ = self.make_executor(
                tmp_dir,
                plans=(recovery_plan,),
                outcomes=(
                    (True, 1, None),
                    (True, 1, None),
                    (True, 1, self.set_goal),
                ),
                primitive_horizons={
                    "cluttered_pick": 8,
                    "place_sequence": 8,
                },
                plan_transform=lambda plan, _state: prefer_macro_object_first(
                    plan, 0
                ),
            )
            result = executor.run(seed=2)

        self.assertEqual(result.planning_attempts[0].plan, recovery_plan)
        self.assertIsNone(result.planning_attempts[0].planner_error)
        self.assertEqual([call[0] for call in actions.calls], list(recovery_plan))
        self.assertTrue(result.plan_completed)

    def test_timeout_replans_from_post_failure_state_without_reset(self):
        with tempfile.TemporaryDirectory() as tmp_dir:
            executor, env, _, builder, actions, _ = self.make_executor(
                tmp_dir,
                plans=((PICK0,), (MOVE0,)),
                outcomes=((False, 4, None), (True, 2, self.set_goal)),
            )
            result = executor.run(seed=1)

        self.assertEqual(env.reset_calls, [1])
        self.assertEqual(result.replan_count, 1)
        self.assertEqual(result.planning_attempts[1].reason, "primitive_timeout")
        self.assertEqual(result.planning_attempts[1].symbolic_state.on_table, {4})
        self.assertEqual(builder.calls[1][1]["state"].on_table, {4})
        self.assertEqual(actions.states_before, [0, 4])
        self.assertTrue(result.plan_completed)

    def test_invalid_preconditions_replan_before_policy_execution(self):
        with tempfile.TemporaryDirectory() as tmp_dir:
            executor, env, _, _, actions, _ = self.make_executor(
                tmp_dir,
                plans=((PICK0,), (ALIGN0,)),
                outcomes=((True, 1, self.set_goal),),
            )
            original_reset = env.reset

            def reset(seed=None):
                original_reset(seed)
                env.applicable[PICK0] = False

            env.reset = reset
            result = executor.run()

        self.assertEqual([call[0] for call in actions.calls], [ALIGN0])
        self.assertEqual(result.replan_count, 1)
        attempt = result.planning_attempts[1]
        self.assertEqual(attempt.reason, "precondition_invalid")
        self.assertEqual(attempt.abandoned_action, PICK0)
        self.assertFalse(attempt.precondition_checks[0].value)

    def test_state_change_after_success_invalidates_next_action(self):
        def invalidate_pick(env):
            env.applicable[PICK0] = False

        with tempfile.TemporaryDirectory() as tmp_dir:
            executor, _, _, _, actions, _ = self.make_executor(
                tmp_dir,
                plans=((ALIGN0, PICK0), (MOVE0,)),
                outcomes=((True, 2, invalidate_pick), (True, 1, self.set_goal)),
            )
            result = executor.run()

        self.assertEqual([call[0] for call in actions.calls], [ALIGN0, MOVE0])
        self.assertEqual(result.planning_attempts[1].reason, "precondition_invalid")
        self.assertEqual(result.planning_attempts[1].abandoned_action_index, 1)
        self.assertEqual(result.planning_attempts[1].abandoned_action, PICK0)

    def test_early_final_goal_skips_remaining_actions(self):
        with tempfile.TemporaryDirectory() as tmp_dir:
            executor, _, _, _, actions, planner = self.make_executor(
                tmp_dir,
                plans=((ALIGN0, PICK0, MOVE0),),
                outcomes=((True, 2, self.set_goal),),
            )
            result = executor.run()

        self.assertEqual([call[0] for call in actions.calls], [ALIGN0])
        self.assertEqual(len(planner.calls), 1)
        self.assertTrue(result.plan_completed)

    def test_exhausted_plan_with_unsatisfied_goal_replans(self):
        with tempfile.TemporaryDirectory() as tmp_dir:
            executor, _, _, _, actions, _ = self.make_executor(
                tmp_dir,
                plans=((ALIGN0,), (PICK0,)),
                outcomes=((True, 1, None), (True, 1, self.set_goal)),
            )
            result = executor.run()

        self.assertEqual([call[0] for call in actions.calls], [ALIGN0, PICK0])
        self.assertEqual(
            result.planning_attempts[1].reason,
            "plan_exhausted_goal_unsatisfied",
        )
        self.assertEqual(result.replan_count, 1)
        self.assertTrue(result.plan_completed)

    def test_empty_plan_with_satisfied_goal_completes(self):
        with tempfile.TemporaryDirectory() as tmp_dir:
            executor, env, _, _, actions, _ = self.make_executor(
                tmp_dir, plans=((),)
            )
            original_reset = env.reset

            def reset(seed=None):
                original_reset(seed)
                env.goal_satisfied = True

            env.reset = reset
            result = executor.run(seed=3)

        self.assertEqual(env.reset_calls, [3])
        self.assertEqual(actions.calls, [])
        self.assertTrue(result.plan_completed)
        self.assertIsNone(result.failure_reason)

    def test_empty_plan_with_unsatisfied_goal_is_no_plan(self):
        with tempfile.TemporaryDirectory() as tmp_dir:
            executor, _, _, _, actions, planner = self.make_executor(
                tmp_dir, plans=((),)
            )
            result = executor.run()

        self.assertEqual(actions.calls, [])
        self.assertEqual(len(planner.calls), 1)
        self.assertFalse(result.plan_completed)
        self.assertEqual(result.failure_reason, "no_plan")
        self.assertFalse(result.canonical_full_task_success)

    def test_max_replans_prevents_invalid_precondition_loop(self):
        with tempfile.TemporaryDirectory() as tmp_dir:
            executor, env, _, _, actions, planner = self.make_executor(
                tmp_dir,
                plans=((PICK0,), (PICK0,), (PICK0,)),
                max_replans=2,
            )
            original_reset = env.reset

            def reset(seed=None):
                original_reset(seed)
                env.applicable[PICK0] = False

            env.reset = reset
            result = executor.run()

        self.assertEqual(actions.calls, [])
        self.assertEqual(len(planner.calls), 3)
        self.assertEqual(result.replan_count, 2)
        self.assertEqual(result.failure_reason, "max_replans_exceeded")

    def test_total_horizon_is_global_across_replans(self):
        with tempfile.TemporaryDirectory() as tmp_dir:
            executor, _, _, _, actions, planner = self.make_executor(
                tmp_dir,
                plans=((PICK0,), (MOVE0,)),
                outcomes=((False, 3, None), (False, 2, None)),
                primitive_horizons={"pick": 4, "move_align": 4},
                total_horizon=5,
            )
            result = executor.run()

        self.assertEqual(actions.calls, [(PICK0, 4), (MOVE0, 2)])
        self.assertEqual(len(planner.calls), 2)
        self.assertEqual(result.total_steps, 5)
        self.assertEqual(result.failure_reason, "total_episode_horizon_exhausted")

    def test_exactly_one_reset_across_multiple_replans(self):
        with tempfile.TemporaryDirectory() as tmp_dir:
            executor, env, _, _, _, _ = self.make_executor(
                tmp_dir,
                plans=((PICK0,), (MOVE0,), (PLACE0,)),
                outcomes=(
                    (False, 1, None),
                    (False, 1, None),
                    (True, 1, self.set_goal),
                ),
                max_replans=2,
            )
            result = executor.run(seed=9)

        self.assertEqual(env.reset_calls, [9])
        self.assertEqual(result.replan_count, 2)
        self.assertTrue(result.plan_completed)

    def test_same_action_executor_is_reused_across_all_plans(self):
        with tempfile.TemporaryDirectory() as tmp_dir:
            executor, _, _, _, actions, _ = self.make_executor(
                tmp_dir,
                plans=((PICK0,), (MOVE0,)),
                outcomes=((False, 1, None), (True, 1, self.set_goal)),
            )
            dependency_id = id(executor.action_executor)
            result = executor.run()

        self.assertEqual(id(executor.action_executor), dependency_id)
        self.assertIs(executor.action_executor, actions)
        self.assertEqual([call[0] for call in actions.calls], [PICK0, MOVE0])
        self.assertEqual(
            [record.planning_attempt_index for record in result.action_records],
            [0, 1],
        )

    def test_planner_exception_is_terminal(self):
        with tempfile.TemporaryDirectory() as tmp_dir:
            executor, env, _, _, actions, planner = self.make_executor(
                tmp_dir, plans=(RuntimeError("planner unavailable"),)
            )
            result = executor.run(seed=4)

        self.assertEqual(env.reset_calls, [4])
        self.assertEqual(len(planner.calls), 1)
        self.assertEqual(actions.calls, [])
        self.assertEqual(result.failure_reason, "planner_error")
        self.assertIn("planner unavailable", result.failure_detail)
        self.assertEqual(result.planning_attempts[0].reason, "initial")


if __name__ == "__main__":
    unittest.main()
