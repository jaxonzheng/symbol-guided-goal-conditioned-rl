import sys
import types
import unittest
from unittest import mock

import numpy as np

from pddl_modules.align_deployment import (
    ALIGN_CENTER_OFFSET,
    AlignActionExecutor,
    AlignGoalRenderer,
    ClutteredPickGoalRenderer,
    CURRICULUM_PLACE_Z_OFFSET,
    GenericActionExecutor,
    GoalRendererRegistry,
    MoveAlignGoalRenderer,
    PDDLGripperActionFilter,
    PickGoalRenderer,
    PlaceGoalRenderer,
    PlaceSequenceGoalRenderer,
    PostconditionMonitor,
    RuntimeAlignGoalRenderer,
    _default_ik_solver,
    build_block_curriculum_goal_renderer_registry,
)
from pddl_modules.pddl_descriptor_bridge import GroundAction


class FakeConfiguration:
    def __init__(self, q):
        self.q = np.asarray(q, dtype=np.float64).copy()


class FakeIK:
    def __init__(self, q):
        self.configuration = FakeConfiguration(q)

    def update_configuration(self, q):
        self.configuration.q = np.asarray(q, dtype=np.float64).copy()


class FixedErrorTask:
    def __init__(self, error):
        self.error = np.asarray(error, dtype=np.float64)

    def compute_error(self, configuration):
        del configuration
        return self.error.copy()


class FallbackIK(FakeIK):
    def __init__(self, q, error):
        super().__init__(q)
        self.ee_task = FixedErrorTask(error)


class FallbackModel:
    nv = 1
    jnt_limited = np.array([1], dtype=np.uint8)
    jnt_qposadr = np.array([0], dtype=np.int32)
    jnt_range = np.array([[-1.0, 1.0]], dtype=np.float64)

    @staticmethod
    def site(name):
        if name != "ee_site":
            raise KeyError(name)
        return types.SimpleNamespace(id=0)


class FallbackData:
    def __init__(self, qpos, ee_position):
        self.qpos = np.asarray(qpos, dtype=np.float64).copy()
        self.site_xpos = np.asarray([ee_position], dtype=np.float64)


class FallbackEnv:
    def __init__(self, configuration_qpos, task_error, ee_position):
        self.model = FallbackModel()
        self.data = FallbackData(np.zeros(21), ee_position)
        self.ik = FallbackIK(configuration_qpos, task_error)
        self.ee_position = np.asarray(ee_position, dtype=np.float64)

    def set_state(self, qpos, qvel):
        del qvel
        self.data.qpos = np.asarray(qpos, dtype=np.float64).copy()
        self.data.site_xpos[0] = self.ee_position


class FakeModel:
    nv = 2
    nq = 8
    jnt_qposadr = np.array([0] * 10 + [1])
    actuator_ctrlrange = np.array(
        [[-1.0, 1.0], [0.0, 1.0], [0.0, 1.0], [-0.02, 0.04]]
    )


class FakeData:
    def __init__(self):
        self.qpos = np.arange(8, dtype=np.float64)
        self.xpos = np.array([[0.0, 0.0, 0.0], [0.4, -0.5, 0.76]])
        self.integration_state = np.array([3.0, 4.0, 5.0])


class FakeRenderEnv:
    objects = [0, 1]
    camera_name = "left_front_view"

    def __init__(self):
        self.model = FakeModel()
        self.data = FakeData()
        self._ctrl_target = np.array([0.1, 0.2, 0.3, 0.04])
        self.ik = FakeIK(self.data.qpos)

    def _set_gripper_qpos(self, qpos, value):
        qpos[3] = value

    def set_state(self, qpos, qvel):
        self.data.qpos = np.asarray(qpos, dtype=np.float64).copy()
        self.data.integration_state[:] = 99.0


def fake_mujoco_module():
    module = types.SimpleNamespace()
    module.mjtState = types.SimpleNamespace(mjSTATE_INTEGRATION=7)
    module.mjtObj = types.SimpleNamespace(mjOBJ_JOINT=1, mjOBJ_BODY=2)
    module.mj_stateSize = lambda model, spec: 11

    def get_state(model, data, output, spec):
        output[:8] = data.qpos
        output[8:] = data.integration_state

    def set_state(model, data, state, spec):
        data.qpos = state[:8].copy()
        data.integration_state[:] = state[8:]

    def name_to_id(model, object_type, name):
        if object_type == module.mjtObj.mjOBJ_JOINT and name == "object1:joint":
            return 10
        if object_type == module.mjtObj.mjOBJ_BODY and name == "object1":
            return 1
        return -1

    module.mj_getState = get_state
    module.mj_setState = set_state
    module.mj_name2id = name_to_id
    module.mj_forward = lambda model, data: None
    return module


class MidpointRNG:
    def uniform(self, low, high, size=None):
        midpoint = (np.asarray(low) + np.asarray(high)) / 2.0
        if size is None:
            return float(midpoint)
        return np.full(size, midpoint, dtype=np.float64)


class BlockModel:
    nq = 42
    nv = 36
    actuator_ctrlrange = np.array(
        [[-1.0, 1.0], [0.0, 1.0], [0.0, 1.0], [-0.02, 0.04]]
    )
    jnt_qposadr = np.array([21, 28, 35])


class BlockData:
    def __init__(self):
        self.qpos = np.zeros(42, dtype=np.float64)
        self.qpos[21:28] = [-0.20, -0.50, 0.76, 1.0, 0.0, 0.0, 0.0]
        self.qpos[28:35] = [0.12, -0.48, 0.76, 1.0, 0.0, 0.0, 0.0]
        self.qpos[35:42] = [0.31, -0.57, 0.74, 1.0, 0.0, 0.0, 0.0]
        self.xpos = np.array(
            [self.qpos[21:24], self.qpos[28:31], self.qpos[35:38]],
            dtype=np.float64,
        )
        self.integration_state = np.array([7.0, 8.0, 9.0])
        self.eq_active = np.array([0, 1], dtype=np.uint8)


class BlockRenderEnv:
    objects = [0, 1]
    camera_name = "left_front_view"

    def __init__(self):
        self.model = BlockModel()
        self.data = BlockData()
        self._ctrl_target = np.array([0.1, 0.2, 0.3, 0.04])
        self.ik = FakeIK(self.data.qpos)
        self._move_align_object_attached = False
        self._attached_obj_id = None

    def _set_gripper_qpos(self, qpos, value):
        qpos[3] = value

    def set_state(self, qpos, qvel):
        self.data.qpos = np.asarray(qpos, dtype=np.float64).copy()
        self.data.integration_state[:] = 99.0


class CapturingObservationRenderer:
    def __init__(self, env):
        self.env = env
        self.rendered = []

    def render_current(self):
        self.rendered.append(
            {
                "qpos": self.env.data.qpos.copy(),
                "xpos": self.env.data.xpos.copy(),
                "attached": self.env._move_align_object_attached,
                "attached_id": self.env._attached_obj_id,
            }
        )
        image = np.zeros(3 * 48 * 48, dtype=np.float32)
        image[:3] = self.env.data.qpos[28:31]
        return image


def fake_block_mujoco_module():
    module = types.SimpleNamespace()
    module.mjtState = types.SimpleNamespace(mjSTATE_INTEGRATION=7)
    module.mjtObj = types.SimpleNamespace(mjOBJ_JOINT=1, mjOBJ_BODY=2)
    module.mj_stateSize = lambda model, spec: model.nq + 3

    joint_ids = {
        "object0:joint": 0,
        "object1:joint": 1,
        "container0:joint": 2,
    }
    body_ids = {"object0": 0, "object1": 1, "container0": 2}

    def get_state(model, data, output, spec):
        output[: model.nq] = data.qpos
        output[model.nq :] = data.integration_state

    def set_state(model, data, state, spec):
        data.qpos = state[: model.nq].copy()
        data.integration_state[:] = state[model.nq :]

    def name_to_id(model, object_type, name):
        if object_type == module.mjtObj.mjOBJ_JOINT:
            return joint_ids.get(name, -1)
        if object_type == module.mjtObj.mjOBJ_BODY:
            return body_ids.get(name, -1)
        return -1

    def forward(model, data):
        data.xpos[0] = data.qpos[21:24]
        data.xpos[1] = data.qpos[28:31]
        data.xpos[2] = data.qpos[35:38]

    module.mj_getState = get_state
    module.mj_setState = set_state
    module.mj_name2id = name_to_id
    module.mj_forward = forward
    return module


class FakePolicy:
    def __init__(self):
        self.calls = 0

    def action(self, current, goal):
        self.calls += 1
        return np.array([0.1, -0.2, 0.3, -0.8], dtype=np.float32)


class FakeGoalRenderer:
    def __init__(self):
        self.goal_objects = []

    def render_goal(self, object_name):
        self.goal_objects.append(object_name)
        return np.zeros(6, dtype=np.float32)

    def render_current(self):
        return np.ones(6, dtype=np.float32)


class FakeExecutionEnv:
    objects = [0, 1]

    def __init__(self):
        self.target_obj_id = 0
        self.controls = []

    def step(self, action):
        self.controls.append(np.asarray(action).copy())

    def _curriculum_gripper_alignment_details(self, object_id):
        return {"success": len(self.controls) >= 2, "object_id": object_id}


class FakeEvaluator:
    object_id = staticmethod(lambda name: int(name.replace("object", "")))

    def __init__(self, env):
        self.env = env
        self.queries = []

    def evaluate_positive(self, predicate, args):
        self.queries.append((predicate, args))
        return len(self.env.controls) >= 2

    def evaluate_literal(self, literal):
        value = self.evaluate_positive(literal.predicate, literal.args)
        return not value if literal.negated else value


class FakeRegisteredAlignGoalRenderer:
    action_name = "align"

    def __init__(self):
        self.actions = []

    def render(self, action):
        self.actions.append(action)
        return np.zeros(6, dtype=np.float32)


class FakeRegisteredPickGoalRenderer(FakeRegisteredAlignGoalRenderer):
    action_name = "cluttered_pick"


class FakeObservationRenderer:
    def render_current(self):
        return np.ones(6, dtype=np.float32)


class MappingEvaluator:
    def __init__(self, values):
        self.values = values
        self.seen = []

    def evaluate_literal(self, literal):
        self.seen.append(literal)
        value = self.values[(literal.predicate, literal.args)]
        return not value if literal.negated else value


class AlignDeploymentTest(unittest.TestCase):
    def test_deployment_ik_accepts_position_converged_orientation_rejection(self):
        configuration = np.zeros(21, dtype=np.float64)
        configuration[0] = 0.5
        env = FallbackEnv(
            configuration,
            task_error=[0.006, 0.0, 0.0, 0.002, 0.0, 0.0],
            ee_position=[0.006, 0.0, 0.0],
        )
        calls = []

        def failed_ik(*args, **kwargs):
            del args
            calls.append(kwargs["dt"])
            return None

        fake_mujoco = types.SimpleNamespace(mj_forward=lambda model, data: None)
        with mock.patch(
            "pddl_scripts.trajectory_motion_planner.ik_solve", failed_ik
        ), mock.patch.dict(sys.modules, {"mujoco": fake_mujoco}), mock.patch(
            "builtins.print"
        ) as print_mock:
            solution = _default_ik_solver(env, np.zeros(3), np.zeros(21))

        self.assertEqual(calls, [0.001, 0.01])
        self.assertIsNotNone(solution)
        self.assertEqual(solution[0], 0.5)
        self.assertTrue(
            any("fallback_used=true" in str(call) for call in print_mock.call_args_list)
        )

    def test_deployment_ik_rejects_invalid_position_and_joint_limit(self):
        fake_mujoco = types.SimpleNamespace(mj_forward=lambda model, data: None)
        cases = (
            (0.5, [0.008, 0.0, 0.0], "position_tolerance_exceeded"),
            (1.1, [0.001, 0.0, 0.0], "joint_limit_violations"),
        )
        for base_qpos, ee_position, expected_reason in cases:
            with self.subTest(expected_reason=expected_reason):
                configuration = np.zeros(21, dtype=np.float64)
                configuration[0] = base_qpos
                env = FallbackEnv(
                    configuration,
                    task_error=[*ee_position, 0.002, 0.0, 0.0],
                    ee_position=ee_position,
                )
                with mock.patch(
                    "pddl_scripts.trajectory_motion_planner.ik_solve",
                    return_value=None,
                ), mock.patch.dict(
                    sys.modules, {"mujoco": fake_mujoco}
                ), mock.patch("builtins.print") as print_mock:
                    solution = _default_ik_solver(
                        env, np.zeros(3), np.zeros(21)
                    )

                self.assertIsNone(solution)
                self.assertTrue(
                    any(
                        expected_reason in str(call)
                        for call in print_mock.call_args_list
                    )
                )

    def test_physical_attachment_first_hit_is_recorded_separately(self):
        env = FakeExecutionEnv()
        env._move_align_object_attached = False
        env._attached_obj_id = None
        original_step = env.step

        def step(action):
            original_step(action)
            if len(env.controls) == 1:
                env._move_align_object_attached = True
                env._attached_obj_id = 0

        class PickEvaluator(FakeEvaluator):
            def evaluate_positive(self, predicate, args):
                self.queries.append((predicate, args))
                if predicate == "holding":
                    return len(self.env.controls) >= 2
                return False

        env.step = step
        executor = GenericActionExecutor(
            env=env,
            goal_renderers=GoalRendererRegistry(
                [FakeRegisteredPickGoalRenderer()]
            ),
            policy_runner=FakePolicy(),
            postcondition_monitor=PostconditionMonitor(
                PickEvaluator(env),
                domain_file="pddl_file/curriculum_training_domain.pddl",
            ),
            observation_renderer=FakeObservationRenderer(),
        )

        result = executor.execute(
            GroundAction("cluttered_pick", ("object0",)), max_steps=3
        )

        self.assertTrue(result.success)
        self.assertEqual(result.steps, 2)
        self.assertTrue(result.physical_diagnostics.attachment_observed)
        self.assertEqual(result.physical_diagnostics.attachment_first_step, 1)

    def test_generic_architecture_derives_align_hold_open_from_pddl(self):
        for object_name in ("object0", "object1"):
            with self.subTest(object_name=object_name):
                env = FakeExecutionEnv()
                policy = FakePolicy()
                renderer = FakeRegisteredAlignGoalRenderer()
                evaluator = FakeEvaluator(env)
                executor = GenericActionExecutor(
                    env=env,
                    goal_renderers=GoalRendererRegistry([renderer]),
                    policy_runner=policy,
                    postcondition_monitor=PostconditionMonitor(evaluator),
                    observation_renderer=FakeObservationRenderer(),
                )

                action = GroundAction("align", (object_name,))
                result = executor.execute(action, max_steps=5)

                self.assertTrue(result.success)
                self.assertEqual(result.steps, 2)
                self.assertEqual(renderer.actions, [action])
                self.assertEqual(policy.calls, 2)
                self.assertTrue(all(control.shape == (4,) for control in env.controls))
                # Closing is blocked with hold (0), not replaced by open (+1).
                np.testing.assert_allclose(
                    [control[3] for control in env.controls], [0.0, 0.0]
                )
                self.assertEqual(result.gripper_constraint.mode, "hold_open")
                self.assertEqual(result.gripper_constraint.blocked_commands, 2)
                self.assertEqual(
                    [str(check.literal) for check in result.effect_checks],
                    [f"(gripper-aligned {object_name})"],
                )

    def test_generic_executor_routes_actions_to_primitive_policy(self):
        env = FakeExecutionEnv()
        shared_policy = FakePolicy()
        align_policy = FakePolicy()
        executor = GenericActionExecutor(
            env=env,
            goal_renderers=GoalRendererRegistry(
                [FakeRegisteredAlignGoalRenderer()]
            ),
            policy_runner=shared_policy,
            policy_runners={"align": align_policy},
            postcondition_monitor=PostconditionMonitor(FakeEvaluator(env)),
            observation_renderer=FakeObservationRenderer(),
        )

        result = executor.execute(GroundAction("align", ("object0",)), 5)

        self.assertTrue(result.success)
        self.assertEqual(align_policy.calls, 2)
        self.assertEqual(shared_policy.calls, 0)

    def test_gripper_modes_are_derived_from_pddl_state_transitions(self):
        monitor = PostconditionMonitor(MappingEvaluator({}))
        expected = {
            GroundAction("align", ("object0",)): "hold_open",
            GroundAction("pick", ("object0",)): "close_once",
            GroundAction("move_align", ("object0", "container0")): "hold_closed",
            GroundAction("place", ("object0", "container0")): "open_once",
        }

        for action, mode in expected.items():
            with self.subTest(action=action):
                action_filter = PDDLGripperActionFilter.from_action(
                    action, monitor
                )
                self.assertEqual(action_filter.mode, mode)

    def test_pick_filter_blocks_only_opening_after_policy_closes(self):
        action_filter = PDDLGripperActionFilter("close_once")
        raw = [0.7, -0.4, 0.8, -0.2]
        filtered = [
            action_filter.apply(np.array([0.0, 0.0, 0.0, value]), step)[3]
            for step, value in enumerate(raw, start=1)
        ]

        np.testing.assert_allclose(filtered, [0.7, -0.4, 0.0, -0.2])
        summary = action_filter.summary()
        self.assertTrue(summary.transition_committed)
        self.assertEqual(summary.transition_step, 2)
        self.assertEqual(summary.blocked_commands, 1)

    def test_place_filter_blocks_only_closing_after_policy_opens(self):
        action_filter = PDDLGripperActionFilter("open_once")
        raw = [-0.6, 0.3, -0.9, 0.4]
        filtered = [
            action_filter.apply(np.array([0.0, 0.0, 0.0, value]), step)[3]
            for step, value in enumerate(raw, start=1)
        ]

        np.testing.assert_allclose(filtered, [-0.6, 0.3, 0.0, 0.4])
        summary = action_filter.summary()
        self.assertTrue(summary.transition_committed)
        self.assertEqual(summary.transition_step, 2)
        self.assertEqual(summary.blocked_commands, 1)

    def test_gripper_constraints_can_be_disabled_for_ab_evaluation(self):
        env = FakeExecutionEnv()
        executor = GenericActionExecutor(
            env=env,
            goal_renderers=GoalRendererRegistry(
                [FakeRegisteredAlignGoalRenderer()]
            ),
            policy_runner=FakePolicy(),
            postcondition_monitor=PostconditionMonitor(FakeEvaluator(env)),
            observation_renderer=FakeObservationRenderer(),
            constrain_gripper=False,
        )

        result = executor.execute(GroundAction("align", ("object0",)), 5)

        np.testing.assert_allclose(
            [control[3] for control in env.controls], [-0.8, -0.8]
        )
        self.assertEqual(result.gripper_constraint.mode, "disabled")
        self.assertEqual(result.gripper_constraint.blocked_commands, 0)

    def test_monitor_grounds_positive_and_negative_effects_from_domain(self):
        values = {
            ("holding", ("object1",)): True,
            ("handempty", ()): False,
            ("on-table", ("object1",)): False,
            ("gripper-aligned", ("object1",)): False,
        }
        evaluator = MappingEvaluator(values)
        monitor = PostconditionMonitor(evaluator)
        action = GroundAction("pick", ("object1",))

        checks = monitor.evaluate(action)

        self.assertTrue(all(check.value for check in checks))
        self.assertEqual(
            [str(check.literal) for check in checks],
            [
                "(holding object1)",
                "(not (handempty))",
                "(not (on-table object1))",
                "(not (gripper-aligned object1))",
            ],
        )
        self.assertEqual(tuple(evaluator.seen), monitor.grounded_effects(action))

    def test_monitor_grounds_positive_and_negative_preconditions_from_domain(self):
        values = {
            ("on-table", ("object1",)): True,
            ("handempty", ()): True,
            ("gripper-aligned", ("object1",)): False,
        }
        evaluator = MappingEvaluator(values)
        monitor = PostconditionMonitor(evaluator)
        action = GroundAction("align", ("object1",))

        checks = monitor.evaluate_preconditions(action)

        self.assertTrue(monitor.preconditions_satisfied(action))
        self.assertTrue(all(check.value for check in checks))
        self.assertEqual(
            [str(check.literal) for check in checks],
            [
                "(on-table object1)",
                "(handempty)",
                "(not (gripper-aligned object1))",
            ],
        )

    def test_registry_rejects_unimplemented_goal_renderers(self):
        registry = GoalRendererRegistry([FakeRegisteredAlignGoalRenderer()])
        with self.assertRaisesRegex(NotImplementedError, "No runtime goal renderer"):
            registry.render(GroundAction("pick", ("object0",)))

    def test_object1_goal_uses_center_target_and_restores_live_state(self):
        env = FakeRenderEnv()
        original_qpos = env.data.qpos.copy()
        original_state = env.data.integration_state.copy()
        original_ctrl = env._ctrl_target.copy()
        original_ik = env.ik.configuration.q.copy()
        seen = {}

        def ik_solver(fake_env, target, initial_qpos):
            seen["target"] = np.asarray(target).copy()
            seen["initial_qpos"] = np.asarray(initial_qpos).copy()
            fake_env.data.integration_state[:] = -1.0
            fake_env._ctrl_target[:] = -2.0
            fake_env.ik.configuration.q[:] = -3.0
            result = initial_qpos.copy()
            result[0] = 123.0
            return result

        image = np.full((4, 4, 3), 128, dtype=np.uint8)
        renderer = RuntimeAlignGoalRenderer(
            env, ik_solver=ik_solver, rgb_renderer=lambda: image
        )
        with mock.patch.dict(sys.modules, {"mujoco": fake_mujoco_module()}):
            goal = renderer.render_goal("object1")

        np.testing.assert_allclose(
            seen["target"], env.data.xpos[1] + ALIGN_CENTER_OFFSET
        )
        self.assertEqual(seen["initial_qpos"][3], 0.04)
        self.assertEqual(goal.shape, (3 * 48 * 48,))
        np.testing.assert_allclose(env.data.qpos, original_qpos)
        np.testing.assert_allclose(env.data.integration_state, original_state)
        np.testing.assert_allclose(env._ctrl_target, original_ctrl)
        np.testing.assert_allclose(env.ik.configuration.q, original_ik)

    def _assert_block_env_restored(self, env, original):
        np.testing.assert_allclose(env.data.qpos, original["qpos"])
        np.testing.assert_allclose(env.data.xpos, original["xpos"])
        np.testing.assert_allclose(env.data.integration_state, original["integration"])
        np.testing.assert_allclose(env.data.eq_active, original["eq_active"])
        np.testing.assert_allclose(env._ctrl_target, original["ctrl"])
        np.testing.assert_allclose(env.ik.configuration.q, original["ik"])
        self.assertEqual(env._move_align_object_attached, original["attached"])
        self.assertEqual(env._attached_obj_id, original["attached_id"])

    def _block_original_state(self, env):
        return {
            "qpos": env.data.qpos.copy(),
            "xpos": env.data.xpos.copy(),
            "integration": env.data.integration_state.copy(),
            "eq_active": env.data.eq_active.copy(),
            "ctrl": env._ctrl_target.copy(),
            "ik": env.ik.configuration.q.copy(),
            "attached": env._move_align_object_attached,
            "attached_id": env._attached_obj_id,
        }

    def test_pick_goal_uses_live_object_xy_and_restores_complete_state(self):
        env = BlockRenderEnv()
        observation = CapturingObservationRenderer(env)
        original = self._block_original_state(env)
        seen = {}

        def ik_solver(fake_env, target, initial_qpos):
            seen["target"] = np.asarray(target).copy()
            return np.asarray(initial_qpos).copy()

        renderer = PickGoalRenderer(
            env, observation, ik_solver=ik_solver, rng=MidpointRNG()
        )
        with mock.patch.dict(sys.modules, {"mujoco": fake_block_mujoco_module()}):
            image = renderer.render(GroundAction("pick", ("object1",)))

        rendered = observation.rendered[-1]
        np.testing.assert_allclose(rendered["qpos"][28:31], [0.12, -0.48, 0.90])
        np.testing.assert_allclose(rendered["qpos"][21:28], original["qpos"][21:28])
        np.testing.assert_allclose(rendered["qpos"][35:42], original["qpos"][35:42])
        np.testing.assert_allclose(seen["target"], [0.12, -0.48, 0.90])
        self.assertEqual(rendered["qpos"][3], -0.02)
        self.assertTrue(rendered["attached"])
        self.assertEqual(rendered["attached_id"], 1)
        self.assertEqual(image.shape, (3 * 48 * 48,))
        np.testing.assert_allclose(image[:3], [0.12, -0.48, 0.90])
        self._assert_block_env_restored(env, original)

    def test_cluttered_pick_goal_matches_pick_goal_semantics(self):
        env = BlockRenderEnv()
        observation = CapturingObservationRenderer(env)
        original = self._block_original_state(env)

        renderer = ClutteredPickGoalRenderer(
            env,
            observation,
            ik_solver=lambda fake_env, target, qpos: qpos,
            rng=MidpointRNG(),
        )
        with mock.patch.dict(sys.modules, {"mujoco": fake_block_mujoco_module()}):
            renderer.render(GroundAction("cluttered_pick", ("object1",)))

        rendered = observation.rendered[-1]
        np.testing.assert_allclose(rendered["qpos"][28:31], [0.12, -0.48, 0.90])
        self.assertEqual(rendered["qpos"][3], -0.02)
        self.assertEqual(rendered["attached_id"], 1)
        self._assert_block_env_restored(env, original)

    def test_move_align_goal_uses_live_container_pose_and_restores_complete_state(self):
        env = BlockRenderEnv()
        observation = CapturingObservationRenderer(env)
        original = self._block_original_state(env)
        seen = {}

        def ik_solver(fake_env, target, initial_qpos):
            seen["target"] = np.asarray(target).copy()
            return np.asarray(initial_qpos).copy()

        renderer = MoveAlignGoalRenderer(
            env, observation, ik_solver=ik_solver, rng=MidpointRNG()
        )
        with mock.patch.dict(sys.modules, {"mujoco": fake_block_mujoco_module()}):
            image = renderer.render(
                GroundAction("move_align", ("object1", "container0"))
            )

        rendered = observation.rendered[-1]
        np.testing.assert_allclose(rendered["qpos"][28:31], [0.31, -0.57, 0.90])
        np.testing.assert_allclose(rendered["qpos"][21:28], original["qpos"][21:28])
        np.testing.assert_allclose(rendered["qpos"][35:42], original["qpos"][35:42])
        np.testing.assert_allclose(seen["target"], [0.31, -0.57, 0.90])
        self.assertEqual(rendered["qpos"][3], -0.02)
        self.assertTrue(rendered["attached"])
        self.assertEqual(rendered["attached_id"], 1)
        np.testing.assert_allclose(image[:3], [0.31, -0.57, 0.90])
        self._assert_block_env_restored(env, original)

    def test_place_goal_uses_live_aligned_xy_container_z_and_restores_state(self):
        env = BlockRenderEnv()
        env.data.qpos[28:31] = [0.34, -0.56, 0.90]
        env.data.xpos[1] = env.data.qpos[28:31]
        env._move_align_object_attached = True
        env._attached_obj_id = 1
        observation = CapturingObservationRenderer(env)
        original = self._block_original_state(env)
        seen = {}

        def ik_solver(fake_env, target, initial_qpos):
            seen["target"] = np.asarray(target).copy()
            return np.asarray(initial_qpos).copy()

        renderer = PlaceGoalRenderer(
            env, observation, ik_solver=ik_solver, rng=MidpointRNG()
        )
        with mock.patch.dict(sys.modules, {"mujoco": fake_block_mujoco_module()}):
            image = renderer.render(
                GroundAction("place", ("object1", "container0"))
            )

        rendered = observation.rendered[-1]
        expected_z = 0.74 + CURRICULUM_PLACE_Z_OFFSET
        np.testing.assert_allclose(
            rendered["qpos"][28:31], [0.34, -0.56, expected_z]
        )
        np.testing.assert_allclose(rendered["qpos"][21:28], original["qpos"][21:28])
        np.testing.assert_allclose(rendered["qpos"][35:42], original["qpos"][35:42])
        np.testing.assert_allclose(seen["target"], [0.34, -0.56, expected_z + 0.01])
        self.assertEqual(rendered["qpos"][3], 0.04)
        self.assertFalse(rendered["attached"])
        self.assertIsNone(rendered["attached_id"])
        np.testing.assert_allclose(image[:3], [0.34, -0.56, expected_z])
        self._assert_block_env_restored(env, original)

    def test_place_sequence_goal_transports_to_live_container_and_releases(self):
        env = BlockRenderEnv()
        observation = CapturingObservationRenderer(env)
        original = self._block_original_state(env)
        seen = {}

        def ik_solver(fake_env, target, initial_qpos):
            seen["target"] = np.asarray(target).copy()
            return np.asarray(initial_qpos).copy()

        renderer = PlaceSequenceGoalRenderer(
            env, observation, ik_solver=ik_solver, rng=MidpointRNG()
        )
        with mock.patch.dict(sys.modules, {"mujoco": fake_block_mujoco_module()}):
            renderer.render(
                GroundAction("place_sequence", ("object1", "container0"))
            )

        rendered = observation.rendered[-1]
        expected_z = 0.74 + CURRICULUM_PLACE_Z_OFFSET
        np.testing.assert_allclose(
            rendered["qpos"][28:31], [0.31, -0.57, expected_z]
        )
        np.testing.assert_allclose(seen["target"], [0.31, -0.57, expected_z + 0.01])
        self.assertEqual(rendered["qpos"][3], 0.04)
        self.assertFalse(rendered["attached"])
        self.assertIsNone(rendered["attached_id"])
        self._assert_block_env_restored(env, original)

    def test_block_curriculum_registry_contains_primitive_and_macro_renderers(self):
        env = BlockRenderEnv()
        observation = CapturingObservationRenderer(env)
        registry = build_block_curriculum_goal_renderer_registry(
            env,
            observation_renderer=observation,
            ik_solver=lambda fake_env, target, qpos: qpos,
            rng=MidpointRNG(),
        )
        self.assertIsInstance(
            registry.renderer_for(GroundAction("align", ("object0",))),
            AlignGoalRenderer,
        )
        self.assertIsInstance(
            registry.renderer_for(GroundAction("pick", ("object0",))),
            PickGoalRenderer,
        )
        self.assertIsInstance(
            registry.renderer_for(GroundAction("cluttered_pick", ("object0",))),
            ClutteredPickGoalRenderer,
        )
        self.assertIsInstance(
            registry.renderer_for(
                GroundAction("move_align", ("object0", "container0"))
            ),
            MoveAlignGoalRenderer,
        )
        self.assertIsInstance(
            registry.renderer_for(GroundAction("place", ("object0", "container0"))),
            PlaceGoalRenderer,
        )
        self.assertIsInstance(
            registry.renderer_for(
                GroundAction("place_sequence", ("object0", "container0"))
            ),
            PlaceSequenceGoalRenderer,
        )

    def test_identical_seed_and_action_produce_identical_goal_state(self):
        action = GroundAction("place_sequence", ("object1", "container0"))
        rendered_states = []

        with mock.patch.dict(sys.modules, {"mujoco": fake_block_mujoco_module()}):
            for _ in range(2):
                env = BlockRenderEnv()
                observation = CapturingObservationRenderer(env)
                renderer = PlaceSequenceGoalRenderer(
                    env,
                    observation,
                    ik_solver=lambda fake_env, target, qpos: qpos,
                    rng=np.random.RandomState(17),
                )
                renderer.render(action)
                rendered_states.append(observation.rendered[-1])

        np.testing.assert_array_equal(
            rendered_states[0]["qpos"], rendered_states[1]["qpos"]
        )
        self.assertEqual(
            rendered_states[0]["attached_id"], rendered_states[1]["attached_id"]
        )

    def test_shared_goal_specification_matches_rendered_pick_and_place_states(self):
        with mock.patch.dict(sys.modules, {"mujoco": fake_block_mujoco_module()}):
            env = BlockRenderEnv()
            observation = CapturingObservationRenderer(env)
            registry = build_block_curriculum_goal_renderer_registry(
                env,
                observation_renderer=observation,
                ik_solver=lambda fake_env, target, qpos: qpos,
                rng=MidpointRNG(),
            )
            pick = registry.build(
                GroundAction("cluttered_pick", ("object1",))
            )
            place = registry.build(
                GroundAction("place_sequence", ("object1", "container0"))
            )

        self.assertEqual(pick.qpos.shape, (42,))
        self.assertEqual(pick.attached_object_ids, (1,))
        self.assertEqual(place.attached_object_ids, ())
        np.testing.assert_array_equal(pick.qpos[31:35], [1.0, 0.0, 0.0, 0.0])
        np.testing.assert_array_equal(place.qpos[31:35], [1.0, 0.0, 0.0, 0.0])
        np.testing.assert_array_equal(pick.qpos[35:42], place.qpos[35:42])
        self.assertEqual(pick.qpos[3], -0.02)
        self.assertEqual(place.qpos[3], 0.04)

    def test_executor_targets_object1_holds_open_and_stops_on_postcondition(self):
        env = FakeExecutionEnv()
        policy = FakePolicy()
        goal_renderer = FakeGoalRenderer()
        evaluator = FakeEvaluator(env)
        executor = AlignActionExecutor(env, policy, goal_renderer, evaluator)

        action = GroundAction("align", ("object1",))
        result = executor.execute(action, max_steps=5)

        self.assertTrue(result.success)
        self.assertEqual(result.steps, 2)
        self.assertEqual(env.target_obj_id, 1)
        self.assertEqual(goal_renderer.goal_objects, ["object1"])
        self.assertEqual(policy.calls, 2)
        self.assertEqual(len(env.controls), 2)
        self.assertTrue(all(control.shape == (4,) for control in env.controls))
        self.assertTrue(all(control[3] == 0.0 for control in env.controls))
        self.assertTrue(
            all(query == ("gripper-aligned", ("object1",)) for query in evaluator.queries)
        )

    def test_executor_rejects_non_align_actions(self):
        env = FakeExecutionEnv()
        executor = AlignActionExecutor(
            env, FakePolicy(), FakeGoalRenderer(), FakeEvaluator(env)
        )
        with self.assertRaisesRegex(ValueError, "accepts only"):
            executor.execute(GroundAction("pick", ("object0",)), max_steps=5)


if __name__ == "__main__":
    unittest.main()
