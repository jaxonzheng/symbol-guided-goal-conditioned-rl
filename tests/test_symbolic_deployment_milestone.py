import tempfile
import unittest
from unittest import mock
from pathlib import Path

import numpy as np

from pddl_modules.lama_planner import parse_plan_file, run_lama_planner
from pddl_modules.pddl_descriptor_bridge import GroundLiteral
from pddl_modules.pddl_predicate_evaluator import MuJoCoPredicateEvaluator
from pddl_modules.pddl_state_manager import PDDLStateManager
from pddl_modules.runtime_problem import RuntimePDDLProblemBuilder


class FakeEnv:
    TABLE_OBJECT_X_HALF = 0.24
    TABLE_OBJECT_Y_HALF = 0.07
    TABLE_OBJECT_Z = 0.76
    PLACE_RELEASE_OBJECT_Z_TOLERANCE = 0.02
    PICK_GRASP_HEIGHT_THRESHOLD = 0.79
    objects = [0, 1]

    def __init__(self):
        self.positions = {
            0: np.array([0.0, -0.55, 0.76]),
            1: np.array([0.15, -0.45, 0.76]),
        }
        self._attached_obj_id = None
        self.grasp_flags = {0: 0.0, 1: 0.0}
        self.open = True
        self.aligned_ids = {0}
        self.table_contacts = {0: True, 1: True}
        self.status = {
            (0, 0): {
                "inside_xy": False,
                "placed_height": True,
                "held_height": False,
            },
            (1, 0): {
                "inside_xy": True,
                "placed_height": True,
                "held_height": False,
            },
        }

    def get_body_com(self, name):
        return self.positions[int(name.replace("object", ""))]

    def _get_grasp_flag(self, obj_id):
        return self.grasp_flags[obj_id]

    def _object_is_held(self, obj_id):
        attached = self._attached_obj_id == obj_id
        contacted = self.grasp_flags[obj_id] > 0.5
        return bool(
            (attached or contacted)
            and self.positions[obj_id][2] >= self.PICK_GRASP_HEIGHT_THRESHOLD
        )

    def _object_container_status(self, obj_id, container_id):
        return self.status[(obj_id, container_id)]

    def _curriculum_gripper_alignment_details(self, obj_id):
        return {"success": obj_id in self.aligned_ids}

    def _curriculum_gripper_is_open(self):
        return self.open

    def _object_table_support_status(self, obj_id):
        position = self.positions[obj_id]
        inside_footprint = bool(
            abs(float(position[0])) <= 0.40
            and abs(float(position[1]) + 0.55) <= 0.15
        )
        table_contact = bool(self.table_contacts[obj_id])
        return {
            "inside_footprint": inside_footprint,
            "table_contact": table_contact,
            "near_support_surface": False,
            "supported": table_contact,
        }


def make_manager(evaluator):
    return PDDLStateManager(
        table_x_min=-0.24,
        table_x_max=0.24,
        table_y_min=-0.62,
        table_y_max=-0.48,
        table_z_min=0.76,
        table_z_threshold=0.76,
        predicate_evaluator=evaluator,
        container_ids=(0,),
    )


class SymbolicDeploymentMilestoneTest(unittest.TestCase):
    def test_on_table_uses_physical_support_outside_reset_sampling_band(self):
        env = FakeEnv()
        env.positions[0] = np.array([0.0969, -0.4609, 0.7410])
        evaluator = MuJoCoPredicateEvaluator(env, env.objects, (0,))

        self.assertTrue(
            evaluator.evaluate_positive("on-table", ("object0",))
        )

    def test_on_table_rejects_unsupported_or_off_table_objects(self):
        cases = (
            (np.array([0.0, -0.55, 0.76]), False),
            (np.array([0.0, -0.30, 0.76]), True),
        )
        for position, contact in cases:
            with self.subTest(position=position.tolist(), contact=contact):
                env = FakeEnv()
                env.positions[0] = position
                env.table_contacts[0] = contact
                evaluator = MuJoCoPredicateEvaluator(env, env.objects, (0,))

                self.assertFalse(
                    evaluator.evaluate_positive("on-table", ("object0",))
                )

    def test_all_six_predicates_and_live_extraction(self):
        env = FakeEnv()
        evaluator = MuJoCoPredicateEvaluator(env, env.objects, (0,))
        manager = make_manager(evaluator)

        state = manager.extract_state_from_mujoco(
            None, None, object_ids=[0, 1], container_ids=(0,)
        )

        self.assertEqual(state.on_table, {0})
        self.assertEqual(state.aligned, {0})
        self.assertEqual(state.holding, set())
        self.assertTrue(state.handempty)
        self.assertEqual(state.container_aligned, set())
        self.assertEqual(state.in_container, {(1, 0)})

        init_text = manager.state_to_pddl_init_string(state)
        self.assertIn("(gripper-aligned object0)", init_text)
        self.assertIn("(in object1 container0)", init_text)
        self.assertNotIn("(on-table object1)", init_text)

    def test_attachment_is_authoritative_for_holding_and_handempty(self):
        env = FakeEnv()
        env.positions[0][2] = 0.90
        env._attached_obj_id = 0
        env.open = False
        env.status[(0, 0)] = {
            "inside_xy": True,
            "placed_height": False,
            "held_height": True,
        }
        evaluator = MuJoCoPredicateEvaluator(env, env.objects, (0,))
        manager = make_manager(evaluator)

        state = manager.extract_state_from_mujoco(
            None, None, object_ids=[0, 1], container_ids=(0,)
        )

        self.assertEqual(state.holding, {0})
        self.assertFalse(state.handempty)
        self.assertEqual(state.container_aligned, {(0, 0)})

    def test_closed_empty_gripper_remains_handempty_for_replanning(self):
        env = FakeEnv()
        env.open = False
        evaluator = MuJoCoPredicateEvaluator(env, env.objects, (0,))
        manager = make_manager(evaluator)

        state = manager.extract_state_from_mujoco(
            None, None, object_ids=[0, 1], container_ids=(0,)
        )
        text = RuntimePDDLProblemBuilder().build(
            manager,
            state,
            (0, 1),
            (0,),
            (GroundLiteral("in", ("object0", "container0")),),
        )
        init_section = text.split("  (:goal", maxsplit=1)[0]

        self.assertEqual(state.holding, set())
        self.assertTrue(state.handempty)
        self.assertIn("(handempty)", init_section)

    def test_runtime_problem_keeps_live_init_and_goal_separate(self):
        env = FakeEnv()
        evaluator = MuJoCoPredicateEvaluator(env, env.objects, (0,))
        manager = make_manager(evaluator)
        state = manager.extract_state_from_mujoco(
            None, None, object_ids=[0, 1], container_ids=(0,)
        )
        goals = (
            GroundLiteral("in", ("object0", "container0")),
            GroundLiteral("in", ("object1", "container0")),
            GroundLiteral("handempty"),
        )

        text = RuntimePDDLProblemBuilder().build(
            manager, state, (0, 1), (0,), goals
        )

        init_section, goal_section = text.split("  (:goal", maxsplit=1)
        self.assertIn("(on-table object0)", init_section)
        self.assertIn("(in object1 container0)", init_section)
        self.assertNotIn("(in object0 container0)", init_section)
        self.assertIn("(in object0 container0)", goal_section)
        self.assertIn("(in object1 container0)", goal_section)

    def test_lama_success_without_plan_file_returns_empty_plan(self):
        completed = mock.Mock(returncode=0, stdout="unsolvable", stderr="")
        with tempfile.TemporaryDirectory() as tmp_dir:
            domain = Path(tmp_dir) / "domain.pddl"
            problem = Path(tmp_dir) / "problem.pddl"
            domain.write_text("(domain)\n")
            problem.write_text("(problem)\n")
            with mock.patch(
                "pddl_modules.lama_planner.find_fast_downward",
                return_value="fast-downward",
            ), mock.patch(
                "pddl_modules.lama_planner.subprocess.run",
                return_value=completed,
            ) as subprocess_run:
                result = run_lama_planner(
                    domain, problem, plan_file=Path(tmp_dir) / "sas_plan"
                )

            planner_cwd = Path(subprocess_run.call_args.kwargs["cwd"])

        self.assertEqual(result.actions, [])
        self.assertEqual(result.returncode, 0)
        self.assertNotEqual(planner_cwd, Path.cwd())
        self.assertFalse(planner_cwd.exists())

    def test_lama_plan_is_parsed_as_ground_actions(self):
        with tempfile.TemporaryDirectory() as tmp_dir:
            path = Path(tmp_dir) / "sas_plan"
            path.write_text(
                "(align object0)\n"
                "(pick object0)\n"
                "(move_align object0 container0)\n"
                "(place object0 container0)\n"
                "; cost = 4 (unit cost)\n"
            )
            actions = parse_plan_file(path)

        self.assertEqual(
            [(action.name, action.args) for action in actions],
            [
                ("align", ("object0",)),
                ("pick", ("object0",)),
                ("move_align", ("object0", "container0")),
                ("place", ("object0", "container0")),
            ],
        )


if __name__ == "__main__":
    unittest.main()
