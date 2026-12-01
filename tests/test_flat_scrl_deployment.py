import unittest
from pathlib import Path
from unittest import mock

import numpy as np

from pddl_modules.flat_scrl_deployment import (
    FlatSCRLEpisodeRunner,
    FullTaskGoal,
    compare_state_signatures,
    decode_scrl_rgb,
    flat_deployment_environment_kwargs,
)


class _Data:
    def __init__(self):
        self.qpos = np.zeros(3)
        self.qvel = np.zeros(3)
        self.ctrl = np.zeros(4)
        self.eq_active = np.zeros(1, dtype=np.uint8)
        self.time = 0.0


class _FakeEnv:
    def __init__(self):
        self.unwrapped = self
        self.data = _Data()
        self._ctrl_target = np.zeros(4)
        self._attached_obj_id = None
        self._move_align_object_attached = False
        self.objects = [0, 1]
        self.step_count = 0

    def reset(self, seed=None):
        self.step_count = 0

    def step(self, action):
        self.step_count += 1
        self.data.time += 0.01
        return None, 0.0, False, False, {}


class _FakeObservationRenderer:
    def render_current(self):
        return np.zeros(3 * 48 * 48, dtype=np.float32)


class _FakePolicy:
    checkpoint_path = Path("fake.pt")

    def __init__(self):
        self.goal_hashes = []

    def action(self, current, goal):
        self.goal_hashes.append(hash(goal.tobytes()))
        return np.zeros(4, dtype=np.float32)


def _status_for_step(step):
    object0_attached = step == 1
    object0_placed = step >= 2
    object1_attached = step == 3
    object1_placed = step >= 4
    handempty = step not in (1, 3)
    return {
        "attached": {
            "object0": object0_attached,
            "object1": object1_attached,
        },
        "inside_container": {
            "object0": object0_placed,
            "object1": object1_placed,
        },
        "placed_and_handempty": {
            "object0": object0_placed and handempty,
            "object1": object1_placed and handempty,
        },
        "handempty": handempty,
        "full_task_success": object0_placed and object1_placed and handempty,
        "gripper_open": handempty,
        "attached_object_id": 0 if object0_attached else 1 if object1_attached else None,
        "object_positions": {
            "object0": [0.0, 0.0, 0.0],
            "object1": [0.0, 0.0, 0.0],
        },
    }


class FlatSCRLDeploymentTest(unittest.TestCase):
    def test_environment_matches_shared_physics_without_debug_noise(self):
        kwargs = flat_deployment_environment_kwargs(
            num_objects=2,
            scene_xml="simple_scene_two_objects_container.xml",
            goal_problem="goal.pddl",
        )
        self.assertEqual(kwargs["task_stage"], "sequence_pick_place")
        self.assertEqual(
            kwargs["scene_xml"], "simple_scene_two_objects_container.xml"
        )
        self.assertEqual(kwargs["pick_grasp_attach_mode"], "contact")
        self.assertFalse(kwargs["terminate_on_curriculum_success"])
        self.assertFalse(kwargs["debug_step_logging"])

    def test_state_signature_comparison_detects_changes(self):
        signature = {
            "qpos": np.zeros(2),
            "qvel": np.zeros(2),
            "ctrl": np.zeros(2),
            "eq_active": np.zeros(1),
            "ctrl_target": np.zeros(2),
            "time": 0.0,
            "attached_object_id": None,
            "attachment_marker": False,
        }
        self.assertTrue(compare_state_signatures(signature, signature)["exact"])
        changed = dict(signature)
        changed["qpos"] = np.array([0.0, 1.0])
        self.assertFalse(compare_state_signatures(signature, changed)["exact"])

    def test_rgb_decode_reverses_training_layout(self):
        image = np.zeros((48, 48, 3), dtype=np.float32)
        image[3, 7] = [1.0, 0.5, 0.25]
        encoded = image.transpose(2, 1, 0).flatten()
        decoded = decode_scrl_rgb(encoded)
        np.testing.assert_array_equal(decoded[3, 7], [255, 127, 63])

    def test_runner_keeps_one_goal_and_records_ever_and_endpoint(self):
        env = _FakeEnv()
        policy = _FakePolicy()
        encoded_goal = np.ones(3 * 48 * 48, dtype=np.float32)
        goal = FullTaskGoal(
            encoded_rgb=encoded_goal,
            target_positions={
                "object0": (0.0, 0.0, 0.0),
                "object1": (0.1, 0.0, 0.0),
            },
            predicate_checks={"in0": True, "in1": True, "handempty": True},
            gripper_open=True,
            object_separation_m=0.1,
            sha256="fixed",
        )

        with mock.patch(
            "pddl_modules.flat_scrl_deployment.FullTaskGoalRenderer.render",
            return_value=goal,
        ), mock.patch(
            "pddl_modules.flat_scrl_deployment.physical_status",
            side_effect=lambda unused_env: _status_for_step(env.step_count),
        ):
            result, returned_goal = FlatSCRLEpisodeRunner(
                env,
                policy,
                _FakeObservationRenderer(),
                total_horizon=4,
                trace_stride=1,
            ).run(seed=5)

        self.assertEqual(len(set(policy.goal_hashes)), 1)
        self.assertEqual(result["goal_switch_count"], 0)
        self.assertFalse(result["planner_invoked"])
        self.assertTrue(result["metrics"]["object0_physical_grasp"]["ever"])
        self.assertFalse(result["metrics"]["object0_physical_grasp"]["endpoint"])
        self.assertTrue(result["metrics"]["object1_physical_grasp"]["ever"])
        self.assertTrue(result["metrics"]["full_task_success"]["endpoint"])
        np.testing.assert_array_equal(returned_goal, encoded_goal)


if __name__ == "__main__":
    unittest.main()
