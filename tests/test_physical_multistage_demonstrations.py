from unittest.mock import patch
import unittest

import numpy as np

from scripts.generate_physical_multistage_demonstrations import (
    action_toward_waypoint,
    primitive_specs,
)


def _primitive(action, object_id, release_step=None):
    record = {"action": action, "moving_objects": [object_id]}
    if release_step is not None:
        record["attachment_phase"] = {"release_step": release_step}
    return record


class PhysicalMultistageDemonstrationTest(unittest.TestCase):
    def test_absolute_waypoint_tracking_compensates_accumulated_error(self):
        class FakeEnv:
            _ctrl_target = np.asarray([0.10, 0.20, 0.30, 0.04])
            _delta_scale = np.asarray([0.02, 0.01, 0.01, 0.05])

        waypoint = np.zeros(42)
        waypoint[[0, 3, 4, 5, 6, 7, 11]] = [
            0.14, 0.23, 0.10, 0.10, 0.10, 0.10, 0.04
        ]
        action = action_toward_waypoint(FakeEnv(), waypoint, gripper_action=1.0)
        np.testing.assert_allclose(action, [1.0, 1.0, 1.0, 1.0])

    def test_c3_specs_preserve_scrl_final_truncation(self):
        intervals = [
            (0, 75, _primitive("cluttered_pick", 0)),
            (75, 150, _primitive("place_sequence", 0, release_step=64)),
            (150, 225, _primitive("cluttered_pick", 1)),
        ]
        actions = np.zeros((224, 4), dtype=np.float32)
        actions[60, 0] = 0.1
        actions[210, 1] = 0.1
        record = {"waypoints": [np.zeros(42)] * 226}

        with patch(
            "scripts.generate_physical_multistage_demonstrations._primitive_intervals",
            return_value=intervals,
        ), patch(
            "scripts.generate_physical_multistage_demonstrations.find_first_pick_aligned_step",
            side_effect=(55, 55),
        ):
            specs = primitive_specs(record, actions, object(), curriculum_stage=3)

        self.assertEqual(
            [spec["name"] for spec in specs],
            ["cluttered_pick", "place_sequence", "cluttered_pick"],
        )
        self.assertEqual([spec["object_id"] for spec in specs], [0, 0, 1])
        self.assertEqual(specs[-1]["end"], 224)
        self.assertEqual(specs[0]["close_start"], 55)
        self.assertEqual(specs[0]["lift_start"], 60)
        self.assertEqual(specs[2]["close_start"], 205)
        self.assertEqual(specs[2]["lift_start"], 210)

    def test_specs_reject_wrong_symbolic_action_order(self):
        intervals = [
            (0, 75, _primitive("place_sequence", 0, release_step=64)),
            (75, 150, _primitive("cluttered_pick", 0)),
            (150, 225, _primitive("cluttered_pick", 1)),
        ]
        record = {"waypoints": [np.zeros(42)] * 226}
        with patch(
            "scripts.generate_physical_multistage_demonstrations._primitive_intervals",
            return_value=intervals,
        ), self.assertRaisesRegex(ValueError, "Primitive 0"):
            primitive_specs(
                record, np.zeros((224, 4)), object(), curriculum_stage=3
            )


if __name__ == "__main__":
    unittest.main()
