import unittest

import numpy as np

from scripts.generate_eval_goals import (
    _filter_unaligned_place_resets,
    _reset_objects_from_state,
)


class PresampledSceneResetTest(unittest.TestCase):
    def test_sampled_initial_object_poses_are_forced(self):
        goal_xyz = np.array(
            [[0.2, -0.5, 0.9], [-0.2, -0.6, 0.76]],
            dtype=np.float32,
        )
        initial_state = {
            "object0_pos": [0.1, -0.55, 0.76],
            "object1_pos": [-0.1, -0.58, 0.76],
        }

        reset_xyz, reset_mask = _reset_objects_from_state(
            initial_state,
            num_objects=2,
            fallback=goal_xyz,
        )

        np.testing.assert_allclose(
            reset_xyz,
            [[0.1, -0.55, 0.76], [-0.1, -0.58, 0.76]],
        )
        np.testing.assert_array_equal(reset_mask, [1.0, 1.0])

    def test_missing_initial_object_pose_remains_randomized(self):
        goal_xyz = np.array(
            [[0.2, -0.5, 0.9], [-0.2, -0.6, 0.76]],
            dtype=np.float32,
        )

        reset_xyz, reset_mask = _reset_objects_from_state(
            {"object1_pos": [-0.1, -0.58, 0.76]},
            num_objects=2,
            fallback=goal_xyz,
        )

        np.testing.assert_allclose(reset_xyz[0], goal_xyz[0])
        np.testing.assert_allclose(reset_xyz[1], [-0.1, -0.58, 0.76])
        np.testing.assert_array_equal(reset_mask, [0.0, 1.0])

    def test_place_stage3_filter_removes_already_aligned_resets(self):
        def sample(object_xy):
            return {
                "initial_state": {
                    "object0_pos": [*object_xy, 0.9],
                    "container0_pos": [0.0, -0.55, 0.726],
                },
                "target_object_id": 0,
                "target_container_id": 0,
            }

        aligned = sample([0.10, -0.50])
        outside_x = sample([0.14, -0.55])
        outside_y = sample([0.0, -0.45])

        self.assertEqual(
            _filter_unaligned_place_resets(
                [aligned, outside_x, outside_y]
            ),
            [outside_x, outside_y],
        )


if __name__ == "__main__":
    unittest.main()
