import unittest
from pathlib import Path

import numpy as np

from pddl_modules.pddl_state_manager import PDDLStateManager
from stretch_env.stretch_pick_env import StretchPickEnv


SCENE_AVAILABLE = (
    Path(__file__).resolve().parents[1]
    / "stretch_env/assets/simple_scene_two_objects_container.xml"
).is_file()


def deployment_env():
    return StretchPickEnv(
        num_objects=2,
        scene_xml="simple_scene_two_objects_container.xml",
        task_stage="sequence_pick_place",
        curriculum_problem_file="pddl_file/curriculum_problem_delta8.pddl",
        target_obj_id=0,
        force_pick_grasp_gripper=False,
        force_place_move_align_gripper=True,
        pick_grasp_reset_to_pregrasp=False,
        pick_grasp_attach_mode="contact",
        terminate_on_curriculum_success=False,
        render_mode="rgb_array",
        camera_name="left_front_view",
    )


@unittest.skipUnless(SCENE_AVAILABLE, "External Stretch MuJoCo assets are not installed")
class GeometrySupportedResetTest(unittest.TestCase):
    def test_different_object_heights_are_supported_and_grounded(self):
        env = deployment_env()
        manager = PDDLStateManager.from_env(env, container_ids=(0,))
        try:
            for seed in range(5):
                with self.subTest(seed=seed):
                    env.reset(seed=seed)
                    object_z = []
                    for obj_id in env.objects:
                        support = env._object_table_support_status(obj_id)
                        self.assertTrue(support["inside_footprint"])
                        self.assertTrue(support["supported"])
                        self.assertAlmostEqual(
                            support["object_bottom"],
                            support["table_top"],
                            places=9,
                        )
                        object_z.append(env.get_body_com(f"object{obj_id}")[2])

                    self.assertAlmostEqual(object_z[0], 0.76, places=9)
                    self.assertAlmostEqual(object_z[1], 0.75, places=9)
                    self.assertNotEqual(object_z[0], object_z[1])

                    state = manager.extract_state_from_mujoco(
                        env.model,
                        env.data,
                        object_ids=[0, 1],
                        container_ids=(0,),
                    )
                    self.assertEqual(state.on_table, {0, 1})
                    self.assertTrue(state.handempty)
        finally:
            env.close()

    def test_matching_seeds_produce_identical_physical_states(self):
        first = deployment_env()
        second = deployment_env()
        try:
            for seed in range(5):
                with self.subTest(seed=seed):
                    first.reset(seed=seed)
                    second.reset(seed=seed)
                    np.testing.assert_array_equal(
                        first.data.qpos,
                        second.data.qpos,
                    )
                    np.testing.assert_array_equal(
                        first.data.qvel,
                        second.data.qvel,
                    )
        finally:
            first.close()
            second.close()

    def test_forced_multi_object_demonstration_heights_are_preserved(self):
        env = deployment_env()
        forced_positions = np.array(
            [
                [0.10, -0.50, 0.81],
                [-0.10, -0.60, 0.82],
            ],
            dtype=np.float64,
        )
        try:
            env.set_next_reset_objects_pose(
                forced_positions,
                mask=np.ones(2, dtype=bool),
            )
            env.reset(seed=0)
            actual = np.stack(
                [env.get_body_com(f"object{obj_id}") for obj_id in env.objects]
            )
            np.testing.assert_allclose(actual, forced_positions, atol=1e-12)
        finally:
            env.close()


if __name__ == "__main__":
    unittest.main()
