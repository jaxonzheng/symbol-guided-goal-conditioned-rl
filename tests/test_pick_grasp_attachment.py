from types import SimpleNamespace
import unittest
from unittest.mock import Mock

import numpy as np

from stretch_env.stretch_pick_env import IDX_GRIPPER, StretchPickEnv


def _fake_env(*, attached, gripper_qpos, gripper_closed=False, can_attach=False):
    qpos = np.zeros(IDX_GRIPPER + 1)
    qpos[IDX_GRIPPER] = gripper_qpos
    return SimpleNamespace(
        data=SimpleNamespace(qpos=qpos),
        PLACE_RELEASE_GRIPPER_OPEN_QPOS_THRESHOLD=0.025,
        _move_align_object_attached=attached,
        _attached_obj_id=0 if attached else None,
        _pick_grasp_gripper_latched=attached,
        target_obj_id=2,
        _is_gripper_closed=Mock(return_value=gripper_closed),
        _pick_grasp_can_attach=Mock(return_value=can_attach),
        _set_object_attachment_active=Mock(),
    )


class PickGraspAttachmentTest(unittest.TestCase):
    def test_releases_attachment_when_gripper_opens(self):
        env = _fake_env(attached=True, gripper_qpos=0.03)

        StretchPickEnv._update_pick_grasp_attachment(env)

        self.assertFalse(env._move_align_object_attached)
        self.assertIsNone(env._attached_obj_id)
        self.assertFalse(env._pick_grasp_gripper_latched)
        env._set_object_attachment_active.assert_called_once_with(False)

    def test_retains_attachment_while_gripper_is_not_open(self):
        env = _fake_env(attached=True, gripper_qpos=0.01)

        StretchPickEnv._update_pick_grasp_attachment(env)

        self.assertTrue(env._move_align_object_attached)
        self.assertEqual(env._attached_obj_id, 0)
        self.assertTrue(env._pick_grasp_gripper_latched)
        env._set_object_attachment_active.assert_not_called()

    def test_attaches_when_closed_and_grasp_is_valid(self):
        env = _fake_env(
            attached=False,
            gripper_qpos=0.0,
            gripper_closed=True,
            can_attach=True,
        )

        StretchPickEnv._update_pick_grasp_attachment(env)

        self.assertTrue(env._move_align_object_attached)
        self.assertEqual(env._attached_obj_id, env.target_obj_id)
        self.assertTrue(env._pick_grasp_gripper_latched)
        env._set_object_attachment_active.assert_called_once_with(False)


if __name__ == "__main__":
    unittest.main()
