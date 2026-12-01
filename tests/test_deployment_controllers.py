import tempfile
from pathlib import Path
import unittest
import warnings

import numpy as np
import torch

from pddl_modules.align_deployment import (
    PreparedControllerGoal,
    RuntimeGoalState,
)
from pddl_modules.pddl_descriptor_bridge import GroundAction
from pddl_modules.td3_bc_deployment import TD3BCController
from third_party.TD3_BC.TD3_BC import Actor


class FakeData:
    def __init__(self):
        self.qpos = np.zeros(42, dtype=np.float64)
        self.qpos[0] = 0.2
        self.qpos[3] = 0.7
        self.qpos[4:8] = 0.025
        self.qpos[11] = 0.04
        self.qpos[21:28] = [-0.2, -0.5, 0.76, 1.0, 0.0, 0.0, 0.0]
        self.qpos[28:35] = [0.1, -0.5, 0.76, 1.0, 0.0, 0.0, 0.0]
        self.qpos[35:42] = [0.3, -0.57, 0.74, 1.0, 0.0, 0.0, 0.0]
        self.eq_active = np.zeros(1, dtype=np.uint8)


class FakeGeometricEnv:
    objects = (0, 1)

    def __init__(self):
        self.data = FakeData()
        self._move_align_object_attached = False
        self._attached_obj_id = None

    @staticmethod
    def _freejoint_qpos_addr(name):
        return {
            "object0:joint": 21,
            "object1:joint": 28,
            "container0:joint": 35,
        }.get(name)

    @staticmethod
    def _attachment_weld_id():
        return -1


class FakeGoalRegistry:
    def __init__(self, goal_state):
        self.goal_state = goal_state
        self.actions = []

    def build(self, action):
        self.actions.append(action)
        return RuntimeGoalState(
            action=action,
            qpos=self.goal_state.qpos,
            attached_object_ids=self.goal_state.attached_object_ids,
        )


class RecordingActor(torch.nn.Module):
    def __init__(self, action):
        super().__init__()
        self.register_buffer("fixed_action", torch.as_tensor(action, dtype=torch.float32))
        self.last_input = None

    def forward(self, value):
        self.last_input = value.detach().cpu().numpy().copy()
        return self.fixed_action.unsqueeze(0).repeat(value.shape[0], 1)


class DeploymentControllerTest(unittest.TestCase):
    def _goal(self, attached=(0,)):
        env = FakeGeometricEnv()
        qpos = env.data.qpos.copy()
        qpos[0] = -0.1
        qpos[21:24] = [0.0, -0.5, 0.9]
        return env, RuntimeGoalState(
            GroundAction("cluttered_pick", ("object0",)), qpos, attached
        )

    def test_td3_controller_uses_exact_27d_normalization_and_unscaled_action(self):
        env, goal_state = self._goal()
        actor = RecordingActor([0.25, -0.5, 0.75, -0.125])
        mean = np.linspace(-0.2, 0.2, 27, dtype=np.float32)
        std = np.linspace(0.5, 1.5, 27, dtype=np.float32)
        controller = TD3BCController(
            env=env,
            goal_renderers=FakeGoalRegistry(goal_state),
            actor=actor,
            device=torch.device("cpu"),
            state_mean=mean,
            state_std=std,
        )

        prepared = controller.prepare_goal(goal_state.action)
        action = controller.action(prepared)

        self.assertEqual(prepared.encoded_goal.shape, (27,))
        self.assertEqual(actor.last_input.shape, (1, 54))
        current = controller.extractor.from_env_state(env)
        expected = np.concatenate(
            [(current - mean) / std, (prepared.encoded_goal - mean) / std]
        )
        np.testing.assert_allclose(actor.last_input[0], expected, rtol=0, atol=1e-6)
        np.testing.assert_array_equal(
            action, np.array([0.25, -0.5, 0.75, -0.125], dtype=np.float32)
        )

    def test_object1_attachment_transfer_is_preserved_and_logged_as_ood(self):
        env, goal_state = self._goal(attached=(1,))
        goal_state = RuntimeGoalState(
            GroundAction("cluttered_pick", ("object1",)),
            goal_state.qpos,
            (1,),
        )
        controller = TD3BCController(
            env=env,
            goal_renderers=FakeGoalRegistry(goal_state),
            actor=RecordingActor([0.0, 0.0, 0.0, 0.0]),
            device=torch.device("cpu"),
            state_mean=np.zeros(27, dtype=np.float32),
            state_std=np.array([1.0] * 5 + [0.001] + [1.0] * 21, dtype=np.float32),
        )

        prepared = controller.prepare_goal(goal_state.action)
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            controller.action(prepared)

        diagnostics = controller.diagnostics()
        self.assertEqual(prepared.encoded_goal[5], 1.0)
        self.assertAlmostEqual(
            diagnostics["object1_attachment"]["goal_normalized"], 1000.0, places=3
        )
        self.assertEqual(diagnostics["ood_input_calls"], 1)
        self.assertTrue(any("out-of-distribution" in str(item.message) for item in caught))

    def test_checkpoint_and_normalization_loading_match_saved_actor(self):
        env, goal_state = self._goal()
        registry = FakeGoalRegistry(goal_state)
        with tempfile.TemporaryDirectory() as directory:
            prefix = Path(directory) / "best"
            normalization_path = Path(directory) / "state_normalization.npz"
            torch.manual_seed(3)
            actor = Actor(54, 4, 1.0)
            torch.save(actor.state_dict(), str(prefix) + "_actor")
            torch.save(
                {"total_it": 20_000, "geometric_state_dim": 27},
                str(prefix) + "_training_state",
            )
            mean = np.arange(27, dtype=np.float32).reshape(1, -1) / 100.0
            std = np.ones((1, 27), dtype=np.float32) * 0.5
            np.savez(normalization_path, mean=mean, std=std)

            controller = TD3BCController.from_checkpoint(
                env,
                registry,
                prefix,
                normalization_path,
                device="cpu",
            )

            np.testing.assert_array_equal(controller.state_mean, mean[0])
            np.testing.assert_array_equal(controller.state_std, std[0])
            prepared = controller.prepare_goal(goal_state.action)
            action = controller.action(prepared)
            self.assertEqual(action.shape, (4,))
            self.assertTrue(np.all(np.abs(action) <= 1.0))
            for expected, loaded in zip(actor.parameters(), controller.actor.parameters()):
                torch.testing.assert_close(expected, loaded)

    def test_runtime_goal_state_is_immutable_and_preserves_orientation(self):
        _, goal_state = self._goal()
        self.assertFalse(goal_state.qpos.flags.writeable)
        np.testing.assert_array_equal(
            goal_state.qpos[21 + 3:21 + 7], [1.0, 0.0, 0.0, 0.0]
        )
        with self.assertRaises(ValueError):
            goal_state.qpos[0] = 5.0


if __name__ == "__main__":
    unittest.main()
