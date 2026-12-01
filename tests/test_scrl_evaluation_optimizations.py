import contextlib
import io
import pickle
import unittest

import numpy as np
import torch

try:
    from rlkit.learning.stable_contrastive_rl import EvaluationNoGradPolicy
except ModuleNotFoundError as error:
    if error.name == "multiworld":
        raise unittest.SkipTest("External Multiworld dependency is not installed")
    raise
from stretch_env.stretch_pick_env import StretchPickEnv


class _RecordingPolicy(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.linear = torch.nn.Linear(3, 2)
        self.grad_enabled = None

    def reset(self):
        return None

    def forward(self, observation):
        return self.linear(observation)

    def get_action(self, observation):
        self.grad_enabled = torch.is_grad_enabled()
        value = self(torch.as_tensor(observation, dtype=torch.float32))
        return value.detach().numpy(), {}


def _make_env(debug_step_logging):
    return StretchPickEnv(
        num_objects=2,
        scene_xml="simple_scene_two_objects_container.xml",
        task_stage="sequence_pick_place",
        curriculum_problem_file="pddl_file/curriculum_training_problem-2.pddl",
        target_obj_id=0,
        force_pick_grasp_gripper=False,
        pick_grasp_reset_to_pregrasp=False,
        pick_grasp_attach_mode="contact",
        debug_step_logging=debug_step_logging,
        render_mode="rgb_array",
    )


class EvaluationOptimizationTest(unittest.TestCase):
    def test_evaluation_no_grad_preserves_action_and_training_gradients(self):
        torch.manual_seed(3)
        policy = _RecordingPolicy()
        observation = np.array([0.2, -0.1, 0.7], dtype=np.float32)

        expected_action, expected_info = policy.get_action(observation)
        self.assertTrue(policy.grad_enabled)

        wrapped = EvaluationNoGradPolicy(policy)
        actual_action, actual_info = wrapped.get_action(observation)

        np.testing.assert_array_equal(actual_action, expected_action)
        self.assertEqual(actual_info, expected_info)
        self.assertFalse(policy.grad_enabled)

        loss = policy(torch.as_tensor(observation)).sum()
        loss.backward()
        self.assertTrue(
            all(parameter.grad is not None for parameter in policy.parameters())
        )

    def test_evaluation_no_grad_policy_round_trips_through_pickle(self):
        torch.manual_seed(3)
        observation = np.array([0.2, -0.1, 0.7], dtype=np.float32)
        wrapped = EvaluationNoGradPolicy(_RecordingPolicy())

        restored = pickle.loads(pickle.dumps(wrapped))
        expected_action, expected_info = wrapped.get_action(observation)
        actual_action, actual_info = restored.get_action(observation)

        np.testing.assert_array_equal(actual_action, expected_action)
        self.assertEqual(actual_info, expected_info)
        self.assertFalse(restored.policy.grad_enabled)

    def test_debug_logging_default_is_preserved(self):
        env = StretchPickEnv(render_mode="rgb_array")
        try:
            self.assertTrue(env.debug_step_logging)
        finally:
            env.close()

    def test_debug_logging_does_not_change_seeded_environment_states(self):
        actions = [
            np.array([0.2, -0.1, 0.3, 0.5], dtype=np.float32),
            np.array([-0.4, 0.1, -0.2, -0.5], dtype=np.float32),
            np.array([0.0, 0.0, 0.0, -1.0], dtype=np.float32),
        ]
        trajectories = []
        captured_outputs = []

        for debug_step_logging in (True, False):
            output = io.StringIO()
            with contextlib.redirect_stdout(output):
                np.random.seed(17)
                env = _make_env(debug_step_logging)
                try:
                    observation, _ = env.reset(seed=17)
                    states = [(
                        observation.copy(),
                        env.data.qpos.copy(),
                        env.data.qvel.copy(),
                    )]
                    outputs = []
                    for action in actions:
                        next_observation, reward, terminated, truncated, _ = env.step(action)
                        outputs.append((reward, terminated, truncated))
                        states.append((
                            next_observation.copy(),
                            env.data.qpos.copy(),
                            env.data.qvel.copy(),
                        ))
                    trajectories.append((states, outputs))
                finally:
                    env.close()
            captured_outputs.append(output.getvalue())

        self.assertIn("[step] 0. a_raw", captured_outputs[0])
        self.assertNotIn("[step] 0. a_raw", captured_outputs[1])
        enabled_states, enabled_outputs = trajectories[0]
        disabled_states, disabled_outputs = trajectories[1]
        self.assertEqual(len(enabled_states), len(disabled_states))
        for enabled, disabled in zip(enabled_states, disabled_states):
            for enabled_array, disabled_array in zip(enabled, disabled):
                np.testing.assert_array_equal(enabled_array, disabled_array)
        self.assertEqual(enabled_outputs, disabled_outputs)


if __name__ == "__main__":
    unittest.main()
