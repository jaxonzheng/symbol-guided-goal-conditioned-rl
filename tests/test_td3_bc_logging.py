import unittest
from tempfile import TemporaryDirectory
from pathlib import Path

import numpy as np
import torch

from baselines.td3_bc.metrics import TD3BCMetricsAdapter
from baselines.td3_bc.policy import GoalConditionedBehaviorCloning
from baselines.td3_bc.wandb_logging import OptionalWandbLogger
from third_party.TD3_BC.TD3_BC import TD3_BC
from third_party.TD3_BC.utils import ReplayBuffer


class TD3BCLoggingTest(unittest.TestCase):
    def _buffer(self):
        buffer = ReplayBuffer(31, 4, max_size=8)
        for index in range(8):
            state = np.full(31, index / 10.0, dtype=np.float32)
            action = np.full(4, (index - 4) / 4.0, dtype=np.float32)
            buffer.add(state, action, state + 0.01, -1.0, index == 7)
        return buffer

    def test_metric_capture_does_not_change_algorithm_update(self):
        torch.manual_seed(7)
        direct = TD3_BC(31, 4, 1.0)
        torch.manual_seed(7)
        instrumented_core = TD3_BC(31, 4, 1.0)
        instrumented = TD3BCMetricsAdapter(instrumented_core)
        buffer = self._buffer()

        captured = None
        for seed in (11, 12):
            np.random.seed(seed)
            torch.manual_seed(seed)
            direct.train(buffer, batch_size=4)
            np.random.seed(seed)
            torch.manual_seed(seed)
            captured = instrumented.train(buffer, batch_size=4)

        self.assertIn("train/critic_loss", captured)
        self.assertIn("train/actor_loss", captured)
        self.assertIn("train/actor_bc_loss", captured)
        self.assertEqual(direct.total_it, instrumented_core.total_it)
        for direct_param, instrumented_param in zip(
            direct.actor.parameters(), instrumented_core.actor.parameters()
        ):
            torch.testing.assert_close(direct_param, instrumented_param, rtol=0, atol=0)
        for direct_param, instrumented_param in zip(
            direct.critic.parameters(), instrumented_core.critic.parameters()
        ):
            torch.testing.assert_close(direct_param, instrumented_param, rtol=0, atol=0)

    def test_disabled_wandb_logger_is_noop(self):
        logger = OptionalWandbLogger(enabled=False)
        self.assertFalse(logger.enabled)
        self.assertIsNone(logger.run_id)
        logger.log_training({"train/loss": 1.0}, 1)
        logger.log_evaluation({"success_rate": 0.5}, 1)
        logger.finish()

    def test_pure_bc_has_no_critic_and_updates_actor_with_mse(self):
        torch.manual_seed(7)
        policy = GoalConditionedBehaviorCloning(geometric_state_dim=15)
        buffer = ReplayBuffer(30, 4, max_size=8)
        for index in range(8):
            state = np.full(30, index / 10.0, dtype=np.float32)
            action = np.full(4, (index - 4) / 4.0, dtype=np.float32)
            buffer.add(state, action, state + 0.01, -1.0, index == 7)
        self.assertFalse(hasattr(policy, "critic"))
        before = [parameter.detach().clone() for parameter in policy.actor.parameters()]
        metrics = policy.train(buffer, batch_size=4)
        self.assertIn("train/actor_bc_loss", metrics)
        self.assertNotIn("train/critic_loss", metrics)
        self.assertTrue(any(
            not torch.equal(old, new)
            for old, new in zip(before, policy.actor.parameters())
        ))

    def test_pure_bc_checkpoint_can_warm_start_pure_bc(self):
        torch.manual_seed(7)
        source = GoalConditionedBehaviorCloning(geometric_state_dim=15)
        source.total_it = 123
        with TemporaryDirectory() as directory:
            prefix = str(Path(directory) / "best")
            source.save(prefix)

            torch.manual_seed(8)
            restored = GoalConditionedBehaviorCloning(geometric_state_dim=15)
            restored.load(prefix)

            self.assertEqual(restored.total_it, 123)
            for source_parameter, restored_parameter in zip(
                source.actor.parameters(), restored.actor.parameters()
            ):
                torch.testing.assert_close(
                    source_parameter, restored_parameter, rtol=0, atol=0
                )


if __name__ == "__main__":
    unittest.main()
