"""Non-invasive diagnostics around the unchanged upstream TD3+BC update."""

import importlib

import numpy as np
import torch


class TD3BCMetricsAdapter:
    """Delegate to upstream `train` while observing its existing loss tensors."""

    def __init__(self, policy):
        self.policy = policy
        self._upstream = importlib.import_module("third_party.TD3_BC.TD3_BC")

    def __getattr__(self, name):
        return getattr(self.policy, name)

    def train(self, replay_buffer, batch_size=256):
        mse_values = []
        actor_q_values = []
        actor_actions = []
        sampled_batches = []
        target_q_pairs = []
        original_mse_loss = self._upstream.F.mse_loss
        original_q1 = self.policy.critic.Q1
        original_sample = replay_buffer.sample
        original_target_forward = self.policy.critic_target.forward

        def recording_mse_loss(*args, **kwargs):
            value = original_mse_loss(*args, **kwargs)
            mse_values.append(float(value.detach().cpu()))
            return value

        def recording_q1(state, action):
            value = original_q1(state, action)
            actor_q_values.append(value.detach())
            actor_actions.append(action.detach())
            return value

        def recording_sample(size):
            batch = original_sample(size)
            sampled_batches.append(batch)
            return batch

        def recording_target_forward(state, action):
            values = original_target_forward(state, action)
            target_q_pairs.append(tuple(value.detach() for value in values))
            return values

        self._upstream.F.mse_loss = recording_mse_loss
        self.policy.critic.Q1 = recording_q1
        replay_buffer.sample = recording_sample
        self.policy.critic_target.forward = recording_target_forward
        try:
            result = self.policy.train(replay_buffer, batch_size)
        finally:
            self.policy.critic.Q1 = original_q1
            replay_buffer.sample = original_sample
            self.policy.critic_target.forward = original_target_forward
            self._upstream.F.mse_loss = original_mse_loss

        state, action, _next_state, reward, not_done = sampled_batches[0]
        target_q1, target_q2 = target_q_pairs[0]
        bellman_target = reward + not_done * self.policy.discount * torch.min(
            target_q1, target_q2
        )

        metrics = {
            "train/critic_q1_loss": mse_values[0],
            "train/critic_q2_loss": mse_values[1],
            "train/critic_loss": mse_values[0] + mse_values[1],
            "train/policy_updated": float(bool(actor_q_values)),
            "train/q_target_mean": float(bellman_target.mean().cpu()),
            "train/q_target_std": float(bellman_target.std(unbiased=False).cpu()),
            "train/q_target_abs_max": float(bellman_target.abs().max().cpu()),
            "train/reward_zero_fraction": float((reward == 0).float().mean().cpu()),
            "train/terminal_fraction": float((not_done == 0).float().mean().cpu()),
            "train/dataset_action_abs_mean": float(action.abs().mean().cpu()),
            "train/dataset_action_abs_max": float(action.abs().max().cpu()),
        }
        if actor_q_values:
            q_values = actor_q_values[0]
            actions = actor_actions[0]
            q_abs_mean = q_values.abs().mean()
            scale = self.policy.alpha / q_abs_mean
            actor_q_loss = -scale * q_values.mean()
            bc_loss = mse_values[2]
            metrics.update({
                "train/actor_loss": float(actor_q_loss.detach().cpu()) + bc_loss,
                "train/actor_q_loss": float(actor_q_loss.detach().cpu()),
                "train/actor_bc_loss": bc_loss,
                "train/actor_lambda": float(scale.detach().cpu()),
                "train/actor_q_mean": float(q_values.mean().cpu()),
                "train/actor_q_abs_mean": float(q_abs_mean.cpu()),
                "train/policy_action_mean": float(actions.mean().cpu()),
                "train/policy_action_std": float(actions.std(unbiased=False).cpu()),
            })
        if not all(torch.isfinite(torch.tensor(value)) for value in metrics.values()):
            raise FloatingPointError(f"Non-finite TD3+BC diagnostics: {metrics}")
        return metrics if result is None else (result, metrics)


def curriculum1_action_diagnostics(policy, dataset, batch_size=8192):
    """Measure action imitation on all fixed-length Curriculum-1 transitions."""
    transitions_per_trajectory = 109
    if dataset.size % transitions_per_trajectory:
        raise ValueError("Curriculum-1 diagnostics require 109 transitions per trajectory")
    inputs = dataset.policy_observations
    predictions = []
    actor = policy.actor
    actor.eval()
    actor_device = next(actor.parameters()).device
    with torch.no_grad():
        for start in range(0, dataset.size, batch_size):
            batch = torch.as_tensor(
                inputs[start:start + batch_size],
                dtype=torch.float32,
                device=actor_device,
            )
            predictions.append(actor(batch).cpu().numpy())
    actor.train()
    predictions = np.concatenate(predictions, axis=0)
    actions = dataset.actions
    step = np.arange(dataset.size) % transitions_per_trajectory
    phases = {
        "approach": step < 39,
        "alignment": (step >= 39) & (step < 56),
        "grasp_lift": (step >= 56) & (step < 74),
        "final_hold": step >= 74,
    }
    names = ("base", "lift", "arm", "gripper")
    metrics = {}
    for phase, mask in phases.items():
        errors = np.abs(predictions[mask] - actions[mask])
        for index, name in enumerate(names):
            metrics[f"action_mae/{phase}/{name}"] = float(errors[:, index].mean())
        metrics[f"predicted_lift_saturation/{phase}"] = float(
            np.mean(np.abs(predictions[mask, 1]) >= 0.95)
        )
        metrics[f"predicted_arm_saturation/{phase}"] = float(
            np.mean(np.abs(predictions[mask, 2]) >= 0.95)
        )
    approach = phases["approach"]
    demo_not_closing = actions[:, 3] >= -0.5
    metrics["premature_gripper_close/approach"] = float(
        np.mean(predictions[approach & demo_not_closing, 3] < -0.5)
    )
    return metrics
