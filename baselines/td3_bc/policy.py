"""Thin goal-conditioned checkpoint wrapper around the pinned TD3+BC core."""

from pathlib import Path

import torch
import torch.nn.functional as F

from third_party.TD3_BC.TD3_BC import Actor, TD3_BC, device


class GoalConditionedTD3BC(TD3_BC):
    """Use `[state, goal]` as TD3+BC's state while preserving its updates."""

    def __init__(self, geometric_state_dim: int, action_dim: int = 4, **kwargs):
        self.geometric_state_dim = int(geometric_state_dim)
        super().__init__(
            state_dim=2 * self.geometric_state_dim,
            action_dim=action_dim,
            **kwargs,
        )

    def save(self, filename):
        super().save(filename)
        torch.save(
            {
                "total_it": int(self.total_it),
                "geometric_state_dim": self.geometric_state_dim,
            },
            filename + "_training_state",
        )

    def load(self, filename):
        super().load(filename)
        state_path = Path(filename + "_training_state")
        if state_path.exists():
            training_state = torch.load(state_path, map_location="cpu")
            saved_dim = int(training_state["geometric_state_dim"])
            if saved_dim != self.geometric_state_dim:
                raise ValueError(
                    f"Checkpoint uses {saved_dim}-D states, expected "
                    f"{self.geometric_state_dim}-D"
                )
            self.total_it = int(training_state["total_it"])


class GoalConditionedBehaviorCloning:
    """Actor-only control using the exact TD3+BC actor and optimizer."""

    def __init__(self, geometric_state_dim: int, action_dim: int = 4):
        self.geometric_state_dim = int(geometric_state_dim)
        self.actor = Actor(2 * self.geometric_state_dim, action_dim, 1.0).to(device)
        self.actor_optimizer = torch.optim.Adam(self.actor.parameters(), lr=3e-4)
        self.total_it = 0

    def select_action(self, state):
        state = torch.as_tensor(state.reshape(1, -1), dtype=torch.float32, device=device)
        with torch.no_grad():
            return self.actor(state).cpu().numpy().flatten()

    def train(self, replay_buffer, batch_size=256):
        self.total_it += 1
        state, action, _next_state, _reward, _not_done = replay_buffer.sample(batch_size)
        predicted_action = self.actor(state)
        bc_loss = F.mse_loss(predicted_action, action)
        self.actor_optimizer.zero_grad()
        bc_loss.backward()
        self.actor_optimizer.step()
        return {
            "train/actor_loss": float(bc_loss.detach().cpu()),
            "train/actor_bc_loss": float(bc_loss.detach().cpu()),
            "train/policy_action_mean": float(predicted_action.detach().mean().cpu()),
            "train/policy_action_std": float(
                predicted_action.detach().std(unbiased=False).cpu()
            ),
            "train/dataset_action_abs_mean": float(action.abs().mean().cpu()),
            "train/dataset_action_abs_max": float(action.abs().max().cpu()),
        }

    def save(self, filename):
        torch.save(self.actor.state_dict(), filename + "_actor")
        torch.save(self.actor_optimizer.state_dict(), filename + "_actor_optimizer")
        torch.save(
            {
                "total_it": int(self.total_it),
                "geometric_state_dim": self.geometric_state_dim,
                "actor_objective": "pure_bc",
            },
            filename + "_training_state",
        )

    def load(self, filename):
        training_path = Path(filename + "_training_state")
        if not training_path.exists():
            raise ValueError(
                f"Pure-BC checkpoint is missing training metadata: {training_path}"
            )
        training_state = torch.load(training_path, map_location="cpu")
        if training_state.get("actor_objective") != "pure_bc":
            raise ValueError(f"Checkpoint is not a pure-BC checkpoint: {filename}")
        saved_dim = int(training_state["geometric_state_dim"])
        if saved_dim != self.geometric_state_dim:
            raise ValueError(
                f"Checkpoint uses {saved_dim}-D states, expected "
                f"{self.geometric_state_dim}-D"
            )

        self.actor.load_state_dict(
            torch.load(filename + "_actor", map_location=device)
        )
        self.actor_optimizer.load_state_dict(
            torch.load(filename + "_actor_optimizer", map_location=device)
        )
        self.total_it = int(training_state["total_it"])
