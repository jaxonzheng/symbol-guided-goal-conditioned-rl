"""Lightweight dict observations for low-dimensional state SCRL."""

import gymnasium as gym
import numpy as np
from gymnasium import spaces


class StateObservationWrapper(gym.ObservationWrapper):
    """Split Stretch's flat ``[current_state, goal_state]`` observation."""

    def __init__(self, env):
        super().__init__(env)
        flat_dim = int(np.prod(env.observation_space.shape))
        if flat_dim % 2:
            raise ValueError(
                f"Expected an even [state, goal] observation size, got {flat_dim}"
            )
        self.state_dim = flat_dim // 2
        state_space = spaces.Box(
            low=-1.0,
            high=1.0,
            shape=(self.state_dim,),
            dtype=np.float32,
        )
        self.observation_space = spaces.Dict({
            "state_observation": state_space,
            "state_desired_goal": state_space,
        })

    def observation(self, obs):
        obs = np.asarray(obs, dtype=np.float32).reshape(-1)
        return {
            "state_observation": obs[:self.state_dim].copy(),
            "state_desired_goal": obs[self.state_dim:].copy(),
        }
