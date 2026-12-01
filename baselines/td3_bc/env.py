"""Geometric observation wrapper and planner-free TD3+BC evaluation."""

import numpy as np


TERMINATE_EVALUATION_ON_CURRICULUM_SUCCESS = True
BEST_CHECKPOINT_METRIC = "success_rate"
BEST_CHECKPOINT_METRIC_LABEL = "endpoint_curriculum_goal_success"


def evaluation_checkpoint_score(metrics):
    """Return the endpoint metric used to select the best checkpoint."""
    return float(metrics[BEST_CHECKPOINT_METRIC])


class GeometricStateWrapper:
    """Replace any underlying observation with the approved geometric state."""

    def __init__(self, env, state_extractor):
        self.env = env
        self.state_extractor = state_extractor
        self.action_space = env.action_space

    def reset(self, **kwargs):
        result = self.env.reset(**kwargs)
        info = result[1] if isinstance(result, tuple) else {}
        return self.state_extractor.from_env_state(self.env), info

    def step(self, action):
        _, reward, terminated, truncated, info = self.env.step(action)
        return (
            self.state_extractor.from_env_state(self.env),
            reward,
            terminated,
            truncated,
            info,
        )

    def __getattr__(self, name):
        return getattr(self.env, name)


class DemonstrationGoalSelector:
    """Choose the endpoint whose demonstrated reset best matches this scene."""

    def __init__(self, initial_states, final_states, num_objects=2):
        self.initial_states = np.asarray(initial_states, dtype=np.float32)
        self.final_states = np.asarray(final_states, dtype=np.float32)
        if self.initial_states.shape != self.final_states.shape:
            raise ValueError("Initial and final demonstration banks must match")
        object_start = 4 + int(num_objects)
        indices = []
        for object_index in range(int(num_objects)):
            start = object_start + 7 * object_index
            indices.extend(range(start, start + 3))
        container_start = object_start + 7 * int(num_objects)
        indices.extend(range(container_start, container_start + 3))
        self.scene_indices = np.asarray(indices, dtype=np.int64)

    def __call__(self, state):
        state = np.asarray(state, dtype=np.float32).reshape(-1)
        difference = (
            self.initial_states[:, self.scene_indices]
            - state[None, self.scene_indices]
        )
        closest = int(np.argmin(np.sum(difference * difference, axis=1)))
        return self.final_states[closest].copy()


def evaluate_policy(
    policy,
    env,
    state_mean,
    state_std,
    goal_selector,
    success_fn,
    episodes=10,
    max_path_length=300,
    before_reset=None,
    episode_reset_seeds=None,
):
    """Evaluate one fixed geometric goal with the canonical curriculum metric."""
    successes = []
    first_hit_successes = []
    returns = []
    diagnostics = {}
    first_hit_diagnostics = {}
    policy_steps = 0
    premature_close_steps = 0
    lift_command_saturation_steps = 0
    arm_command_saturation_steps = 0
    lift_physical_saturation_steps = 0
    arm_physical_saturation_steps = 0
    for episode in range(episodes):
        if before_reset is not None:
            before_reset(episode, env)
        reset_kwargs = {}
        if episode_reset_seeds is not None:
            reset_kwargs["seed"] = int(episode_reset_seeds[episode])
        state, _ = env.reset(**reset_kwargs)
        goal = goal_selector(state)
        episode_return = 0.0
        info = {}
        first_hit = False
        alignment_seen = False
        episode_boolean_hits = {}
        for _ in range(max_path_length):
            normalized_state = (state.reshape(1, -1) - state_mean) / state_std
            normalized_goal = (goal.reshape(1, -1) - state_mean) / state_std
            policy_input = np.concatenate([normalized_state, normalized_goal], axis=1)
            action = policy.select_action(policy_input)
            policy_steps += 1
            lift_command_saturation_steps += int(abs(float(action[1])) >= 0.95)
            arm_command_saturation_steps += int(abs(float(action[2])) >= 0.95)
            premature_close_steps += int(
                not alignment_seen and float(action[3]) < -0.5
            )
            state, reward, terminated, truncated, info = env.step(action)
            for key, value in info.items():
                if isinstance(value, (bool, np.bool_)):
                    episode_boolean_hits[key] = (
                        episode_boolean_hits.get(key, False) or bool(value)
                    )
            alignment_seen = alignment_seen or bool(
                info.get("diagnostic_gripper_aligned", False)
            )
            base_env = env
            while hasattr(base_env, "env"):
                base_env = base_env.env
            if hasattr(base_env, "model"):
                low, high = base_env.model.actuator_ctrlrange.T
                lift_physical_saturation_steps += int(
                    state[1] <= low[1] + 0.005 or state[1] >= high[1] - 0.005
                )
                arm_physical_saturation_steps += int(
                    state[2] <= low[2] + 0.005 or state[2] >= high[2] - 0.005
                )
            episode_return += float(reward)
            first_hit = first_hit or bool(success_fn(env, info))
            if terminated or truncated:
                break
        successes.append(float(success_fn(env, info)))
        first_hit_successes.append(float(first_hit))
        returns.append(episode_return)
        for key, value in info.items():
            if isinstance(value, (bool, np.bool_)):
                diagnostics.setdefault(key, []).append(float(value))
        for key, value in episode_boolean_hits.items():
            first_hit_diagnostics.setdefault(key, []).append(float(value))
    return {
        "success_rate": float(np.mean(successes)),
        "first_hit_success_rate": float(np.mean(first_hit_successes)),
        "average_return": float(np.mean(returns)),
        "premature_gripper_close_step_rate": premature_close_steps / policy_steps,
        "lift_command_saturation_step_rate": lift_command_saturation_steps / policy_steps,
        "arm_command_saturation_step_rate": arm_command_saturation_steps / policy_steps,
        "lift_physical_saturation_step_rate": lift_physical_saturation_steps / policy_steps,
        "arm_physical_saturation_step_rate": arm_physical_saturation_steps / policy_steps,
        **{
            f"final_{key}_rate": float(np.mean(values))
            for key, values in diagnostics.items()
        },
        **{
            f"first_hit_{key}_rate": float(np.mean(values))
            for key, values in first_hit_diagnostics.items()
        },
    }
