import unittest

import numpy as np
from pathlib import Path

from baselines.td3_bc.env import (
    TERMINATE_EVALUATION_ON_CURRICULUM_SUCCESS,
    evaluation_checkpoint_score,
    evaluate_policy,
)
from pddl_modules.pddl_problem import load_problem_goal_literals


class _ZeroPolicy:
    def select_action(self, _state):
        return np.zeros(4, dtype=np.float32)


class _EarlySuccessEnv:
    """Reach the curriculum goal on step two and terminate immediately."""

    def __init__(self):
        self.episode_step = 0
        self.total_steps = 0

    def reset(self, seed=None):
        self.episode_step = 0
        self.last_seed = seed
        return np.zeros(27, dtype=np.float32), {}

    def step(self, _action):
        self.episode_step += 1
        self.total_steps += 1
        success = self.episode_step == 2
        info = {
            "curriculum_goal_success": success,
            "terminated_on_curriculum_success": success,
        }
        return (
            np.full(27, self.episode_step, dtype=np.float32),
            float(success),
            success,
            False,
            info,
        )


class TD3BCEvaluationTest(unittest.TestCase):
    def test_c2_p0_and_p1_are_separate_and_p1_requires_handempty(self):
        root = Path(__file__).resolve().parents[1] / "pddl_file"
        p0 = load_problem_goal_literals(root / "curriculum_training_problem-2.pddl")
        p1 = load_problem_goal_literals(
            root / "curriculum_training_problem-2-complete.pddl"
        )
        p0_keys = {(literal.predicate, literal.args) for literal in p0}
        p1_keys = {(literal.predicate, literal.args) for literal in p1}
        self.assertEqual(
            p0_keys,
            {("in", ("object0", "container0")), ("on-table", ("object1",))},
        )
        self.assertEqual(p1_keys, p0_keys | {("handempty", ())})

    def test_curriculum_success_terminates_with_matching_success_metrics(self):
        self.assertTrue(TERMINATE_EVALUATION_ON_CURRICULUM_SUCCESS)
        env = _EarlySuccessEnv()
        metrics = evaluate_policy(
            _ZeroPolicy(),
            env,
            state_mean=np.zeros((1, 27), dtype=np.float32),
            state_std=np.ones((1, 27), dtype=np.float32),
            goal_selector=lambda _state: np.zeros(27, dtype=np.float32),
            success_fn=lambda _env, info: info["curriculum_goal_success"],
            episodes=3,
            max_path_length=10,
        )

        self.assertEqual(env.total_steps, 6)
        self.assertEqual(metrics["success_rate"], 1.0)
        self.assertEqual(metrics["first_hit_success_rate"], 1.0)
        self.assertEqual(metrics["final_curriculum_goal_success_rate"], 1.0)
        self.assertEqual(metrics["first_hit_curriculum_goal_success_rate"], 1.0)
        self.assertEqual(
            metrics["success_rate"], metrics["first_hit_success_rate"]
        )
        self.assertEqual(
            metrics["final_terminated_on_curriculum_success_rate"], 1.0
        )

    def test_fixed_reset_seeds_are_forwarded_for_comparable_evaluations(self):
        env = _EarlySuccessEnv()
        evaluate_policy(
            _ZeroPolicy(),
            env,
            state_mean=np.zeros((1, 27), dtype=np.float32),
            state_std=np.ones((1, 27), dtype=np.float32),
            goal_selector=lambda _state: np.zeros(27, dtype=np.float32),
            success_fn=lambda _env, info: info["curriculum_goal_success"],
            episodes=1,
            episode_reset_seeds=[17],
        )
        self.assertEqual(env.last_seed, 17)

    def test_best_checkpoint_score_uses_endpoint_success(self):
        metrics = {
            "success_rate": 0.25,
            "first_hit_success_rate": 0.75,
        }
        self.assertEqual(evaluation_checkpoint_score(metrics), 0.25)
        self.assertGreater(evaluation_checkpoint_score(metrics), 0.20)
        self.assertFalse(evaluation_checkpoint_score(metrics) > 0.30)


if __name__ == "__main__":
    unittest.main()
