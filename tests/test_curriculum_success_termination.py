import unittest
from types import SimpleNamespace

try:
    from rlkit.learning.stable_contrastive_rl import evaluation_env_kwargs
except ModuleNotFoundError as error:
    if error.name == "multiworld":
        raise unittest.SkipTest("External Multiworld dependency is not installed")
    raise
from stretch_env.stretch_pick_env import StretchPickEnv


class CurriculumSuccessTerminationTest(unittest.TestCase):
    def test_enabled_curriculum_success_is_terminal(self):
        env = SimpleNamespace(
            terminate_on_curriculum_success=True,
            curriculum_goal_literals=[object()],
        )

        self.assertTrue(
            StretchPickEnv._curriculum_success_is_terminal(env, True)
        )
        self.assertFalse(
            StretchPickEnv._curriculum_success_is_terminal(env, False)
        )

    def test_disabled_or_non_curriculum_success_is_not_terminal(self):
        disabled = SimpleNamespace(
            terminate_on_curriculum_success=False,
            curriculum_goal_literals=[object()],
        )
        no_curriculum = SimpleNamespace(
            terminate_on_curriculum_success=True,
            curriculum_goal_literals=[],
        )

        self.assertFalse(
            StretchPickEnv._curriculum_success_is_terminal(disabled, True)
        )
        self.assertFalse(
            StretchPickEnv._curriculum_success_is_terminal(no_curriculum, True)
        )

    def test_evaluation_kwargs_do_not_mutate_training_kwargs(self):
        training_kwargs = {"task_stage": "sequence_pick_place"}

        eval_kwargs = evaluation_env_kwargs(training_kwargs, True)

        self.assertNotIn(
            "terminate_on_curriculum_success", training_kwargs
        )
        self.assertTrue(eval_kwargs["terminate_on_curriculum_success"])
        self.assertEqual(eval_kwargs["task_stage"], "sequence_pick_place")


if __name__ == "__main__":
    unittest.main()
