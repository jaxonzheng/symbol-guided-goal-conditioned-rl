import unittest
from pathlib import Path

from scripts.summarize_symbolic_framework_eval import summarize_episodes


class SymbolicFrameworkSummaryTest(unittest.TestCase):
    def test_counts_attempts_and_episode_success_separately(self):
        episodes = [
            (Path("run3/with_replanning/seed_0.json"), {
                "batch_metadata": {"configuration": "run3", "replanning": "with_replanning"},
                "plan_completed": True,
                "replan_count": 1,
                "failure_reason": None,
                "actions": [
                    {"action": "(align object0)", "success": False},
                    {"action": "(align object0)", "success": True},
                    {"action": "(pick object0)", "success": True},
                ],
            }),
            (Path("run3/with_replanning/seed_1.json"), {
                "batch_metadata": {"configuration": "run3", "replanning": "with_replanning"},
                "plan_completed": False,
                "replan_count": 0,
                "failure_reason": "max_replans_exceeded",
                "actions": [{"action": "(align object0)", "success": False}],
            }),
        ]

        summary = summarize_episodes(episodes)[0]

        self.assertEqual(summary["episodes"], 2)
        self.assertEqual(summary["full_plan_completion_rate"], 0.5)
        self.assertEqual(summary["total_replanning_events"], 1)
        align = summary["primitive_metrics"]["align"]
        self.assertEqual(align["attempts"], 3)
        self.assertEqual(align["successes"], 1)
        self.assertAlmostEqual(align["attempt_success_rate"], 1 / 3)
        self.assertEqual(align["episodes_with_success"], 1)
        self.assertEqual(align["episode_success_rate_when_attempted"], 0.5)


if __name__ == "__main__":
    unittest.main()
