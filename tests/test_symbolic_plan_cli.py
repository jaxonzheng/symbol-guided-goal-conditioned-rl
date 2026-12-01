import unittest
from types import SimpleNamespace
from unittest import mock

from pddl_scripts.run_symbolic_plan_deployment import (
    DEFAULT_PRIMITIVE_HORIZONS,
    deployment_environment_kwargs,
    parse_args,
    parse_primitive_horizons,
)
from pddl_modules.pddl_descriptor_bridge import GroundAction
from pddl_modules.symbolic_plan_executor import prefer_macro_object_first


class SymbolicPlanCLITest(unittest.TestCase):
    def test_policy_selection_validates_td3_checkpoint_and_normalization(self):
        with mock.patch(
            "sys.argv",
            [
                "deploy",
                "--policy",
                "td3_bc",
                "--checkpoint",
                "/tmp/best",
                "--normalization-path",
                "/tmp/state_normalization.npz",
            ],
        ):
            args = parse_args()
        self.assertEqual(args.policy, "td3_bc")
        self.assertEqual(args.checkpoint, "/tmp/best")
        self.assertEqual(args.normalization_path, "/tmp/state_normalization.npz")

        with mock.patch(
            "sys.argv",
            ["deploy", "--policy", "td3_bc", "--checkpoint", "/tmp/best"],
        ):
            with self.assertRaises(SystemExit):
                parse_args()

    def test_deployment_uses_c2_contact_attachment_configuration(self):
        args = SimpleNamespace(
            num_objects=2,
            scene_xml="simple_scene_two_objects_container.xml",
            goal_problem="pddl_file/curriculum_problem_delta8.pddl",
        )

        config = deployment_environment_kwargs(args)

        self.assertEqual(config["task_stage"], "sequence_pick_place")
        self.assertEqual(config["curriculum_problem_file"], args.goal_problem)
        self.assertEqual(config["pick_grasp_attach_mode"], "contact")
        self.assertFalse(config["force_pick_grasp_gripper"])
        self.assertFalse(config["pick_grasp_reset_to_pregrasp"])
        self.assertFalse(config["terminate_on_curriculum_success"])

    def test_primitive_horizon_overrides_keep_other_defaults(self):
        horizons = parse_primitive_horizons(["pick=123", "place=456"])

        self.assertEqual(horizons["pick"], 123)
        self.assertEqual(horizons["place"], 456)
        self.assertEqual(horizons["align"], DEFAULT_PRIMITIVE_HORIZONS["align"])
        self.assertEqual(
            horizons["move_align"],
            DEFAULT_PRIMITIVE_HORIZONS["move_align"],
        )

    def test_invalid_primitive_horizon_is_rejected(self):
        with self.assertRaisesRegex(Exception, "expected ACTION=STEPS"):
            parse_primitive_horizons(["pick"])
        with self.assertRaisesRegex(Exception, "steps must be positive"):
            parse_primitive_horizons(["pick=0"])

    def test_preferred_object_reorders_complete_macro_pair(self):
        plan = (
            GroundAction("cluttered_pick", ("object1",)),
            GroundAction("place_sequence", ("object1", "container0")),
            GroundAction("cluttered_pick", ("object0",)),
            GroundAction("place_sequence", ("object0", "container0")),
        )

        ordered = prefer_macro_object_first(plan, 0)

        self.assertEqual([action.args[0] for action in ordered], [
            "object0", "object0", "object1", "object1",
        ])
        self.assertEqual(prefer_macro_object_first(ordered, 0), ordered)

    def test_preferred_object_preserves_incomplete_pick_plan(self):
        plan = (GroundAction("cluttered_pick", ("object0",)),)

        self.assertEqual(prefer_macro_object_first(plan, 0), plan)

    def test_preferred_object_preserves_partial_recovery_plan(self):
        plan = (
            GroundAction("place_sequence", ("object0", "container0")),
            GroundAction("cluttered_pick", ("object1",)),
            GroundAction("place_sequence", ("object1", "container0")),
        )

        self.assertEqual(prefer_macro_object_first(plan, 0), plan)

    def test_preferred_object_preserves_plan_after_object0_is_placed(self):
        plan = (
            GroundAction("cluttered_pick", ("object1",)),
            GroundAction("place_sequence", ("object1", "container0")),
        )

        self.assertEqual(prefer_macro_object_first(plan, 0), plan)

    def test_preferred_object_preserves_plan_when_object1_is_held(self):
        plan = (
            GroundAction("place_sequence", ("object1", "container0")),
            GroundAction("cluttered_pick", ("object0",)),
            GroundAction("place_sequence", ("object0", "container0")),
        )

        self.assertEqual(prefer_macro_object_first(plan, 0), plan)

    def test_preferred_object_preserves_plan_when_preferred_is_unavailable(self):
        plan = (
            GroundAction("cluttered_pick", ("object1",)),
            GroundAction("place_sequence", ("object1", "container0")),
        )

        self.assertNotIn("object0", [argument for action in plan for argument in action.args])
        self.assertEqual(prefer_macro_object_first(plan, 0), plan)


if __name__ == "__main__":
    unittest.main()
