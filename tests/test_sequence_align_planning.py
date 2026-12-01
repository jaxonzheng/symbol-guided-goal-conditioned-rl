from pddl_scripts.trajectory_motion_planner import (
    action_name_from_text,
    sequence_primitive_planning_config,
)


def test_all_grounded_align_actions_use_proportional_staged_descent():
    for action_text in ("(align object0)", "(align object1)"):
        primitive = {
            "action_text": action_text,
            "descriptor_type": "sequence_pick_place",
            "target_object_id": int(action_text[-2]),
        }
        action = action_name_from_text(action_text)

        sample, controller_modes = sequence_primitive_planning_config(
            action, primitive
        )

        assert sample["descriptor_type"] == "normal_align"
        assert sample["target_object_id"] == primitive["target_object_id"]
        assert controller_modes == {"normal_align": "proportional"}
        assert primitive["descriptor_type"] == "sequence_pick_place"


def test_non_align_sequence_primitive_is_unchanged():
    primitive = {
        "action_text": "(pick object0)",
        "descriptor_type": "sequence_pick_place",
        "target_object_id": 0,
    }

    sample, controller_modes = sequence_primitive_planning_config(
        "pick", primitive
    )

    assert sample == primitive
    assert sample is not primitive
    assert controller_modes is None
