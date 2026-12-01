import json
import pickle
import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch

from baselines.td3_bc.dataset import (
    C2GoalSemantics,
    DELTA_SCALE,
    DynamicFutureGoalReplayBuffer,
    GeometricGoalAchievement,
    HybridC2GoalAchievement,
    ObjectCentricGoalAchievement,
    historical_scrl_profile,
    load_goal_conditioned_json,
    load_goal_conditioned_physical_pkls,
    reconstruct_scrl_trajectory,
)
from baselines.td3_bc.metrics import TD3BCMetricsAdapter
from baselines.td3_bc.policy import GoalConditionedTD3BC
from baselines.td3_bc.policy import GoalConditionedBehaviorCloning
from baselines.td3_bc.state import StretchGeometricStateExtractor
from third_party.TD3_BC.utils import ReplayBuffer


def _qpos(x=0.0, step=0):
    qpos = np.zeros(42, dtype=np.float64)
    qpos[0] = x
    qpos[3] = 0.75
    qpos[4:8] = 0.05
    qpos[11] = 0.04
    qpos[3] += 0.001 * step
    qpos[4:8] += 0.0005 * step
    qpos[21:28] = [0.0, -0.6, 0.76, 1.0, 0.0, 0.0, 0.0]
    qpos[28:35] = [0.1, -0.6, 0.76, 1.0, 0.0, 0.0, 0.0]
    qpos[35:42] = [0.25, -0.55, 0.726, 1.0, 0.0, 0.0, 0.0]
    return qpos


def _curriculum1_record():
    waypoints = []
    for index in range(75):
        qpos = _qpos(0.017 * min(index, 10) / 10.0, index)
        if index >= 56:
            qpos[21:24] += [0.0, 0.0, 0.12 * (index - 55) / 19.0]
        waypoints.append(qpos.tolist())
    return {
        "waypoints": waypoints,
        "moving_objects": [0],
        "sequence_primitive_records": [{
            "action": "cluttered_pick",
            "num_waypoints": 75,
            "moving_objects": [0],
            "attachment_phase": {"attach_step": 56},
        }],
    }


def _sequence_record(stage):
    lengths = {2: 151, 3: 226, 4: 300}
    names = ["cluttered_pick", "place_sequence", "cluttered_pick", "place_sequence"]
    waypoints = [_qpos(0.0005 * index, index).tolist() for index in range(lengths[stage])]
    records = []
    for primitive_index, name in enumerate(names[:stage]):
        if stage == 4:
            start = primitive_index * 75
            metadata = {}
            num_waypoints = 75
            attach_step = 56 if name == "cluttered_pick" else 0
            release_step = 63 if name == "place_sequence" else None
        else:
            start = primitive_index * 75
            metadata = {"transition_start": start, "transition_end": start + 75}
            num_waypoints = 76
            attach_step = 57 if name == "cluttered_pick" else 0
            release_step = 64 if name == "place_sequence" else None
        moving_object = primitive_index // 2
        phase = {"attach_step": attach_step}
        if release_step is not None:
            phase["release_step"] = release_step
        records.append({
            "action": name,
            "num_waypoints": num_waypoints,
            "moving_objects": [moving_object],
            "attachment_phase": phase,
            **metadata,
        })
    return {
        "waypoints": waypoints,
        "moving_objects": list(range((stage + 1) // 2)),
        "sequence_actions": [record["action"] for record in records],
        "sequence_primitive_records": records,
    }


def _converter_reference(record, extractor, stage, trigger_steps):
    profile = historical_scrl_profile(record, stage)
    waypoints = [np.asarray(qpos, dtype=np.float64) for qpos in record["waypoints"]]
    if profile.append_final_hold:
        waypoints.append(waypoints[-1].copy())
    while len(waypoints) - 1 < 110:
        waypoints.append(waypoints[-1].copy())
    actions = []
    for index, (current, following) in enumerate(zip(waypoints, waypoints[1:])):
        action = np.clip(
            (extractor.robot_configuration(following)
             - extractor.robot_configuration(current)) / (DELTA_SCALE + 1e-8),
            -1.0,
            1.0,
        ).astype(np.float32)
        if trigger_steps[0] is not None and index >= trigger_steps[0]:
            action[3] = profile.close_value
        if trigger_steps[1] is not None and index >= trigger_steps[1]:
            action[3] = profile.open_value
        primitive = next((
            item for item in (record.get("sequence_primitive_records") or [])
            if int(item.get("transition_start", -1)) <= index
            < int(item.get("transition_end", -1))
        ), None)
        if primitive is not None:
            name = primitive["action"]
            if name in {"pick", "cluttered_pick", "move_align"}:
                action[3] = profile.close_value
            elif name == "align":
                action[3] = 1.0
            elif name in {"place", "place_sequence"}:
                release = primitive["attachment_phase"].get("release_step")
                if release is not None:
                    action[3] = (
                        profile.open_value
                        if index >= primitive["transition_start"] + release
                        else profile.close_value
                    )
        actions.append(action)
    return np.asarray(actions[:-1], dtype=np.float32)


class TD3BCPipelineTest(unittest.TestCase):
    def setUp(self):
        self.extractor = StretchGeometricStateExtractor((0, 1), (21, 28), 35)

    def test_state_is_27d_and_contains_attachment_identity(self):
        state = self.extractor.from_qpos(_qpos(), attached_object_ids=(1,))
        self.assertEqual(state.shape, (27,))
        np.testing.assert_array_equal(state[4:6], [0.0, 1.0])
        np.testing.assert_allclose(state[-7:], _qpos()[35:42])

    def test_pure_bc_and_td3bc_share_seeded_actor_initialization(self):
        torch.manual_seed(13)
        td3bc = GoalConditionedTD3BC(27, action_dim=4, max_action=1.0)
        torch.manual_seed(13)
        pure_bc = GoalConditionedBehaviorCloning(27, action_dim=4)
        for td3_parameter, bc_parameter in zip(
            td3bc.actor.parameters(), pure_bc.actor.parameters()
        ):
            torch.testing.assert_close(td3_parameter, bc_parameter, rtol=0, atol=0)

    def test_curriculum1_reconstruction_matches_scrl_length_and_hold(self):
        states, actions = reconstruct_scrl_trajectory(
            _curriculum1_record(), self.extractor, trigger_steps=(20, None)
        )
        self.assertEqual(states.shape, (110, 27))
        self.assertEqual(actions.shape, (109, 4))
        np.testing.assert_allclose(
            actions[74:], np.tile([0.0, 0.0, 0.0, -1.0], (35, 1))
        )
        np.testing.assert_allclose(
            states[74:], np.tile(states[74], (len(states) - 74, 1))
        )
        np.testing.assert_array_equal(states[74:, 4], 1.0)
        self.assertFalse(np.all(actions[:20, 3] == -1.0))
        np.testing.assert_array_equal(actions[20:, 3], -1.0)

    def test_all_curricula_match_historical_converter_actions_and_counts(self):
        expected_counts = {1: 109, 2: 149, 3: 224, 4: 299}
        for stage, expected_count in expected_counts.items():
            record = _curriculum1_record() if stage == 1 else _sequence_record(stage)
            triggers = (20, 120 if stage >= 2 else None)
            states, actions = reconstruct_scrl_trajectory(
                record,
                self.extractor,
                curriculum_stage=stage,
                trigger_steps=triggers,
            )
            reference = _converter_reference(record, self.extractor, stage, triggers)
            with self.subTest(stage=stage):
                self.assertEqual(actions.shape, (expected_count, 4))
                self.assertEqual(states.shape, (expected_count + 1, 27))
                for dimension in range(4):
                    np.testing.assert_allclose(actions[:, dimension], reference[:, dimension])
                source_waypoints = [
                    np.asarray(qpos, dtype=np.float64) for qpos in record["waypoints"]
                ]
                if stage == 4:
                    source_waypoints.append(source_waypoints[-1].copy())
                while len(source_waypoints) - 1 < 110:
                    source_waypoints.append(source_waypoints[-1].copy())
                expected_states = np.asarray([
                    self.extractor.from_qpos(qpos)
                    for qpos in source_waypoints[:expected_count + 1]
                ])
                np.testing.assert_allclose(states[:, :4], expected_states[:, :4])
                np.testing.assert_allclose(states[:, 6:], expected_states[:, 6:])
                np.testing.assert_allclose(
                    (states[1:, :3] - states[:-1, :3]) / DELTA_SCALE[:3],
                    actions[:, :3],
                    atol=1e-5,
                )

    def test_attachment_flags_follow_pick_and_release_metadata(self):
        expected = {
            2: ((57, 0, 1.0), (139, 0, 0.0)),
            3: ((57, 0, 1.0), (139, 0, 0.0), (207, 1, 1.0)),
            4: ((56, 0, 1.0), (138, 0, 0.0), (205, 1, 0.0),
                (206, 1, 1.0), (288, 1, 0.0)),
        }
        for stage, checks in expected.items():
            states, _ = reconstruct_scrl_trajectory(
                _sequence_record(stage),
                self.extractor,
                curriculum_stage=stage,
                trigger_steps=(20, 120),
            )
            for waypoint, object_index, value in checks:
                with self.subTest(stage=stage, waypoint=waypoint):
                    self.assertEqual(states[waypoint, 4 + object_index], value)

    def test_future_goal_rewards_terminals_and_alignment(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "trajectory.json"
            path.write_text(json.dumps({"trajectories": [_curriculum1_record()]}))
            dataset = load_goal_conditioned_json(
                path,
                self.extractor,
                seed=3,
                immediate_goal_probability=1.0,
                curriculum_stage=1,
                trigger_steps=(20, None),
            )
        self.assertEqual(dataset.observations.shape, (109, 27))
        self.assertEqual(dataset.policy_observations.shape, (109, 54))
        np.testing.assert_allclose(dataset.goals, dataset.next_observations)
        np.testing.assert_array_equal(dataset.rewards, 0.0)
        np.testing.assert_array_equal(dataset.terminals, 1.0)
        np.testing.assert_array_equal(dataset.future_offsets, 1.0)

    def test_physical_pkl_loader_preserves_transitions_and_boundaries(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            expected_actions = []
            for trajectory_index, length in enumerate((3, 3, 4)):
                states = np.stack([
                    self.extractor.from_qpos(_qpos(x=trajectory_index + step * 0.01))
                    for step in range(length + 1)
                ]).astype(np.float32)
                actions = np.zeros((length, 4), dtype=np.float32)
                actions[:, 0] = 0.25 + 0.1 * trajectory_index
                actions[:, 3] = -1.0
                payload = {
                    "format": "physical_curriculum1_contact_v1",
                    "geometric_states": states,
                    "actions": actions,
                    "final_pddl_success": True,
                }
                shard = root / f"shard_{trajectory_index}" / "trajectories"
                shard.mkdir(parents=True)
                with (shard / f"trajectory_{trajectory_index:06d}.pkl").open("wb") as handle:
                    pickle.dump(payload, handle)
                if length == 3:
                    expected_actions.append(actions)

            dataset = load_goal_conditioned_physical_pkls(
                root,
                seed=4,
                immediate_goal_probability=1.0,
                expected_transitions=3,
            )

        self.assertEqual(dataset.size, 6)
        np.testing.assert_allclose(dataset.actions, np.concatenate(expected_actions))
        np.testing.assert_allclose(dataset.next_observations[:-1:3], dataset.goals[:-1:3])
        np.testing.assert_array_equal(dataset.trajectory_indices[:, 0], [0, 0, 0, 1, 1, 1])
        np.testing.assert_array_equal(dataset.time_indices[:, 0], [0, 1, 2, 0, 1, 2])
        np.testing.assert_array_equal(dataset.trajectory_end_indices[:, 0], [2, 2, 2, 5, 5, 5])

    def test_physical_pkl_loader_rejects_state_action_misalignment(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "trajectory_000000.pkl"
            with path.open("wb") as handle:
                pickle.dump({
                    "geometric_states": np.zeros((3, 27), dtype=np.float32),
                    "actions": np.zeros((3, 4), dtype=np.float32),
                    "final_pddl_success": True,
                }, handle)
            with self.assertRaisesRegex(ValueError, "State/action alignment"):
                load_goal_conditioned_physical_pkls(path)

    def _two_trajectory_dataset(self):
        first = _curriculum1_record()
        second = _curriculum1_record()
        for waypoint in second["waypoints"]:
            waypoint[21] += 0.08
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "trajectories.json"
            path.write_text(json.dumps({"trajectories": [first, second]}))
            return load_goal_conditioned_json(
                path,
                self.extractor,
                seed=3,
                curriculum_stage=1,
                trigger_steps=(20, None),
            )

    def test_dynamic_goal_metadata_preserves_trajectory_boundaries(self):
        dataset = self._two_trajectory_dataset()
        self.assertEqual(dataset.size, 218)
        np.testing.assert_array_equal(dataset.trajectory_indices[:109], 0)
        np.testing.assert_array_equal(dataset.trajectory_indices[109:], 1)
        np.testing.assert_array_equal(dataset.time_indices[:109, 0], np.arange(109))
        np.testing.assert_array_equal(dataset.time_indices[109:, 0], np.arange(109))
        np.testing.assert_array_equal(dataset.trajectory_end_indices[:109], 108)
        np.testing.assert_array_equal(dataset.trajectory_end_indices[109:], 217)

        replay = DynamicFutureGoalReplayBuffer(
            dataset,
            np.zeros((1, 27), dtype=np.float32),
            np.ones((1, 27), dtype=np.float32),
            seed=9,
            device=torch.device("cpu"),
        )
        replay.sample_by_indices([0, 108, 109, 217])
        metadata = replay.last_sample_metadata
        self.assertTrue(np.all(metadata["goal_time_indices"] > metadata["time_indices"]))
        np.testing.assert_array_equal(
            metadata["trajectory_indices"],
            dataset.trajectory_indices[metadata["goal_transition_indices"], 0],
        )
        np.testing.assert_array_equal(metadata["goal_time_indices"][[1, 3]], 109)

    def test_dynamic_resampling_changes_goals_and_is_reproducible(self):
        dataset = self._two_trajectory_dataset()
        kwargs = dict(
            state_mean=np.zeros((1, 27), dtype=np.float32),
            state_std=np.ones((1, 27), dtype=np.float32),
            seed=17,
            device=torch.device("cpu"),
        )
        first = DynamicFutureGoalReplayBuffer(dataset, **kwargs)
        second = DynamicFutureGoalReplayBuffer(dataset, **kwargs)
        first_indices = []
        second_indices = []
        goals = []
        for _ in range(12):
            first.sample_by_indices([0])
            second.sample_by_indices([0])
            first_indices.append(first.last_sample_metadata["goal_time_indices"][0])
            second_indices.append(second.last_sample_metadata["goal_time_indices"][0])
            goals.append(first.last_sample_metadata["goals"][0])
        np.testing.assert_array_equal(first_indices, second_indices)
        self.assertGreater(len(set(first_indices)), 1)
        self.assertGreater(len({goal.tobytes() for goal in goals}), 1)

    def test_dynamic_reward_and_terminal_match_geometric_criterion(self):
        dataset = self._two_trajectory_dataset()
        achievement = GeometricGoalAchievement()
        replay = DynamicFutureGoalReplayBuffer(
            dataset,
            np.zeros((1, 27), dtype=np.float32),
            np.ones((1, 27), dtype=np.float32),
            achievement=achievement,
            seed=5,
            immediate_goal_probability=1.0,
            device=torch.device("cpu"),
        )
        _, _, _, rewards, not_done = replay.sample_by_indices([0, 50, 108, 109, 217])
        np.testing.assert_array_equal(rewards.numpy(), 0.0)
        np.testing.assert_array_equal(not_done.numpy(), 0.0)
        metadata = replay.last_sample_metadata
        np.testing.assert_array_equal(metadata["future_offsets"], 1)
        for transition, goal_transition, success in zip(
            metadata["transition_indices"],
            metadata["goal_transition_indices"],
            metadata["successes"],
        ):
            expected = achievement(
                dataset.next_observations[transition],
                dataset.next_observations[goal_transition],
                dataset.observations[transition],
            )
            self.assertEqual(success, expected)

    def test_goal_criterion_ignores_an_unchanged_object_and_container(self):
        source = self.extractor.from_qpos(_qpos())
        goal = source.copy()
        goal[0] += 0.01
        achieved = goal.copy()
        achieved[13:16] += 1.0
        achieved[-7:-4] += 1.0
        self.assertTrue(GeometricGoalAchievement()(achieved, goal, source))

    def test_object_centric_goal_uses_only_target_position_and_attachment(self):
        source = self.extractor.from_qpos(_qpos())
        goal = source.copy()
        achieved = source.copy()
        achieved[:4] += 1.0
        achieved[13:20] += 1.0
        achieved[20:27] += 1.0
        criterion = ObjectCentricGoalAchievement(position_threshold=0.03)
        self.assertTrue(criterion(achieved, goal, source))

        achieved[6] += 0.031
        self.assertFalse(criterion(achieved, goal, source))
        achieved[6] = goal[6]
        achieved[4] = 1.0
        self.assertFalse(criterion(achieved, goal, source))

    def test_dynamic_replay_uses_object_centric_goal_criterion(self):
        dataset = self._two_trajectory_dataset()
        criterion = ObjectCentricGoalAchievement(position_threshold=0.05)
        replay = DynamicFutureGoalReplayBuffer(
            dataset,
            np.zeros((1, 27), dtype=np.float32),
            np.ones((1, 27), dtype=np.float32),
            achievement=criterion,
            seed=5,
            immediate_goal_probability=1.0,
            device=torch.device("cpu"),
        )
        state, _, next_state, rewards, _ = replay.sample_by_indices([0, 50])
        self.assertEqual(state.shape[1], 54)
        self.assertEqual(next_state.shape[1], 54)
        np.testing.assert_array_equal(rewards.numpy(), 0.0)

    @staticmethod
    def _complete_c2_state(state, object0_offset=(0.0, 0.0, 0.0)):
        state = state.copy()
        state[4:6] = 0.0
        state[6:9] = state[20:23] + np.asarray(object0_offset, dtype=np.float32)
        state[8] = 0.778
        state[13:16] = [0.0, -0.55, 0.76]
        return state

    def test_hybrid_reward_goal_type_is_visible_and_accepts_container_region(self):
        source = self.extractor.from_qpos(_qpos())
        semantics = C2GoalSemantics()
        goal = self._complete_c2_state(source, (-0.08, 0.0, 0.0))
        achieved = self._complete_c2_state(source, (0.08, 0.0, 0.0))
        criterion = HybridC2GoalAchievement(position_threshold=0.03)

        self.assertTrue(semantics.final_placement_goal(goal))
        self.assertGreater(np.linalg.norm(goal[6:9] - achieved[6:9]), 0.03)
        self.assertTrue(criterion(achieved, goal, source))

        intermediate_goal = goal.copy()
        intermediate_goal[4] = 1.0
        self.assertFalse(semantics.final_placement_goal(intermediate_goal))
        self.assertFalse(criterion(achieved, intermediate_goal, source))

    def test_five_event_sampler_retains_all_categories_and_placement_onset(self):
        dataset = self._two_trajectory_dataset()
        # Install one unambiguous event of each type in the first trajectory.
        dataset.next_observations[5, 6] = dataset.observations[5, 6] + 0.03
        dataset.next_observations[10, 4] = 1.0
        dataset.verified_lift_event_flags[20] = True
        dataset.observations[30, 4] = 1.0
        dataset.next_observations[30, 4] = 0.0
        dataset.next_observations[40] = self._complete_c2_state(
            dataset.next_observations[40], (0.0, 0.0, 0.0)
        )
        dataset.observations[40, 6:9] = [0.0, -0.6, 0.76]
        dataset.observations[41] = dataset.next_observations[40]
        dataset.next_observations[41] = dataset.next_observations[40]

        replay = DynamicFutureGoalReplayBuffer(
            dataset,
            np.zeros((1, 27), dtype=np.float32),
            np.ones((1, 27), dtype=np.float32),
            achievement=HybridC2GoalAchievement(position_threshold=0.03),
            seed=23,
            event_focus_probability=1.0,
            event_sampling_mode="five_event",
            device=torch.device("cpu"),
        )
        replay.sample_by_indices([0] * 1000)
        metadata = replay.last_sample_metadata
        for key in (
            "goal_event_displacement",
            "goal_event_attachment_onset",
            "goal_event_lift_onset",
            "goal_event_release_onset",
            "goal_event_placement_onset",
        ):
            self.assertTrue(np.any(metadata[key]), key)
        placement_indices = metadata["goal_transition_indices"][
            metadata["goal_event_placement_onset"]
        ]
        np.testing.assert_array_equal(placement_indices, 40)

    def test_cross_trajectory_final_goal_preserves_source_context(self):
        dataset = self._two_trajectory_dataset()
        first_final = self._complete_c2_state(
            dataset.next_observations[108], (-0.08, 0.0, 0.0)
        )
        second_final = self._complete_c2_state(
            dataset.next_observations[217], (0.08, 0.0, 0.0)
        )
        dataset.next_observations[108] = first_final
        dataset.next_observations[217] = second_final
        dataset.trajectory_final_states[0] = first_final
        dataset.trajectory_final_states[1] = second_final

        kwargs = dict(
            dataset=dataset,
            state_mean=np.zeros((1, 27), dtype=np.float32),
            state_std=np.ones((1, 27), dtype=np.float32),
            seed=31,
            cross_trajectory_final_goal_probability=1.0,
            device=torch.device("cpu"),
        )
        original = DynamicFutureGoalReplayBuffer(
            achievement=ObjectCentricGoalAchievement(position_threshold=0.03),
            **kwargs,
        )
        hybrid = DynamicFutureGoalReplayBuffer(
            achievement=HybridC2GoalAchievement(position_threshold=0.03),
            **kwargs,
        )
        _, _, _, original_reward, _ = original.sample_by_indices([108])
        _, _, _, hybrid_reward, _ = hybrid.sample_by_indices([108])
        original_metadata = original.last_sample_metadata
        hybrid_metadata = hybrid.last_sample_metadata

        np.testing.assert_allclose(
            original_metadata["goals"], hybrid_metadata["goals"]
        )
        self.assertTrue(original_metadata["cross_trajectory_final_goal_used"][0])
        self.assertEqual(original_metadata["cross_trajectory_donor_indices"][0], 1)
        source_goal = original_metadata["sampled_future_states"][0]
        relabeled_goal = original_metadata["goals"][0]
        np.testing.assert_allclose(source_goal[:6], relabeled_goal[:6])
        np.testing.assert_allclose(source_goal[13:], relabeled_goal[13:])
        self.assertGreater(
            np.linalg.norm(source_goal[6:9] - relabeled_goal[6:9]), 0.03
        )
        self.assertTrue(C2GoalSemantics().final_placement_goal(relabeled_goal))
        self.assertEqual(float(original_reward[0]), -1.0)
        self.assertEqual(float(hybrid_reward[0]), 0.0)

    def test_event_focused_sampler_uses_same_trajectory_nonstationary_events(self):
        dataset = self._two_trajectory_dataset()
        dataset.verified_lift_event_flags[60] = True
        replay = DynamicFutureGoalReplayBuffer(
            dataset,
            np.zeros((1, 27), dtype=np.float32),
            np.ones((1, 27), dtype=np.float32),
            achievement=ObjectCentricGoalAchievement(position_threshold=0.03),
            seed=11,
            event_focus_probability=1.0,
            event_displacement_threshold=0.02,
            target_object_index=0,
            device=torch.device("cpu"),
        )
        replay.sample_by_indices([0] * 64)
        metadata = replay.last_sample_metadata
        self.assertTrue(np.all(metadata["event_focus_requested"]))
        self.assertTrue(np.all(metadata["event_focus_used"]))
        self.assertTrue(np.all(
            metadata["goal_event_displacement"]
            | metadata["goal_event_attachment_onset"]
            | metadata["goal_event_lift_onset"]
        ))
        np.testing.assert_array_equal(metadata["trajectory_indices"], 0)

        replay.sample_by_indices([108])
        metadata = replay.last_sample_metadata
        self.assertTrue(metadata["event_focus_requested"][0])
        self.assertFalse(metadata["event_focus_used"][0])

    def test_physical_loader_records_verified_lift_onset_only(self):
        with tempfile.TemporaryDirectory() as directory:
            states = np.stack([
                self.extractor.from_qpos(_qpos(step=step)) for step in range(4)
            ]).astype(np.float32)
            payload = {
                "geometric_states": states,
                "actions": np.zeros((3, 4), dtype=np.float32),
                "diagnostics": [
                    {"object_lifted": False},
                    {"object_lifted": False},
                    {"object_lifted": True},
                    {"object_lifted": True},
                ],
                "final_pddl_success": True,
            }
            path = Path(directory) / "trajectory_000000.pkl"
            with path.open("wb") as handle:
                pickle.dump(payload, handle)
            dataset = load_goal_conditioned_physical_pkls(path)
        np.testing.assert_array_equal(
            dataset.verified_lift_event_flags[:, 0], [False, True, False]
        )

    def test_actor_critic_update_is_finite_and_checkpoint_restores_step(self):
        replay = ReplayBuffer(54, 4, max_size=32)
        rng = np.random.RandomState(0)
        for _ in range(32):
            replay.add(
                rng.randn(54),
                np.tanh(rng.randn(4)),
                rng.randn(54),
                float(rng.choice([-1.0, 0.0])),
                float(rng.choice([0.0, 1.0])),
            )
        core = GoalConditionedTD3BC(27, max_action=1.0)
        policy = TD3BCMetricsAdapter(core)
        first = policy.train(replay, batch_size=8)
        second = policy.train(replay, batch_size=8)
        self.assertTrue(all(np.isfinite(value) for value in first.values()))
        self.assertTrue(all(np.isfinite(value) for value in second.values()))
        self.assertEqual(core.actor.l1.in_features, 54)
        self.assertEqual(core.critic.l1.in_features, 58)
        self.assertTrue(all(
            parameter.grad is None or torch.isfinite(parameter.grad).all()
            for parameter in core.actor.parameters()
        ))

        with tempfile.TemporaryDirectory() as directory:
            prefix = str(Path(directory) / "checkpoint")
            core.save(prefix)
            restored = GoalConditionedTD3BC(27, max_action=1.0)
            restored.load(prefix)
            self.assertEqual(restored.total_it, core.total_it)
            np.testing.assert_allclose(
                restored.select_action(np.zeros(54, dtype=np.float32)),
                core.select_action(np.zeros(54, dtype=np.float32)),
            )


if __name__ == "__main__":
    unittest.main()
