"""Goal-conditioned TD3+BC data from planner JSON or physical rollouts."""

import json
import pickle
from dataclasses import dataclass
from pathlib import Path
from typing import Iterator, List, Mapping, Optional, Tuple

import numpy as np
import torch


DELTA_SCALE = np.asarray([0.017, 0.015, 0.015, 0.05], dtype=np.float32)


@dataclass(frozen=True)
class HistoricalSCRLConversionProfile:
    """Dataset-generation settings used by the historical SCRL curricula."""

    curriculum_stage: int
    append_final_hold: bool
    close_value: float
    open_value: float = 0.1


def historical_scrl_profile(record: Mapping, curriculum_stage: int = None):
    if curriculum_stage is None:
        actions = record.get("sequence_actions") or []
        primitives = record.get("sequence_primitive_records") or []
        curriculum_stage = len(actions) or len(primitives)
    if curriculum_stage not in (1, 2, 3, 4):
        raise ValueError(
            "Cannot infer historical SCRL curriculum stage; pass curriculum_stage=1..4"
        )
    # Curriculum 4 predates --no-final-hold and used the earlier -0.1 close value.
    return HistoricalSCRLConversionProfile(
        curriculum_stage=curriculum_stage,
        append_final_hold=curriculum_stage == 4,
        close_value=-0.1 if curriculum_stage == 4 else -1.0,
    )


@dataclass(frozen=True)
class GoalTolerances:
    """Physically interpretable tolerances for waypoint-state goals."""

    base_x: float = 0.017
    lift: float = 0.015
    arm_extension: float = 0.015
    gripper_aperture: float = 0.01
    object_position: float = 0.015
    object_orientation_radians: float = np.deg2rad(10.0)
    object_relevance_position: float = 0.002
    object_relevance_orientation_radians: float = np.deg2rad(2.0)


class GeometricGoalAchievement:
    """Match a future waypoint without constraining unchanged scene objects."""

    def __init__(self, num_objects: int = 2, tolerances: GoalTolerances = None):
        self.num_objects = int(num_objects)
        self.tolerances = tolerances or GoalTolerances()
        self.state_dim = 11 + 8 * self.num_objects

    @staticmethod
    def _quat_angle(a: np.ndarray, b: np.ndarray) -> float:
        a = a / max(float(np.linalg.norm(a)), 1e-8)
        b = b / max(float(np.linalg.norm(b)), 1e-8)
        cosine = float(np.clip(abs(np.dot(a, b)), 0.0, 1.0))
        return 2.0 * float(np.arccos(cosine))

    def __call__(self, achieved: np.ndarray, goal: np.ndarray, source: np.ndarray) -> bool:
        achieved = np.asarray(achieved, dtype=np.float32).reshape(-1)
        goal = np.asarray(goal, dtype=np.float32).reshape(-1)
        source = np.asarray(source, dtype=np.float32).reshape(-1)
        if any(x.shape != (self.state_dim,) for x in (achieved, goal, source)):
            raise ValueError(f"Expected three {self.state_dim}-D geometric states")

        robot_tol = np.asarray([
            self.tolerances.base_x,
            self.tolerances.lift,
            self.tolerances.arm_extension,
            self.tolerances.gripper_aperture,
        ])
        if np.any(np.abs(achieved[:4] - goal[:4]) > robot_tol):
            return False

        attachment_slice = slice(4, 4 + self.num_objects)
        achieved_attachment = achieved[attachment_slice] >= 0.5
        goal_attachment = goal[attachment_slice] >= 0.5
        source_attachment = source[attachment_slice] >= 0.5
        if not np.array_equal(achieved_attachment, goal_attachment):
            return False

        object_start = 4 + self.num_objects
        for object_index in range(self.num_objects):
            start = object_start + 7 * object_index
            source_pose = source[start:start + 7]
            goal_pose = goal[start:start + 7]
            relevant = (
                np.linalg.norm(goal_pose[:3] - source_pose[:3])
                > self.tolerances.object_relevance_position
                or self._quat_angle(goal_pose[3:7], source_pose[3:7])
                > self.tolerances.object_relevance_orientation_radians
                or source_attachment[object_index] != goal_attachment[object_index]
            )
            if not relevant:
                continue
            achieved_pose = achieved[start:start + 7]
            if (
                np.linalg.norm(achieved_pose[:3] - goal_pose[:3])
                > self.tolerances.object_position
                or self._quat_angle(achieved_pose[3:7], goal_pose[3:7])
                > self.tolerances.object_orientation_radians
            ):
                return False
        return True


class ObjectCentricGoalAchievement:
    """Match only a target object's position and persistent attachment state."""

    def __init__(
        self,
        num_objects: int = 2,
        target_object_index: int = 0,
        position_threshold: float = 0.03,
    ):
        self.num_objects = int(num_objects)
        self.target_object_index = int(target_object_index)
        self.position_threshold = float(position_threshold)
        if not 0 <= self.target_object_index < self.num_objects:
            raise ValueError("target_object_index is outside the geometric state")
        if self.position_threshold <= 0:
            raise ValueError("position_threshold must be positive")
        self.state_dim = 11 + 8 * self.num_objects

    def __call__(self, achieved: np.ndarray, goal: np.ndarray, source: np.ndarray) -> bool:
        achieved = np.asarray(achieved, dtype=np.float32).reshape(-1)
        goal = np.asarray(goal, dtype=np.float32).reshape(-1)
        source = np.asarray(source, dtype=np.float32).reshape(-1)
        if any(x.shape != (self.state_dim,) for x in (achieved, goal, source)):
            raise ValueError(f"Expected three {self.state_dim}-D geometric states")

        attachment_index = 4 + self.target_object_index
        attachment_matches = (
            achieved[attachment_index] >= 0.5
        ) == (
            goal[attachment_index] >= 0.5
        )
        object_start = 4 + self.num_objects + 7 * self.target_object_index
        position_error = np.linalg.norm(
            achieved[object_start:object_start + 3]
            - goal[object_start:object_start + 3]
        )
        return bool(
            attachment_matches and position_error <= self.position_threshold
        )


@dataclass(frozen=True)
class C2PlacementGeometry:
    """P1-compatible geometry expressible by the existing 27-D state."""

    container_safe_half_x: float = 0.13
    container_safe_half_y: float = 0.09
    placed_object_z: float = 0.778
    placed_object_z_tolerance: float = 0.08
    table_object_x_half: float = 0.24
    table_object_y_center: float = -0.55
    table_object_y_half: float = 0.07
    table_object_z: float = 0.76
    table_object_z_tolerance: float = 0.08


class C2GoalSemantics:
    """Classify complete C2 placement goals using only critic-visible features.

    Attachment flags are the 27-D representation's possession signal. They are
    used as the geometric proxy for PDDL ``handempty``; a dataset diagnostic
    checks this proxy against the simulator predicate before training.
    """

    def __init__(self, num_objects: int = 2, geometry: C2PlacementGeometry = None):
        if int(num_objects) != 2:
            raise ValueError("C2 placement semantics require exactly two objects")
        self.num_objects = 2
        self.state_dim = 27
        self.geometry = geometry or C2PlacementGeometry()

    def components(self, states: np.ndarray) -> Mapping[str, np.ndarray]:
        states = np.asarray(states, dtype=np.float32)
        scalar = states.ndim == 1
        states = np.atleast_2d(states)
        if states.shape[1] != self.state_dim:
            raise ValueError(f"Expected states with final dimension {self.state_dim}")

        object0 = states[:, 6:9]
        object1 = states[:, 13:16]
        container = states[:, 20:23]
        geometry = self.geometry
        object0_inside = (
            (np.abs(object0[:, 0] - container[:, 0]) <= geometry.container_safe_half_x)
            & (np.abs(object0[:, 1] - container[:, 1]) <= geometry.container_safe_half_y)
            & (np.abs(object0[:, 2] - geometry.placed_object_z)
               <= geometry.placed_object_z_tolerance)
        )
        object1_inside_xy = (
            (np.abs(object1[:, 0] - container[:, 0]) <= geometry.container_safe_half_x)
            & (np.abs(object1[:, 1] - container[:, 1]) <= geometry.container_safe_half_y)
        )
        object1_on_table = (
            (np.abs(object1[:, 0]) <= geometry.table_object_x_half)
            & (np.abs(object1[:, 1] - geometry.table_object_y_center)
               <= geometry.table_object_y_half)
            & (np.abs(object1[:, 2] - geometry.table_object_z)
               <= geometry.table_object_z_tolerance)
            & ~object1_inside_xy
        )
        handempty_proxy = np.all(states[:, 4:6] < 0.5, axis=1)
        result = {
            "object0_in_container0": object0_inside,
            "object1_on_table": object1_on_table,
            "handempty_proxy": handempty_proxy,
        }
        if scalar:
            return {key: bool(value[0]) for key, value in result.items()}
        return result

    def final_placement_goal(self, states: np.ndarray) -> np.ndarray:
        components = self.components(states)
        return (
            components["object0_in_container0"]
            & components["object1_on_table"]
            & components["handempty_proxy"]
        )


class HybridC2GoalAchievement:
    """Use object matching for intermediate goals and P1 geometry for placement."""

    def __init__(
        self,
        num_objects: int = 2,
        target_object_index: int = 0,
        position_threshold: float = 0.03,
        goal_semantics: C2GoalSemantics = None,
    ):
        self.num_objects = int(num_objects)
        self.state_dim = 11 + 8 * self.num_objects
        self.intermediate_achievement = ObjectCentricGoalAchievement(
            num_objects=num_objects,
            target_object_index=target_object_index,
            position_threshold=position_threshold,
        )
        self.goal_semantics = goal_semantics or C2GoalSemantics(num_objects)

    def is_final_placement_goal(self, goal: np.ndarray) -> bool:
        return bool(self.goal_semantics.final_placement_goal(goal))

    def __call__(self, achieved: np.ndarray, goal: np.ndarray, source: np.ndarray) -> bool:
        if not self.is_final_placement_goal(goal):
            return self.intermediate_achievement(achieved, goal, source)
        # Accept any valid released placement, not only the demonstration point.
        return bool(self.goal_semantics.final_placement_goal(achieved))


@dataclass
class GoalConditionedTransitionDataset:
    observations: np.ndarray
    goals: np.ndarray
    actions: np.ndarray
    next_observations: np.ndarray
    rewards: np.ndarray
    terminals: np.ndarray
    future_offsets: np.ndarray
    trajectory_indices: np.ndarray
    time_indices: np.ndarray
    trajectory_end_indices: np.ndarray
    trajectory_initial_states: np.ndarray
    trajectory_final_states: np.ndarray
    verified_lift_event_flags: np.ndarray

    def validate(self):
        n = len(self.observations)
        arrays = (
            self.goals,
            self.actions,
            self.next_observations,
            self.rewards,
            self.terminals,
            self.future_offsets,
            self.trajectory_indices,
            self.time_indices,
            self.trajectory_end_indices,
            self.verified_lift_event_flags,
        )
        if n == 0 or any(len(array) != n for array in arrays):
            raise ValueError("Transition arrays must have the same non-zero length")
        if self.observations.shape != self.goals.shape:
            raise ValueError("States and goals must use the same representation")
        if self.observations.shape != self.next_observations.shape:
            raise ValueError("State and next-state shapes do not match")
        if self.actions.shape != (n, 4):
            raise ValueError(f"Expected actions with shape ({n}, 4)")
        for array in (
            self.rewards,
            self.terminals,
            self.future_offsets,
            self.trajectory_indices,
            self.time_indices,
            self.trajectory_end_indices,
            self.verified_lift_event_flags,
        ):
            if array.shape != (n, 1):
                raise ValueError("Per-transition metadata must have shape (N, 1)")
        indices = np.arange(n, dtype=np.int64)
        ends = self.trajectory_end_indices[:, 0].astype(np.int64)
        if np.any(ends < indices) or np.any(ends >= n):
            raise ValueError("Trajectory end indices must contain each transition")
        trajectory_ids = self.trajectory_indices[:, 0].astype(np.int64)
        if np.any(trajectory_ids[ends] != trajectory_ids):
            raise ValueError("Trajectory end indices cross trajectory boundaries")
        finite_arrays = (
            self.observations,
            *arrays,
            self.trajectory_initial_states,
            self.trajectory_final_states,
        )
        if not all(np.all(np.isfinite(array)) for array in finite_arrays):
            raise ValueError("Transition dataset contains non-finite values")
        return self

    @property
    def size(self) -> int:
        return len(self.observations)

    @property
    def state_dim(self) -> int:
        return self.observations.shape[1]

    @property
    def policy_observations(self) -> np.ndarray:
        return np.concatenate([self.observations, self.goals], axis=1)

    @property
    def policy_next_observations(self) -> np.ndarray:
        return np.concatenate([self.next_observations, self.goals], axis=1)

    def normalize_states(self, mean=None, std=None, eps: float = 1e-3):
        if (mean is None) != (std is None):
            raise ValueError("mean and std must both be supplied or both omitted")
        if mean is None:
            mean = self.observations.mean(0, keepdims=True)
            std = self.observations.std(0, keepdims=True) + eps
        else:
            mean = np.asarray(mean, dtype=np.float32).reshape(1, -1)
            std = np.asarray(std, dtype=np.float32).reshape(1, -1)
            if mean.shape != (1, self.state_dim) or std.shape != mean.shape:
                raise ValueError("Normalization statistics have incompatible shapes")
            if np.any(std <= 0):
                raise ValueError("Normalization standard deviations must be positive")
        self.observations = (self.observations - mean) / std
        self.next_observations = (self.next_observations - mean) / std
        self.goals = (self.goals - mean) / std
        return mean.astype(np.float32), std.astype(np.float32)

    def load_replay_buffer(self, replay_buffer):
        replay_buffer.state = self.policy_observations
        replay_buffer.action = self.actions
        replay_buffer.next_state = self.policy_next_observations
        replay_buffer.reward = self.rewards
        replay_buffer.not_done = 1.0 - self.terminals
        replay_buffer.size = self.size
        replay_buffer.ptr = self.size % replay_buffer.max_size

    def diagnostics(self) -> dict:
        return {
            "dataset/transitions": self.size,
            "dataset/reward_zero_fraction": float(np.mean(self.rewards == 0.0)),
            "dataset/reward_minus_one_fraction": float(np.mean(self.rewards == -1.0)),
            "dataset/terminal_fraction": float(np.mean(self.terminals)),
            "dataset/future_offset_mean": float(np.mean(self.future_offsets)),
            "dataset/future_offset_max": int(np.max(self.future_offsets)),
        }


class DynamicFutureGoalReplayBuffer:
    """Relabel each sampled transition with a same-trajectory future state."""

    def __init__(
        self,
        dataset: GoalConditionedTransitionDataset,
        state_mean,
        state_std,
        *,
        achievement: GeometricGoalAchievement = None,
        seed: int = 0,
        immediate_goal_probability: float = 0.0,
        event_focus_probability: float = 0.0,
        event_displacement_threshold: float = 0.02,
        event_lift_height_threshold: float = 0.85,
        event_sampling_mode: str = "legacy_three_event",
        event_category_weights: Mapping[str, float] = None,
        cross_trajectory_final_goal_probability: float = 0.0,
        target_object_index: int = 0,
        device=None,
    ):
        if not 0.0 <= immediate_goal_probability <= 1.0:
            raise ValueError("immediate_goal_probability must be in [0, 1]")
        if not 0.0 <= event_focus_probability <= 1.0:
            raise ValueError("event_focus_probability must be in [0, 1]")
        if event_displacement_threshold <= 0:
            raise ValueError("event_displacement_threshold must be positive")
        if event_lift_height_threshold <= 0:
            raise ValueError("event_lift_height_threshold must be positive")
        if event_sampling_mode not in ("legacy_three_event", "five_event"):
            raise ValueError("event_sampling_mode must be legacy_three_event or five_event")
        if not 0.0 <= cross_trajectory_final_goal_probability <= 1.0:
            raise ValueError(
                "cross_trajectory_final_goal_probability must be in [0, 1]"
            )
        dataset.validate()
        self.observations = dataset.observations
        self.actions = dataset.actions
        self.next_observations = dataset.next_observations
        self.trajectory_indices = dataset.trajectory_indices[:, 0].astype(np.int64)
        self.time_indices = dataset.time_indices[:, 0].astype(np.int64)
        self.trajectory_end_indices = (
            dataset.trajectory_end_indices[:, 0].astype(np.int64)
        )
        self.verified_lift_event_flags = (
            dataset.verified_lift_event_flags[:, 0].astype(np.bool_)
        )
        self.mean = np.asarray(state_mean, dtype=np.float32).reshape(1, -1)
        self.std = np.asarray(state_std, dtype=np.float32).reshape(1, -1)
        if self.mean.shape != (1, dataset.state_dim) or self.std.shape != self.mean.shape:
            raise ValueError("Normalization statistics have incompatible shapes")
        if np.any(self.std <= 0):
            raise ValueError("Normalization standard deviations must be positive")
        self.achievement = achievement or GeometricGoalAchievement(
            num_objects=(dataset.state_dim - 11) // 8
        )
        self.immediate_goal_probability = float(immediate_goal_probability)
        self.event_focus_probability = float(event_focus_probability)
        self.event_displacement_threshold = float(event_displacement_threshold)
        self.event_lift_height_threshold = float(event_lift_height_threshold)
        self.event_sampling_mode = event_sampling_mode
        default_weights = {
            "displacement": 1.0,
            "attachment": 1.0,
            "lift": 1.0,
            "release": 1.0,
            "placement": 1.0,
        }
        self.event_category_weights = default_weights.copy()
        if event_category_weights is not None:
            unknown = set(event_category_weights) - set(default_weights)
            if unknown:
                raise ValueError(f"Unknown event category weights: {sorted(unknown)}")
            self.event_category_weights.update({
                key: float(value) for key, value in event_category_weights.items()
            })
        if any(value < 0 for value in self.event_category_weights.values()):
            raise ValueError("Event category weights must be non-negative")
        self.goal_semantics = getattr(
            self.achievement,
            "goal_semantics",
            C2GoalSemantics(num_objects=(dataset.state_dim - 11) // 8),
        )
        self.cross_trajectory_final_goal_probability = float(
            cross_trajectory_final_goal_probability
        )
        self.trajectory_final_states = np.asarray(
            dataset.trajectory_final_states, dtype=np.float32
        )
        self.compatible_final_goal_indices = np.flatnonzero(
            self.goal_semantics.final_placement_goal(self.trajectory_final_states)
        )
        if (
            self.cross_trajectory_final_goal_probability > 0.0
            and self.compatible_final_goal_indices.size < 2
        ):
            raise ValueError(
                "Cross-trajectory final-goal relabeling requires at least two "
                "P1-compatible trajectory endpoints"
            )
        self.target_object_index = int(target_object_index)
        if not 0 <= self.target_object_index < self.achievement.num_objects:
            raise ValueError("target_object_index is outside the geometric state")
        self.rng = np.random.RandomState(seed)
        self.size = dataset.size
        self.device = device or torch.device(
            "cuda" if torch.cuda.is_available() else "cpu"
        )
        self.last_sample_metadata = None

    def _sample_numpy(self, transition_indices):
        transition_indices = np.asarray(transition_indices, dtype=np.int64).reshape(-1)
        if np.any(transition_indices < 0) or np.any(transition_indices >= self.size):
            raise IndexError("Transition index is outside the replay buffer")

        maximum_offsets = self.trajectory_end_indices[transition_indices] - transition_indices + 1
        immediate = self.rng.rand(len(transition_indices)) < self.immediate_goal_probability
        offsets = np.ones(len(transition_indices), dtype=np.int64)
        for index, maximum in enumerate(maximum_offsets):
            if not immediate[index]:
                offsets[index] = self.rng.randint(1, int(maximum) + 1)
        goal_transition_indices = transition_indices + offsets - 1

        event_requested = np.zeros(len(transition_indices), dtype=np.bool_)
        event_used = np.zeros(len(transition_indices), dtype=np.bool_)
        selected_event_category = np.full(
            len(transition_indices), "uniform", dtype="<U16"
        )
        if self.event_focus_probability > 0.0:
            event_requested = (
                self.rng.rand(len(transition_indices)) < self.event_focus_probability
            )
            attachment_index = 4 + self.target_object_index
            object_start = (
                4 + self.achievement.num_objects + 7 * self.target_object_index
            )
            for batch_index in np.flatnonzero(event_requested):
                transition = transition_indices[batch_index]
                candidates = np.arange(
                    transition,
                    self.trajectory_end_indices[transition] + 1,
                    dtype=np.int64,
                )
                source_position = self.observations[
                    transition, object_start:object_start + 3
                ]
                candidate_positions = self.next_observations[
                    candidates, object_start:object_start + 3
                ]
                displacement = np.linalg.norm(
                    candidate_positions - source_position, axis=1
                )
                incoming_motion = np.linalg.norm(
                    candidate_positions
                    - self.observations[candidates, object_start:object_start + 3],
                    axis=1,
                ) > 1e-6
                displaced = (
                    displacement > self.event_displacement_threshold
                ) & incoming_motion
                attachment_onset = (
                    self.observations[candidates, attachment_index] < 0.5
                ) & (
                    self.next_observations[candidates, attachment_index] >= 0.5
                )
                verified_lift_onset = self.verified_lift_event_flags[candidates]
                lifted_before = (
                    (self.observations[candidates, attachment_index] >= 0.5)
                    & (self.observations[candidates, object_start + 2]
                       >= self.event_lift_height_threshold)
                )
                lifted_after = (
                    (self.next_observations[candidates, attachment_index] >= 0.5)
                    & (self.next_observations[candidates, object_start + 2]
                       >= self.event_lift_height_threshold)
                )
                geometric_lift_onset = (~lifted_before) & lifted_after
                lifted_onset = (
                    verified_lift_onset
                    if self.event_sampling_mode == "legacy_three_event"
                    else (verified_lift_onset | geometric_lift_onset)
                )
                release_onset = (
                    self.observations[candidates, attachment_index] >= 0.5
                ) & (
                    self.next_observations[candidates, attachment_index] < 0.5
                )
                placement_onset = (
                    ~self.goal_semantics.final_placement_goal(
                        self.observations[candidates]
                    )
                ) & self.goal_semantics.final_placement_goal(
                    self.next_observations[candidates]
                )
                if self.event_sampling_mode == "legacy_three_event":
                    event_candidates = candidates[
                        displaced | attachment_onset | lifted_onset
                    ]
                    category = "legacy_union"
                else:
                    masks = {
                        "displacement": displaced,
                        "attachment": attachment_onset,
                        "lift": lifted_onset,
                        "release": release_onset,
                        "placement": placement_onset,
                    }
                    available = [
                        name for name, mask in masks.items()
                        if np.any(mask) and self.event_category_weights[name] > 0.0
                    ]
                    if available:
                        weights = np.asarray([
                            self.event_category_weights[name] for name in available
                        ], dtype=np.float64)
                        category = self.rng.choice(
                            available, p=weights / np.sum(weights)
                        )
                        event_candidates = candidates[masks[category]]
                    else:
                        event_candidates = np.empty(0, dtype=np.int64)
                        category = "fallback"
                if event_candidates.size:
                    goal_transition_indices[batch_index] = self.rng.choice(
                        event_candidates
                    )
                    offsets[batch_index] = (
                        goal_transition_indices[batch_index] - transition + 1
                    )
                    event_used[batch_index] = True
                    selected_event_category[batch_index] = category
                elif event_requested[batch_index]:
                    selected_event_category[batch_index] = "fallback"

        source = self.observations[transition_indices]
        next_state = self.next_observations[transition_indices]
        sampled_future_states = self.next_observations[goal_transition_indices]
        goals = sampled_future_states.copy()
        cross_relabel_requested = np.zeros(len(transition_indices), dtype=np.bool_)
        cross_relabel_used = np.zeros(len(transition_indices), dtype=np.bool_)
        cross_donor_trajectory_indices = np.full(
            len(transition_indices), -1, dtype=np.int64
        )
        source_goal_is_final = self.goal_semantics.final_placement_goal(goals)
        if self.cross_trajectory_final_goal_probability > 0.0:
            cross_relabel_requested = source_goal_is_final & (
                self.rng.rand(len(transition_indices))
                < self.cross_trajectory_final_goal_probability
            )
            for batch_index in np.flatnonzero(cross_relabel_requested):
                source_trajectory = self.trajectory_indices[
                    transition_indices[batch_index]
                ]
                donors = self.compatible_final_goal_indices[
                    self.compatible_final_goal_indices != source_trajectory
                ]
                if not donors.size:
                    continue
                donor_trajectory = int(self.rng.choice(donors))
                donor = self.trajectory_final_states[donor_trajectory]
                donor_relative_position = donor[6:9] - donor[20:23]
                goals[batch_index, 6:9] = (
                    goals[batch_index, 20:23] + donor_relative_position
                )
                goals[batch_index, 9:13] = donor[9:13]
                if not self.goal_semantics.final_placement_goal(goals[batch_index]):
                    raise ValueError(
                        "Cross-trajectory relabeling produced an invalid P1 goal"
                    )
                cross_relabel_used[batch_index] = True
                cross_donor_trajectory_indices[batch_index] = donor_trajectory
        attachment_index = 4 + self.target_object_index
        object_start = 4 + self.achievement.num_objects + 7 * self.target_object_index
        goal_displacement = np.linalg.norm(
            sampled_future_states[:, object_start:object_start + 3]
            - source[:, object_start:object_start + 3],
            axis=1,
        )
        goal_incoming_motion = np.linalg.norm(
            goals[:, object_start:object_start + 3]
            - self.observations[
                goal_transition_indices, object_start:object_start + 3
            ],
            axis=1,
        ) > 1e-6
        goal_attachment_onset = (
            self.observations[goal_transition_indices, attachment_index] < 0.5
        ) & (
            self.next_observations[goal_transition_indices, attachment_index] >= 0.5
        )
        if self.event_sampling_mode == "legacy_three_event":
            goal_lift_onset = self.verified_lift_event_flags[goal_transition_indices]
        else:
            goal_lift_before = (
                (self.observations[goal_transition_indices, attachment_index] >= 0.5)
                & (self.observations[goal_transition_indices, object_start + 2]
                   >= self.event_lift_height_threshold)
            )
            goal_lift_after = (
                (self.next_observations[goal_transition_indices, attachment_index] >= 0.5)
                & (self.next_observations[goal_transition_indices, object_start + 2]
                   >= self.event_lift_height_threshold)
            )
            goal_lift_onset = (
                self.verified_lift_event_flags[goal_transition_indices]
                | ((~goal_lift_before) & goal_lift_after)
            )
        goal_release_onset = (
            self.observations[goal_transition_indices, attachment_index] >= 0.5
        ) & (
            self.next_observations[goal_transition_indices, attachment_index] < 0.5
        )
        goal_placement_onset = (
            ~self.goal_semantics.final_placement_goal(
                self.observations[goal_transition_indices]
            )
        ) & self.goal_semantics.final_placement_goal(sampled_future_states)
        goal_is_final_placement = self.goal_semantics.final_placement_goal(goals)
        successes = np.asarray([
            self.achievement(achieved, goal, initial)
            for achieved, goal, initial in zip(next_state, goals, source)
        ], dtype=np.bool_)
        episode_ends = transition_indices == self.trajectory_end_indices[transition_indices]
        terminals = successes | episode_ends
        rewards = np.where(successes, 0.0, -1.0).astype(np.float32)[:, None]
        not_done = (~terminals).astype(np.float32)[:, None]

        normalized_source = (source - self.mean) / self.std
        normalized_next = (next_state - self.mean) / self.std
        normalized_goals = (goals - self.mean) / self.std
        policy_state = np.concatenate([normalized_source, normalized_goals], axis=1)
        policy_next_state = np.concatenate([normalized_next, normalized_goals], axis=1)
        self.last_sample_metadata = {
            "transition_indices": transition_indices.copy(),
            "trajectory_indices": self.trajectory_indices[transition_indices].copy(),
            "time_indices": self.time_indices[transition_indices].copy(),
            "goal_transition_indices": goal_transition_indices.copy(),
            "goal_time_indices": (self.time_indices[goal_transition_indices] + 1).copy(),
            "future_offsets": offsets.copy(),
            "goals": goals.copy(),
            "sampled_future_states": sampled_future_states.copy(),
            "successes": successes.copy(),
            "terminals": terminals.copy(),
            "event_focus_requested": event_requested.copy(),
            "event_focus_used": event_used.copy(),
            "selected_event_category": selected_event_category.copy(),
            "goal_event_displacement": (
                (goal_displacement > self.event_displacement_threshold)
                & goal_incoming_motion
            ).copy(),
            "goal_event_attachment_onset": goal_attachment_onset.copy(),
            "goal_event_lift_onset": goal_lift_onset.copy(),
            "goal_event_release_onset": goal_release_onset.copy(),
            "goal_event_placement_onset": goal_placement_onset.copy(),
            "goal_is_final_placement": goal_is_final_placement.copy(),
            "cross_trajectory_final_goal_requested": cross_relabel_requested.copy(),
            "cross_trajectory_final_goal_used": cross_relabel_used.copy(),
            "cross_trajectory_donor_indices": cross_donor_trajectory_indices.copy(),
        }
        return (
            policy_state.astype(np.float32),
            self.actions[transition_indices].astype(np.float32),
            policy_next_state.astype(np.float32),
            rewards,
            not_done,
        )

    def sample_by_indices(self, transition_indices):
        """Sample specified transitions; intended for validation and diagnostics."""
        arrays = self._sample_numpy(transition_indices)
        return tuple(torch.as_tensor(array, device=self.device) for array in arrays)

    def sample(self, batch_size):
        indices = self.rng.randint(0, self.size, size=batch_size)
        return self.sample_by_indices(indices)


def iter_json_trajectories(path, chunk_size: int = 1024 * 1024) -> Iterator[Mapping]:
    """Stream records from the top-level `trajectories` array using stdlib JSON."""
    decoder = json.JSONDecoder()
    with Path(path).open("r") as handle:
        buffer = ""
        while '"trajectories"' not in buffer:
            chunk = handle.read(chunk_size)
            if not chunk:
                raise ValueError("JSON does not contain a trajectories array")
            buffer += chunk
        key_index = buffer.index('"trajectories"')
        array_index = buffer.find("[", key_index)
        while array_index < 0:
            chunk = handle.read(chunk_size)
            if not chunk:
                raise ValueError("Malformed trajectories array")
            buffer += chunk
            array_index = buffer.find("[", key_index)
        buffer = buffer[array_index + 1:]

        while True:
            buffer = buffer.lstrip()
            if buffer.startswith(","):
                buffer = buffer[1:].lstrip()
            if buffer.startswith("]"):
                return
            try:
                record, end = decoder.raw_decode(buffer)
            except json.JSONDecodeError:
                chunk = handle.read(chunk_size)
                if not chunk:
                    raise ValueError("Unexpected end of trajectory JSON")
                buffer += chunk
                continue
            yield record
            buffer = buffer[end:]


def _primitive_intervals(record: Mapping) -> List[Tuple[int, int, Mapping]]:
    primitives = record.get("sequence_primitive_records") or []
    if not primitives:
        return [(0, len(record["waypoints"]) - 1, record)]
    intervals = []
    if len(primitives) > 1 and all(
        primitive.get("transition_start") is None
        and primitive.get("transition_end") is None
        for primitive in primitives
    ):
        # The historical Curriculum-4 JSON concatenated four independent
        # 75-waypoint records without overlapping their boundary waypoints.
        cursor = 0
        final_transition = len(record["waypoints"]) - 1
        for primitive in primitives:
            start = cursor
            cursor += int(primitive.get("num_waypoints", 1))
            intervals.append((start, min(cursor, final_transition), primitive))
        return intervals

    cursor = 0
    for primitive in primitives:
        start = int(primitive.get("transition_start", cursor))
        end = int(primitive.get(
            "transition_end", start + int(primitive.get("num_waypoints", 1)) - 1
        ))
        intervals.append((start, end, primitive))
        cursor = end
    return intervals


def _primitive_at(record: Mapping, transition_index: int) -> Optional[Mapping]:
    intervals = _primitive_intervals(record)
    for start, end, primitive in intervals:
        if start <= transition_index < end:
            return primitive
    return intervals[-1][2] if intervals and transition_index >= intervals[-1][1] else None


def _attached_ids_at(record: Mapping, waypoint_index: int) -> Tuple[int, ...]:
    intervals = _primitive_intervals(record)
    selected = None
    for start, end, primitive in intervals:
        if start <= waypoint_index <= end:
            selected = (start, end, primitive)
            break
    if selected is None and intervals and waypoint_index > intervals[-1][1]:
        selected = intervals[-1]
    if selected is None:
        return ()
    start, end, primitive = selected
    phase = primitive.get("attachment_phase") or {}
    attach = phase.get("attach_step")
    if attach is None:
        return ()
    local_step = min(waypoint_index, end) - start
    release = phase.get("release_step")
    active = local_step >= int(attach) and (
        release is None or local_step < int(release)
    )
    moving = primitive.get("moving_objects", record.get("moving_objects", []))
    return tuple(int(x) for x in moving) if active else ()


def _action_from_qpos_pair(state_extractor, qpos, next_qpos) -> np.ndarray:
    current = state_extractor.robot_configuration(qpos)
    following = state_extractor.robot_configuration(next_qpos)
    return np.clip((following - current) / (DELTA_SCALE + 1e-8), -1.0, 1.0).astype(np.float32)


def _historical_trigger_steps(record, waypoints, scrl_env, trigger_steps):
    if trigger_steps is not None:
        if len(trigger_steps) != 2:
            raise ValueError("trigger_steps must be (pick_aligned_step, place_ready_step)")
        return trigger_steps
    if scrl_env is None:
        raise ValueError(
            "Exact historical SCRL reconstruction requires scrl_env so global "
            "alignment and place-ready triggers can be recomputed"
        )
    from pddl_scripts.trajectory_json_to_pkl import (
        find_first_pick_aligned_step,
        find_first_place_ready_step,
    )

    moving_objects = [int(value) for value in record.get("moving_objects", [])]
    return (
        find_first_pick_aligned_step(scrl_env, waypoints, moving_objects),
        find_first_place_ready_step(scrl_env, waypoints, moving_objects),
    )


def _apply_historical_scrl_gripper_schedule(
    action,
    record: Mapping,
    transition_index: int,
    profile: HistoricalSCRLConversionProfile,
    pick_aligned_step: Optional[int],
    place_ready_step: Optional[int],
):
    """Apply the converter's global then primitive-specific override order."""
    action = np.asarray(action, dtype=np.float32).copy()
    if pick_aligned_step is not None and transition_index >= pick_aligned_step:
        action[3] = np.float32(profile.close_value)
    if place_ready_step is not None and transition_index >= place_ready_step:
        action[3] = np.float32(profile.open_value)

    # Deliberately use only explicit historical boundaries here. The converter
    # did not infer boundaries for old C1/C4 records, which is why their global
    # geometric triggers must remain authoritative.
    primitive = next((
        item for item in (record.get("sequence_primitive_records") or [])
        if int(item.get("transition_start", -1)) <= transition_index
        < int(item.get("transition_end", -1))
    ), None)
    if primitive is None:
        return action
    name = str(primitive.get("action", "")).lower()
    value = None
    if name == "align":
        value = 1.0
    elif name in {"pick", "cluttered_pick", "move_align"}:
        value = profile.close_value
    elif name in {"place", "place_sequence"}:
        release = (primitive.get("attachment_phase") or {}).get("release_step")
        if release is not None:
            release_transition = int(primitive["transition_start"]) + int(release)
            value = (
                profile.open_value
                if transition_index >= release_transition
                else profile.close_value
            )
    if value is not None:
        action[3] = np.float32(value)
    return action


def reconstruct_scrl_trajectory(
    record: Mapping,
    state_extractor,
    extend_final_hold_to: int = 110,
    drop_scrl_loader_last_transition: bool = True,
    curriculum_stage: int = None,
    scrl_env=None,
    trigger_steps=None,
):
    """Reproduce the state/action sequence consumed by the SCRL path loader."""
    profile = historical_scrl_profile(record, curriculum_stage)
    waypoints = [np.asarray(q, dtype=np.float64) for q in record["waypoints"]]
    if len(waypoints) < 2:
        raise ValueError("A trajectory needs at least two waypoints")
    if profile.append_final_hold:
        waypoints.append(waypoints[-1].copy())
    while len(waypoints) - 1 < extend_final_hold_to:
        waypoints.append(waypoints[-1].copy())
    pick_aligned_step, place_ready_step = _historical_trigger_steps(
        record, waypoints, scrl_env, trigger_steps
    )
    transition_count = len(waypoints) - 1
    if drop_scrl_loader_last_transition:
        transition_count -= 1
    if transition_count < 1:
        raise ValueError("No transitions remain after SCRL loader alignment")

    states = [
        state_extractor.from_qpos(
            qpos, attached_object_ids=_attached_ids_at(record, index)
        )
        for index, qpos in enumerate(waypoints[:transition_count + 1])
    ]
    actions = []
    for index in range(transition_count):
        action = _action_from_qpos_pair(
            state_extractor, waypoints[index], waypoints[index + 1]
        )
        actions.append(_apply_historical_scrl_gripper_schedule(
            action,
            record,
            index,
            profile,
            pick_aligned_step,
            place_ready_step,
        ))
    return np.asarray(states, dtype=np.float32), np.asarray(actions, dtype=np.float32)


def load_goal_conditioned_json(
    path,
    state_extractor,
    *,
    seed: int = 0,
    immediate_goal_probability: float = 0.0,
    extend_final_hold_to: int = 110,
    max_trajectories: int = None,
    achievement: GeometricGoalAchievement = None,
    curriculum_stage: int = None,
    scrl_env=None,
    trigger_steps=None,
) -> GoalConditionedTransitionDataset:
    """Build `(s, g, a, r, s', done)` samples from same-trajectory futures."""
    if not 0.0 <= immediate_goal_probability <= 1.0:
        raise ValueError("immediate_goal_probability must be in [0, 1]")
    rng = np.random.RandomState(seed)
    achievement = achievement or GeometricGoalAchievement(
        num_objects=len(state_extractor.object_ids)
    )
    observations, goals, actions, next_observations = [], [], [], []
    rewards, terminals, offsets = [], [], []
    trajectory_indices, time_indices, trajectory_end_indices = [], [], []
    verified_lift_event_flags = []
    initial_states, final_states = [], []
    transition_start = 0

    for trajectory_index, record in enumerate(iter_json_trajectories(path)):
        if max_trajectories is not None and trajectory_index >= max_trajectories:
            break
        states, trajectory_actions = reconstruct_scrl_trajectory(
            record,
            state_extractor,
            extend_final_hold_to=extend_final_hold_to,
            curriculum_stage=curriculum_stage,
            scrl_env=scrl_env,
            trigger_steps=trigger_steps,
        )
        num_transitions = len(trajectory_actions)
        transition_end = transition_start + num_transitions - 1
        initial_states.append(states[0].copy())
        final_states.append(states[-1].copy())
        for transition_index in range(num_transitions):
            if rng.rand() < immediate_goal_probability:
                goal_index = transition_index + 1
            else:
                goal_index = rng.randint(transition_index + 1, len(states))
            source = states[transition_index]
            next_state = states[transition_index + 1]
            goal = states[goal_index]
            success = achievement(next_state, goal, source)
            episode_end = transition_index == num_transitions - 1
            observations.append(source)
            goals.append(goal)
            actions.append(trajectory_actions[transition_index])
            next_observations.append(next_state)
            rewards.append([0.0 if success else -1.0])
            terminals.append([float(success or episode_end)])
            offsets.append([goal_index - transition_index])
            trajectory_indices.append([trajectory_index])
            time_indices.append([transition_index])
            trajectory_end_indices.append([transition_end])
            verified_lift_event_flags.append([False])
        transition_start += num_transitions

    return GoalConditionedTransitionDataset(
        observations=np.asarray(observations, dtype=np.float32),
        goals=np.asarray(goals, dtype=np.float32),
        actions=np.asarray(actions, dtype=np.float32),
        next_observations=np.asarray(next_observations, dtype=np.float32),
        rewards=np.asarray(rewards, dtype=np.float32),
        terminals=np.asarray(terminals, dtype=np.float32),
        future_offsets=np.asarray(offsets, dtype=np.float32),
        trajectory_indices=np.asarray(trajectory_indices, dtype=np.int64),
        time_indices=np.asarray(time_indices, dtype=np.int64),
        trajectory_end_indices=np.asarray(trajectory_end_indices, dtype=np.int64),
        trajectory_initial_states=np.asarray(initial_states, dtype=np.float32),
        trajectory_final_states=np.asarray(final_states, dtype=np.float32),
        verified_lift_event_flags=np.asarray(
            verified_lift_event_flags, dtype=np.bool_
        ),
    ).validate()


def iter_physical_trajectory_pkls(path) -> Iterator[Tuple[Path, Mapping]]:
    """Stream physical trajectory payloads without retaining simulator snapshots."""
    root = Path(path)
    if root.is_file():
        paths = [root]
    elif root.is_dir():
        paths = sorted(root.rglob("trajectory_*.pkl"))
    else:
        raise FileNotFoundError(f"Physical trajectory path does not exist: {root}")
    if not paths:
        raise ValueError(f"No trajectory_*.pkl files found under {root}")
    for trajectory_path in paths:
        with trajectory_path.open("rb") as handle:
            payload = pickle.load(handle)
        if not isinstance(payload, Mapping):
            raise ValueError(f"Physical trajectory is not a mapping: {trajectory_path}")
        yield trajectory_path, payload


def load_goal_conditioned_physical_pkls(
    path,
    *,
    seed: int = 0,
    immediate_goal_probability: float = 0.0,
    max_trajectories: int = None,
    expected_transitions: int = None,
    achievement: GeometricGoalAchievement = None,
    require_final_success: bool = True,
) -> GoalConditionedTransitionDataset:
    """Build a goal-conditioned dataset from per-trajectory physical PKLs.

    Each payload must contain T normalized actions and T+1 geometric states. Files
    are streamed one at a time; MuJoCo snapshots and diagnostics are not retained.
    A transition-count filter is useful for selecting the exact-length C1 subset.
    """
    if not 0.0 <= immediate_goal_probability <= 1.0:
        raise ValueError("immediate_goal_probability must be in [0, 1]")
    if max_trajectories is not None and max_trajectories < 1:
        raise ValueError("max_trajectories must be positive")
    if expected_transitions is not None and expected_transitions < 1:
        raise ValueError("expected_transitions must be positive")

    rng = np.random.RandomState(seed)
    achievement = achievement or GeometricGoalAchievement(num_objects=2)
    observations, goals, actions, next_observations = [], [], [], []
    rewards, terminals, offsets = [], [], []
    trajectory_indices, time_indices, trajectory_end_indices = [], [], []
    verified_lift_event_flags = []
    initial_states, final_states = [], []
    transition_start = 0
    accepted_trajectories = 0

    for trajectory_path, payload in iter_physical_trajectory_pkls(path):
        if require_final_success and not bool(payload.get("final_pddl_success", False)):
            raise ValueError(
                f"Physical trajectory is not marked successful: {trajectory_path}"
            )
        states = np.asarray(payload.get("geometric_states"), dtype=np.float32)
        trajectory_actions = np.asarray(payload.get("actions"), dtype=np.float32)
        if states.ndim != 2 or states.shape[1] != achievement.state_dim:
            raise ValueError(
                f"Expected geometric_states with shape (T+1, {achievement.state_dim}) "
                f"in {trajectory_path}; got {states.shape}"
            )
        if trajectory_actions.ndim != 2 or trajectory_actions.shape[1] != 4:
            raise ValueError(
                f"Expected actions with shape (T, 4) in {trajectory_path}; "
                f"got {trajectory_actions.shape}"
            )
        num_transitions = len(trajectory_actions)
        if expected_transitions is not None and num_transitions != expected_transitions:
            continue
        if len(states) != num_transitions + 1:
            raise ValueError(
                f"State/action alignment error in {trajectory_path}: "
                f"{len(states)} states for {num_transitions} actions"
            )
        if not np.all(np.isfinite(states)) or not np.all(np.isfinite(trajectory_actions)):
            raise ValueError(f"Non-finite state or action in {trajectory_path}")
        if np.any(np.abs(trajectory_actions) > 1.0 + 1e-6):
            raise ValueError(f"Actions are not normalized to [-1, 1] in {trajectory_path}")
        diagnostics = payload.get("diagnostics")
        trajectory_lift_events = np.zeros(num_transitions, dtype=np.bool_)
        if diagnostics is not None:
            if len(diagnostics) != len(states):
                raise ValueError(
                    f"Diagnostics/state alignment error in {trajectory_path}: "
                    f"{len(diagnostics)} diagnostics for {len(states)} states"
                )
            lifted = np.asarray([
                bool(record.get("object_lifted", False)) for record in diagnostics
            ], dtype=np.bool_)
            trajectory_lift_events = (~lifted[:-1]) & lifted[1:]

        trajectory_index = accepted_trajectories
        transition_end = transition_start + num_transitions - 1
        initial_states.append(states[0].copy())
        final_states.append(states[-1].copy())
        for transition_index in range(num_transitions):
            if rng.rand() < immediate_goal_probability:
                goal_index = transition_index + 1
            else:
                goal_index = rng.randint(transition_index + 1, len(states))
            source = states[transition_index]
            next_state = states[transition_index + 1]
            goal = states[goal_index]
            success = achievement(next_state, goal, source)
            episode_end = transition_index == num_transitions - 1
            observations.append(source)
            goals.append(goal)
            actions.append(trajectory_actions[transition_index])
            next_observations.append(next_state)
            rewards.append([0.0 if success else -1.0])
            terminals.append([float(success or episode_end)])
            offsets.append([goal_index - transition_index])
            trajectory_indices.append([trajectory_index])
            time_indices.append([transition_index])
            trajectory_end_indices.append([transition_end])
            verified_lift_event_flags.append([
                trajectory_lift_events[transition_index]
            ])
        transition_start += num_transitions
        accepted_trajectories += 1
        if max_trajectories is not None and accepted_trajectories >= max_trajectories:
            break

    if accepted_trajectories == 0:
        suffix = (
            f" with exactly {expected_transitions} transitions"
            if expected_transitions is not None else ""
        )
        raise ValueError(f"No usable physical trajectories found under {path}{suffix}")

    return GoalConditionedTransitionDataset(
        observations=np.asarray(observations, dtype=np.float32),
        goals=np.asarray(goals, dtype=np.float32),
        actions=np.asarray(actions, dtype=np.float32),
        next_observations=np.asarray(next_observations, dtype=np.float32),
        rewards=np.asarray(rewards, dtype=np.float32),
        terminals=np.asarray(terminals, dtype=np.float32),
        future_offsets=np.asarray(offsets, dtype=np.float32),
        trajectory_indices=np.asarray(trajectory_indices, dtype=np.int64),
        time_indices=np.asarray(time_indices, dtype=np.int64),
        trajectory_end_indices=np.asarray(trajectory_end_indices, dtype=np.int64),
        trajectory_initial_states=np.asarray(initial_states, dtype=np.float32),
        trajectory_final_states=np.asarray(final_states, dtype=np.float32),
        verified_lift_event_flags=np.asarray(
            verified_lift_event_flags, dtype=np.bool_
        ),
    ).validate()
