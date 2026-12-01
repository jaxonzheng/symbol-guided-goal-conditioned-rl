"""SCRL deployment components for the current block curriculum.

The production path is primitive-agnostic after dynamic goal rendering. It
intentionally contains no plan sequencing, replanning, or canonical full-task
success logic.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
from pathlib import Path
import pickle
import types
from typing import Any, Callable, Dict, Iterable, Mapping, Optional, Tuple, Union

import numpy as np

from pddl_modules.pddl_descriptor_bridge import (
    GroundAction,
    GroundLiteral,
    PDDLSymbolicActionBridge,
    PredicateCheck,
)
from pddl_modules.pddl_predicate_evaluator import (
    MuJoCoPredicateEvaluator,
    unwrap_env,
)


PROJECT_ROOT = Path(__file__).resolve().parents[1]
CURRICULUM_DOMAIN_FILE = PROJECT_ROOT / "pddl_file/curriculum_domain.pddl"
# Infrastructure placeholder only. Production must receive the final curriculum
# checkpoint after Delta-8 training is complete.
TEMPORARY_DELTA1_ALIGN_CHECKPOINT = PROJECT_ROOT / (
    "sbatch/slurm_train_logs/sequence_pick_place_curriculum_delta1_align_lama/"
    "4394251/experiments/train_eval_stable_contrastive_rl/run0/id0/best.pt"
)
DEFAULT_DELTA1_ALIGN_CHECKPOINT = TEMPORARY_DELTA1_ALIGN_CHECKPOINT
ALIGN_CENTER_OFFSET = np.array([0.0, 0.01, 0.01], dtype=np.float64)
DEFAULT_IMAGE_SIZE = 48
DEFAULT_CAMERA_NAME = "left_front_view"
# These values intentionally reproduce the current block-curriculum descriptor
# distribution. They are not intended as geometry-generic placement rules.
CURRICULUM_HOLDING_Z = 0.90
CURRICULUM_HOLDING_Z_JITTER = 0.01
CURRICULUM_HOLDING_EE_XY_JITTER = 0.005
CURRICULUM_CONTAINER_INNER_HALF_X = 0.15
CURRICULUM_CONTAINER_INNER_HALF_Y = 0.11
CURRICULUM_CONTAINER_WALL_CLEARANCE = 0.05
CURRICULUM_OBJECT_HALF_X = 0.02
CURRICULUM_OBJECT_HALF_Y = 0.04
CURRICULUM_MIN_PLACEMENT_DISTANCE = 0.11
CURRICULUM_PLACE_Z_OFFSET = 0.052
CURRICULUM_PLACE_EE_Z_OFFSET = 0.01
DEPLOYMENT_IK_POSITION_TOLERANCE = 0.007
STRETCH_ROBOT_QPOS_SIZE = 21
# Backward-compatible names used by the Milestone-2 smoke tests.
ALIGN_IMAGE_SIZE = DEFAULT_IMAGE_SIZE
ALIGN_CAMERA_NAME = DEFAULT_CAMERA_NAME


class _DiscardedCheckpointObject:
    """Inert replacement for serialized environment objects we do not use."""

    def __init__(self, *args, **kwargs):
        pass

    def __setstate__(self, state):
        if isinstance(state, dict):
            self.__dict__.update(state)

    def __call__(self, *args, **kwargs):
        return None

    def _discarded_method(self, *args, **kwargs):
        return None

    def __getattr__(self, name):
        return self._discarded_method


class _PolicyCheckpointUnpickler(pickle.Unpickler):
    """Load network classes while bypassing discarded environment dependencies."""

    _discarded_module_prefixes = ("rlkit.envs.", "stretch_env.")

    def find_class(self, module, name):
        if module == "__main__" or module.startswith(
            self._discarded_module_prefixes
        ):
            return _DiscardedCheckpointObject
        return super().find_class(module, name)


def _policy_checkpoint_pickle_module():
    module = types.ModuleType("scrl_policy_checkpoint_pickle")
    module.Unpickler = _PolicyCheckpointUnpickler
    module.Pickler = pickle.Pickler
    module.load = pickle.load
    module.loads = pickle.loads
    module.dump = pickle.dump
    module.dumps = pickle.dumps
    return module


class _SimulatorStateSnapshot:
    """Restore all MuJoCo integration state and touched Python-side controls."""

    def __init__(self, env):
        self.env = unwrap_env(env)
        self._state = None
        self._ctrl_target = None
        self._ik_qpos = None
        self._eq_active = None
        self._attachment_state = {}

    def __enter__(self):
        import mujoco

        self._spec = mujoco.mjtState.mjSTATE_INTEGRATION
        size = mujoco.mj_stateSize(self.env.model, self._spec)
        self._state = np.empty(size, dtype=np.float64)
        mujoco.mj_getState(self.env.model, self.env.data, self._state, self._spec)

        if hasattr(self.env, "_ctrl_target"):
            self._ctrl_target = np.asarray(self.env._ctrl_target).copy()
        if hasattr(self.env.data, "eq_active"):
            self._eq_active = np.asarray(self.env.data.eq_active).copy()
        for name in ("_move_align_object_attached", "_attached_obj_id"):
            if hasattr(self.env, name):
                self._attachment_state[name] = getattr(self.env, name)
        configuration = getattr(getattr(self.env, "ik", None), "configuration", None)
        if configuration is not None:
            self._ik_qpos = np.asarray(configuration.q).copy()
        return self

    def __exit__(self, exc_type, exc_value, traceback):
        import mujoco

        mujoco.mj_setState(self.env.model, self.env.data, self._state, self._spec)
        if self._ctrl_target is not None:
            self.env._ctrl_target[...] = self._ctrl_target
        if self._eq_active is not None:
            self.env.data.eq_active[...] = self._eq_active
        for name, value in self._attachment_state.items():
            setattr(self.env, name, value)

        ik = getattr(self.env, "ik", None)
        if self._ik_qpos is not None and ik is not None:
            ik.update_configuration(self._ik_qpos)
        mujoco.mj_forward(self.env.model, self.env.data)
        # mj_forward refreshes derived kinematics but can overwrite warm-start
        # fields included in mjSTATE_INTEGRATION.
        mujoco.mj_setState(self.env.model, self.env.data, self._state, self._spec)
        return False


def _ik_task_errors(env):
    """Return the current MINK task's position and orientation residuals."""
    error = np.asarray(
        env.ik.ee_task.compute_error(env.ik.configuration), dtype=np.float64
    ).reshape(-1)
    if error.size < 6 or not np.all(np.isfinite(error[:6])):
        return float("inf"), float("inf")
    return float(np.linalg.norm(error[:3])), float(np.linalg.norm(error[3:6]))


def _joint_limit_violations(model, qpos, tolerance=1e-9):
    """Return limited MuJoCo joints whose scalar qpos lies outside its range."""
    qpos = np.asarray(qpos, dtype=np.float64).reshape(-1)
    violations = []
    for joint_id, limited in enumerate(np.asarray(model.jnt_limited).reshape(-1)):
        if not bool(limited):
            continue
        qpos_address = int(model.jnt_qposadr[joint_id])
        lower, upper = np.asarray(model.jnt_range[joint_id], dtype=np.float64)
        value = float(qpos[qpos_address])
        if value < lower - tolerance or value > upper + tolerance:
            violations.append((joint_id, value, float(lower), float(upper)))
    return tuple(violations)


def _position_only_ik_fallback(env, target, initial_qpos):
    """Validate and materialize a position-converged MINK configuration."""
    import mujoco

    target = np.asarray(target, dtype=np.float64).reshape(3)
    initial_qpos = np.asarray(initial_qpos, dtype=np.float64).reshape(-1)
    configuration_qpos = np.asarray(
        env.ik.configuration.q, dtype=np.float64
    ).reshape(-1)
    if configuration_qpos.size < STRETCH_ROBOT_QPOS_SIZE:
        return None, "incomplete_robot_configuration", float("inf")

    candidate = initial_qpos.copy()
    candidate[:STRETCH_ROBOT_QPOS_SIZE] = configuration_qpos[
        :STRETCH_ROBOT_QPOS_SIZE
    ]
    if not np.all(np.isfinite(candidate)):
        return None, "non_finite_qpos", float("inf")

    violations = _joint_limit_violations(env.model, candidate)
    if violations:
        return None, f"joint_limit_violations={violations}", float("inf")

    env.set_state(candidate, np.zeros(env.model.nv, dtype=np.float64))
    mujoco.mj_forward(env.model, env.data)
    ee_position = np.asarray(
        env.data.site_xpos[env.model.site("ee_site").id], dtype=np.float64
    )
    if not np.all(np.isfinite(ee_position)):
        return None, "non_finite_forward_kinematics", float("inf")

    position_error = float(np.linalg.norm(ee_position - target))
    if position_error > DEPLOYMENT_IK_POSITION_TOLERANCE:
        return None, "position_tolerance_exceeded", position_error
    return candidate, None, position_error


def _log_ik_result(position_error, orientation_error, fallback_used, **fields):
    suffix = " ".join(f"{name}={value}" for name, value in fields.items())
    print(
        "[deployment IK] "
        f"position_error={position_error:.6f}m "
        f"orientation_error={orientation_error:.6f} "
        f"fallback_used={str(bool(fallback_used)).lower()}"
        + (f" {suffix}" if suffix else "")
    )


def _default_ik_solver(env, target, initial_qpos):
    from pddl_scripts.trajectory_motion_planner import ik_solve

    solution = ik_solve(env, target, initial_qpos=initial_qpos, dt=0.001)
    if solution is not None:
        position_error, orientation_error = _ik_task_errors(env)
        _log_ik_result(
            position_error, orientation_error, False, accepted_attempt_dt=0.001
        )
        return solution

    first_position_error, first_orientation_error = _ik_task_errors(env)
    if solution is None:
        # Lifted pick/place goals can require a larger integration step to
        # converge. Retry from the identical transactional goal state.
        solution = ik_solve(env, target, initial_qpos=initial_qpos, dt=0.01)
    if solution is not None:
        position_error, orientation_error = _ik_task_errors(env)
        _log_ik_result(
            position_error, orientation_error, False, accepted_attempt_dt=0.01
        )
        return solution

    position_error, orientation_error = _ik_task_errors(env)
    fallback, rejection_reason, validated_position_error = (
        _position_only_ik_fallback(env, target, initial_qpos)
    )
    if fallback is not None:
        _log_ik_result(
            validated_position_error,
            orientation_error,
            True,
            full_convergence_rejected=True,
        )
        return fallback

    _log_ik_result(
        validated_position_error,
        orientation_error,
        False,
        rejection_reason=rejection_reason,
        first_position_error=f"{first_position_error:.6f}",
        first_orientation_error=f"{first_orientation_error:.6f}",
    )
    return None


class RGBObservationRenderer:
    """Render SCRL RGB observations in the training dataset convention."""

    def __init__(
        self,
        env,
        image_size: int = DEFAULT_IMAGE_SIZE,
        camera_name: str = DEFAULT_CAMERA_NAME,
        rgb_renderer: Optional[Callable] = None,
    ):
        self.env = unwrap_env(env)
        self.image_size = int(image_size)
        self.camera_name = str(camera_name)
        self.rgb_renderer = rgb_renderer
        if self.image_size <= 0:
            raise ValueError("image_size must be positive")

        configured_camera = getattr(self.env, "camera_name", None)
        if configured_camera not in (None, self.camera_name):
            raise ValueError(
                f"Environment camera is {configured_camera!r}; SCRL deployment "
                f"requires {self.camera_name!r}"
            )

    def render_current(self) -> np.ndarray:
        from PIL import Image

        image = self.rgb_renderer() if self.rgb_renderer else self.env.render()
        image = np.asarray(image)
        if image.ndim != 3 or image.shape[-1] != 3:
            raise ValueError(f"Expected HWC RGB image, got shape {image.shape}")

        image = np.asarray(
            Image.fromarray(image.astype(np.uint8)).resize(
                (self.image_size, self.image_size), Image.BILINEAR
            )
        )
        image = image.astype(np.float32) / 255.0
        return image.transpose(2, 1, 0).flatten().astype(np.float32)


class GoalRenderer(ABC):
    """Interface for constructing a visual goal from one grounded action."""

    action_name: str

    @abstractmethod
    def render(self, action: GroundAction) -> np.ndarray:
        raise NotImplementedError


@dataclass(frozen=True)
class RuntimeGoalState:
    """One controller-independent temporary MuJoCo goal configuration."""

    action: GroundAction
    qpos: np.ndarray
    attached_object_ids: Tuple[int, ...]

    def __post_init__(self):
        qpos = np.asarray(self.qpos, dtype=np.float64).reshape(-1).copy()
        if not np.all(np.isfinite(qpos)):
            raise ValueError("Runtime goal qpos contains non-finite values")
        qpos.setflags(write=False)
        object.__setattr__(self, "qpos", qpos)
        object.__setattr__(
            self,
            "attached_object_ids",
            tuple(int(object_id) for object_id in self.attached_object_ids),
        )


class TransactionalGoalRenderer(GoalRenderer):
    """Base for goal renderers that temporarily modify MuJoCo state."""

    def __init__(self, env, observation_renderer: RGBObservationRenderer):
        self.env = unwrap_env(env)
        self.observation_renderer = observation_renderer

    def _transaction(self):
        return _SimulatorStateSnapshot(self.env)


class BlockCurriculumGoalRenderer(TransactionalGoalRenderer):
    """Shared state construction for the current block curriculum."""

    def __init__(
        self,
        env,
        observation_renderer: Optional[RGBObservationRenderer] = None,
        ik_solver: Optional[Callable] = None,
        rng=None,
    ):
        observation_renderer = observation_renderer or RGBObservationRenderer(env)
        super().__init__(env, observation_renderer)
        self.ik_solver = ik_solver or _default_ik_solver
        self.rng = np.random if rng is None else rng

    def _validate_action(self, action: GroundAction, num_args: int):
        if action.name != self.action_name or len(action.args) != num_args:
            placeholders = " ".join(
                ["object_i"] + (["container_i"] if num_args == 2 else [])
            )
            raise ValueError(
                f"{type(self).__name__} expects '({self.action_name} "
                f"{placeholders})', got {action}"
            )

    def _entity_qpos_slice(self, entity_name: str) -> slice:
        import mujoco

        joint_name = f"{entity_name}:joint"
        joint_id = mujoco.mj_name2id(
            self.env.model, mujoco.mjtObj.mjOBJ_JOINT, joint_name
        )
        if joint_id < 0:
            raise ValueError(f"No free joint named {joint_name!r}")
        start = int(self.env.model.jnt_qposadr[joint_id])
        if start + 7 > len(self.env.data.qpos):
            raise ValueError(f"Free-joint qpos for {entity_name!r} is out of range")
        return slice(start, start + 7)

    def _entity_position(self, entity_name: str) -> np.ndarray:
        import mujoco

        body_id = mujoco.mj_name2id(
            self.env.model, mujoco.mjtObj.mjOBJ_BODY, entity_name
        )
        if body_id < 0:
            raise ValueError(f"No MuJoCo body named {entity_name!r}")
        return np.asarray(self.env.data.xpos[body_id], dtype=np.float64).copy()

    def _validate_object(self, object_name: str) -> int:
        object_id = MuJoCoPredicateEvaluator.object_id(object_name)
        if object_id not in tuple(int(i) for i in self.env.objects):
            raise ValueError(
                f"{object_name!r} is not active; active objects are {self.env.objects}"
            )
        self._entity_qpos_slice(object_name)
        self._entity_position(object_name)
        return object_id

    def _validate_container(self, container_name: str) -> int:
        container_id = MuJoCoPredicateEvaluator.container_id(container_name)
        self._entity_qpos_slice(container_name)
        self._entity_position(container_name)
        return container_id

    def _set_entity_position(
        self, qpos: np.ndarray, entity_name: str, position: np.ndarray
    ):
        entity_slice = self._entity_qpos_slice(entity_name)
        qpos[entity_slice.start : entity_slice.start + 3] = position

    def _set_gripper(self, qpos: np.ndarray, open_gripper: bool):
        endpoint = 1 if open_gripper else 0
        value = float(self.env.model.actuator_ctrlrange[3, endpoint])
        self.env._set_gripper_qpos(qpos, value)

    def _set_attachment_marker(self, object_id: Optional[int]):
        if hasattr(self.env, "_move_align_object_attached"):
            self.env._move_align_object_attached = object_id is not None
        if hasattr(self.env, "_attached_obj_id"):
            self.env._attached_obj_id = object_id

    def _solve_goal_state(
        self,
        action: GroundAction,
        qpos: np.ndarray,
        ee_target: np.ndarray,
        attached_object_id: Optional[int],
    ) -> RuntimeGoalState:
        goal_qpos = self.ik_solver(self.env, ee_target, qpos)
        if goal_qpos is None:
            raise RuntimeError(
                f"IK failed while constructing the runtime goal for {action}: "
                f"EE target {np.asarray(ee_target).tolist()}"
            )

        return RuntimeGoalState(
            action=action,
            qpos=np.asarray(goal_qpos),
            attached_object_ids=(
                () if attached_object_id is None else (attached_object_id,)
            ),
        )

    def render_goal_state(self, goal_state: RuntimeGoalState) -> np.ndarray:
        if goal_state.action.name != self.action_name:
            raise ValueError(
                f"{type(self).__name__} cannot render a goal for "
                f"{goal_state.action.name!r}"
            )
        attached_object_id = (
            None
            if not goal_state.attached_object_ids
            else goal_state.attached_object_ids[0]
        )
        with self._transaction():
            self._set_attachment_marker(attached_object_id)
            self.env.set_state(goal_state.qpos.copy(), np.zeros(self.env.model.nv))
            import mujoco

            mujoco.mj_forward(self.env.model, self.env.data)
            return self.observation_renderer.render_current()

    def render(self, action: GroundAction) -> np.ndarray:
        return self.render_goal_state(self.build(action))

    @abstractmethod
    def build(self, action: GroundAction) -> RuntimeGoalState:
        raise NotImplementedError

    def _sample_holding_target(self, xy: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        object_target = np.array(
            [
                float(xy[0]),
                float(xy[1]),
                float(
                    self.rng.uniform(
                        CURRICULUM_HOLDING_Z - CURRICULUM_HOLDING_Z_JITTER,
                        CURRICULUM_HOLDING_Z + CURRICULUM_HOLDING_Z_JITTER,
                    )
                ),
            ],
            dtype=np.float64,
        )
        ee_target = object_target.copy()
        ee_target[:2] += self.rng.uniform(
            -CURRICULUM_HOLDING_EE_XY_JITTER,
            CURRICULUM_HOLDING_EE_XY_JITTER,
            size=2,
        )
        return object_target, ee_target

    def _placed_object_positions(
        self, container_position: np.ndarray, excluded_object_id: int
    ) -> Tuple[np.ndarray, ...]:
        occupied = []
        target_z = float(container_position[2]) + CURRICULUM_PLACE_Z_OFFSET
        for object_id in self.env.objects:
            object_id = int(object_id)
            if object_id == excluded_object_id:
                continue
            position = self._entity_position(f"object{object_id}")
            relative = position - container_position
            if (
                abs(float(relative[0])) <= CURRICULUM_CONTAINER_INNER_HALF_X - 0.02
                and abs(float(relative[1])) <= CURRICULUM_CONTAINER_INNER_HALF_Y - 0.04
                and abs(float(position[2]) - target_z) <= 0.04
            ):
                occupied.append(position)
        return tuple(occupied)

    def _sample_container_xy(
        self, container_position: np.ndarray, occupied_positions: Iterable[np.ndarray]
    ) -> np.ndarray:
        safe_half_x = (
            CURRICULUM_CONTAINER_INNER_HALF_X
            - CURRICULUM_OBJECT_HALF_X
            - CURRICULUM_CONTAINER_WALL_CLEARANCE
        )
        safe_half_y = (
            CURRICULUM_CONTAINER_INNER_HALF_Y
            - CURRICULUM_OBJECT_HALF_Y
            - CURRICULUM_CONTAINER_WALL_CLEARANCE
        )
        occupied_xy = [np.asarray(pos[:2], dtype=np.float64) for pos in occupied_positions]
        best_xy = None
        best_distance = -np.inf
        for _ in range(500):
            candidate = np.array(
                [
                    self.rng.uniform(
                        container_position[0] - safe_half_x,
                        container_position[0] + safe_half_x,
                    ),
                    self.rng.uniform(
                        container_position[1] - safe_half_y,
                        container_position[1] + safe_half_y,
                    ),
                ],
                dtype=np.float64,
            )
            if not occupied_xy:
                return candidate
            minimum_distance = min(
                np.linalg.norm(candidate - existing) for existing in occupied_xy
            )
            if minimum_distance >= CURRICULUM_MIN_PLACEMENT_DISTANCE:
                return candidate
            if minimum_distance > best_distance:
                best_xy = candidate
                best_distance = minimum_distance
        return best_xy


class AlignGoalRenderer(BlockCurriculumGoalRenderer):
    """Construct the centered, open-gripper visual goal for ``align``."""

    action_name = "align"

    def __init__(
        self,
        env,
        observation_renderer: Optional[RGBObservationRenderer] = None,
        ik_solver: Optional[Callable] = None,
    ):
        super().__init__(env, observation_renderer, ik_solver)

    def _object_position(self, object_name: str) -> np.ndarray:
        self._validate_object(object_name)
        return self._entity_position(object_name)

    def build(self, action: GroundAction) -> RuntimeGoalState:
        if action.name != self.action_name or len(action.args) != 1:
            raise ValueError(
                f"AlignGoalRenderer expects '(align object_i)', got {action}"
            )

        object_name = action.args[0]
        target = self._object_position(object_name) + ALIGN_CENTER_OFFSET
        with self._transaction():
            initial_qpos = self.env.data.qpos.copy()
            open_qpos = float(self.env.model.actuator_ctrlrange[3, 1])
            self.env._set_gripper_qpos(initial_qpos, open_qpos)

            self._set_attachment_marker(None)
            return self._solve_goal_state(
                action, initial_qpos, target, attached_object_id=None
            )


class PickGoalRenderer(BlockCurriculumGoalRenderer):
    """Render the current curriculum's lifted, closed-gripper pick goal."""

    action_name = "pick"

    def build(self, action: GroundAction) -> RuntimeGoalState:
        self._validate_action(action, 1)
        object_name = action.args[0]
        object_id = self._validate_object(object_name)
        live_object_position = self._entity_position(object_name)
        object_target, ee_target = self._sample_holding_target(
            live_object_position[:2]
        )

        with self._transaction():
            qpos = self.env.data.qpos.copy()
            self._set_entity_position(qpos, object_name, object_target)
            self._set_gripper(qpos, open_gripper=False)
            self._set_attachment_marker(object_id)
            return self._solve_goal_state(
                action, qpos, ee_target, attached_object_id=object_id
            )


class ClutteredPickGoalRenderer(PickGoalRenderer):
    """Render the complete align-and-pick goal used by Curriculum 2."""

    action_name = "cluttered_pick"


class MoveAlignGoalRenderer(BlockCurriculumGoalRenderer):
    """Render a held block above a sampled safe point in the live container."""

    action_name = "move_align"

    def build(self, action: GroundAction) -> RuntimeGoalState:
        self._validate_action(action, 2)
        object_name, container_name = action.args
        object_id = self._validate_object(object_name)
        self._validate_container(container_name)
        container_position = self._entity_position(container_name)
        occupied = self._placed_object_positions(container_position, object_id)
        target_xy = self._sample_container_xy(container_position, occupied)
        object_target, ee_target = self._sample_holding_target(target_xy)

        with self._transaction():
            qpos = self.env.data.qpos.copy()
            self._set_entity_position(qpos, object_name, object_target)
            self._set_gripper(qpos, open_gripper=False)
            self._set_attachment_marker(object_id)
            return self._solve_goal_state(
                action, qpos, ee_target, attached_object_id=object_id
            )


class PlaceGoalRenderer(BlockCurriculumGoalRenderer):
    """Render the current curriculum's lowered, open-gripper place goal."""

    action_name = "place"

    def build(self, action: GroundAction) -> RuntimeGoalState:
        self._validate_action(action, 2)
        object_name, container_name = action.args
        self._validate_object(object_name)
        self._validate_container(container_name)
        live_object_position = self._entity_position(object_name)
        container_position = self._entity_position(container_name)
        object_target = np.array(
            [
                live_object_position[0],
                live_object_position[1],
                container_position[2] + CURRICULUM_PLACE_Z_OFFSET,
            ],
            dtype=np.float64,
        )
        ee_target = object_target.copy()
        ee_target[:2] += self.rng.uniform(
            -CURRICULUM_HOLDING_EE_XY_JITTER,
            CURRICULUM_HOLDING_EE_XY_JITTER,
            size=2,
        )
        ee_target[2] += CURRICULUM_PLACE_EE_Z_OFFSET

        with self._transaction():
            qpos = self.env.data.qpos.copy()
            self._set_entity_position(qpos, object_name, object_target)
            self._set_gripper(qpos, open_gripper=True)
            self._set_attachment_marker(None)
            return self._solve_goal_state(
                action, qpos, ee_target, attached_object_id=None
            )


class PlaceSequenceGoalRenderer(BlockCurriculumGoalRenderer):
    """Render the complete transport-and-release goal used by Curriculum 2."""

    action_name = "place_sequence"

    def build(self, action: GroundAction) -> RuntimeGoalState:
        self._validate_action(action, 2)
        object_name, container_name = action.args
        object_id = self._validate_object(object_name)
        self._validate_container(container_name)
        container_position = self._entity_position(container_name)
        occupied = self._placed_object_positions(container_position, object_id)
        target_xy = self._sample_container_xy(container_position, occupied)
        object_target = np.array(
            [
                target_xy[0],
                target_xy[1],
                container_position[2] + CURRICULUM_PLACE_Z_OFFSET,
            ],
            dtype=np.float64,
        )
        ee_target = object_target.copy()
        ee_target[:2] += self.rng.uniform(
            -CURRICULUM_HOLDING_EE_XY_JITTER,
            CURRICULUM_HOLDING_EE_XY_JITTER,
            size=2,
        )
        ee_target[2] += CURRICULUM_PLACE_EE_Z_OFFSET

        with self._transaction():
            qpos = self.env.data.qpos.copy()
            self._set_entity_position(qpos, object_name, object_target)
            self._set_gripper(qpos, open_gripper=True)
            self._set_attachment_marker(None)
            return self._solve_goal_state(
                action, qpos, ee_target, attached_object_id=None
            )


class GoalRendererRegistry:
    """Resolve grounded actions to action-specific visual-goal renderers."""

    def __init__(self, renderers: Iterable[GoalRenderer] = ()):
        self._renderers: Dict[str, GoalRenderer] = {}
        for renderer in renderers:
            self.register(renderer)

    def register(self, renderer: GoalRenderer):
        action_name = str(renderer.action_name).lower()
        if action_name in self._renderers:
            raise ValueError(f"Goal renderer already registered for {action_name!r}")
        self._renderers[action_name] = renderer

    def renderer_for(self, action: GroundAction) -> GoalRenderer:
        try:
            return self._renderers[action.name]
        except KeyError as error:
            raise NotImplementedError(
                f"No runtime goal renderer registered for {action.name!r}; "
                f"available renderers: {sorted(self._renderers)}"
            ) from error

    def render(self, action: GroundAction) -> np.ndarray:
        renderer = self.renderer_for(action)
        if isinstance(renderer, BlockCurriculumGoalRenderer):
            return renderer.render_goal_state(renderer.build(action))
        return renderer.render(action)

    def build(self, action: GroundAction) -> RuntimeGoalState:
        renderer = self.renderer_for(action)
        if not isinstance(renderer, BlockCurriculumGoalRenderer):
            raise TypeError(
                f"Renderer for {action.name!r} does not expose a MuJoCo goal state"
            )
        return renderer.build(action)

    def render_goal_state(self, goal_state: RuntimeGoalState) -> np.ndarray:
        renderer = self.renderer_for(goal_state.action)
        if not isinstance(renderer, BlockCurriculumGoalRenderer):
            raise TypeError(
                f"Renderer for {goal_state.action.name!r} cannot render goal states"
            )
        return renderer.render_goal_state(goal_state)


def build_block_curriculum_goal_renderer_registry(
    env,
    observation_renderer: Optional[RGBObservationRenderer] = None,
    ik_solver: Optional[Callable] = None,
    rng=None,
) -> GoalRendererRegistry:
    """Register primitive and macro goal constructors used by the curriculum."""
    observation_renderer = observation_renderer or RGBObservationRenderer(env)
    return GoalRendererRegistry(
        [
            AlignGoalRenderer(env, observation_renderer, ik_solver),
            PickGoalRenderer(env, observation_renderer, ik_solver, rng),
            ClutteredPickGoalRenderer(env, observation_renderer, ik_solver, rng),
            MoveAlignGoalRenderer(env, observation_renderer, ik_solver, rng),
            PlaceGoalRenderer(env, observation_renderer, ik_solver, rng),
            PlaceSequenceGoalRenderer(env, observation_renderer, ik_solver, rng),
        ]
    )


class SCRLPolicyRunner:
    """One checkpoint-backed, primitive-agnostic deterministic SCRL policy."""

    def __init__(
        self,
        policy,
        device,
        image_size: int = DEFAULT_IMAGE_SIZE,
        checkpoint_path: Optional[Path] = None,
    ):
        self.policy = policy
        self.device = device
        self.image_size = int(image_size)
        self.checkpoint_path = checkpoint_path

    @classmethod
    def from_checkpoint(
        cls,
        checkpoint: Union[str, Path],
        device: str = "auto",
        image_size: int = DEFAULT_IMAGE_SIZE,
    ) -> "SCRLPolicyRunner":
        import torch
        import rlkit.torch.pytorch_util as ptu

        if device == "auto":
            torch_device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
        else:
            torch_device = torch.device(device)

        if torch_device.type == "cuda":
            gpu_id = 0 if torch_device.index is None else torch_device.index
            ptu.set_gpu_mode(True, gpu_id)
        else:
            ptu.set_gpu_mode(False)

        checkpoint_path = Path(checkpoint).expanduser().resolve()
        if not checkpoint_path.is_file():
            raise FileNotFoundError(f"SCRL checkpoint not found: {checkpoint_path}")
        payload = torch.load(
            str(checkpoint_path),
            map_location=torch_device,
            pickle_module=_policy_checkpoint_pickle_module(),
        )
        try:
            policy = payload["trainer/policy"]
        except (KeyError, TypeError) as error:
            raise ValueError(
                f"Checkpoint {checkpoint_path} does not contain 'trainer/policy'"
            ) from error
        policy.to(torch_device)
        policy.eval()
        return cls(policy, torch_device, image_size, checkpoint_path)

    def action(
        self, current_rgb: np.ndarray, desired_goal_rgb: np.ndarray
    ) -> np.ndarray:
        import torch

        current = np.asarray(current_rgb, dtype=np.float32).reshape(-1)
        goal = np.asarray(desired_goal_rgb, dtype=np.float32).reshape(-1)
        expected_size = 3 * self.image_size * self.image_size
        if current.size != expected_size or goal.size != expected_size:
            raise ValueError(
                "SCRL policy expects current and goal RGB observations with "
                f"{expected_size} values each; got {current.size} and {goal.size}"
            )

        policy_input = np.concatenate((current, goal), axis=0)
        with torch.no_grad():
            tensor = torch.as_tensor(policy_input, device=self.device).unsqueeze(0)
            action = self.policy(tensor).mle_estimate()[0]
        action = action.detach().cpu().numpy().astype(np.float32)
        if action.shape != (4,) or not np.all(np.isfinite(action)):
            raise ValueError(f"Expected one finite 4-D policy action, got {action}")
        return np.clip(action, -1.0, 1.0)


@dataclass(frozen=True)
class PreparedControllerGoal:
    """A shared MuJoCo goal plus one controller-specific encoding."""

    goal_state: Optional[RuntimeGoalState]
    encoded_goal: Any


class LowLevelController(ABC):
    """Policy-agnostic interface used by the symbolic action executor."""

    name: str

    @abstractmethod
    def prepare_goal(self, action: GroundAction) -> PreparedControllerGoal:
        raise NotImplementedError

    @abstractmethod
    def action(self, prepared_goal: PreparedControllerGoal) -> np.ndarray:
        raise NotImplementedError

    def diagnostics(self) -> Mapping[str, Any]:
        return {"controller": self.name}


class SCRLController(LowLevelController):
    """Image-based adapter preserving the historical SCRL inference path."""

    name = "scrl"

    def __init__(
        self,
        goal_renderers: GoalRendererRegistry,
        observation_renderer: RGBObservationRenderer,
        policy_runner: Optional[SCRLPolicyRunner],
        policy_runners: Optional[Dict[str, SCRLPolicyRunner]] = None,
    ):
        self.goal_renderers = goal_renderers
        self.observation_renderer = observation_renderer
        self.policy_runner = policy_runner
        self.policy_runners = dict(policy_runners or {})

    def prepare_goal(self, action: GroundAction) -> PreparedControllerGoal:
        renderer = self.goal_renderers.renderer_for(action)
        if isinstance(renderer, BlockCurriculumGoalRenderer):
            goal_state = renderer.build(action)
            goal_rgb = renderer.render_goal_state(goal_state)
        else:
            # Compatibility for external visual-only renderers. Production block
            # curriculum renderers always expose the shared MuJoCo goal state.
            goal_state = None
            goal_rgb = renderer.render(action)
        runner = self.policy_runners.get(action.name, self.policy_runner)
        if runner is None:
            raise ValueError(f"No policy checkpoint configured for {action.name!r}")
        return PreparedControllerGoal(goal_state, (goal_rgb, runner))

    def action(self, prepared_goal: PreparedControllerGoal) -> np.ndarray:
        desired_goal_rgb, runner = prepared_goal.encoded_goal
        current_rgb = self.observation_renderer.render_current()
        return runner.action(current_rgb, desired_goal_rgb)

    def diagnostics(self) -> Mapping[str, Any]:
        image_size = int(
            getattr(self.observation_renderer, "image_size", DEFAULT_IMAGE_SIZE)
        )
        return {
            "controller": self.name,
            "observation_dim": 3 * image_size * image_size,
            "goal_dim": 3 * image_size * image_size,
        }


class PostconditionMonitor:
    """Ground and evaluate conditions declared by the active PDDL action."""

    def __init__(
        self,
        predicate_evaluator: MuJoCoPredicateEvaluator,
        domain_file: Union[str, Path] = CURRICULUM_DOMAIN_FILE,
    ):
        self.predicate_evaluator = predicate_evaluator
        self.domain_file = Path(domain_file).expanduser().resolve()
        self.action_schemas = PDDLSymbolicActionBridge.load_action_schemas_from_domain(
            self.domain_file
        )

    def _ground_schema_literals(
        self, action: GroundAction, attribute: str
    ) -> Tuple[GroundLiteral, ...]:
        try:
            schema = self.action_schemas[action.name]
        except KeyError as error:
            raise KeyError(
                f"Action {action.name!r} is absent from {self.domain_file}"
            ) from error
        if len(action.args) != len(schema.parameters):
            raise ValueError(
                f"Action {action.name!r} expects {len(schema.parameters)} arguments, "
                f"got {len(action.args)}"
            )
        return tuple(
            PDDLSymbolicActionBridge._ground_literals(
                getattr(schema, attribute), schema.parameters, action.args
            )
        )

    def grounded_preconditions(
        self, action: GroundAction
    ) -> Tuple[GroundLiteral, ...]:
        return self._ground_schema_literals(action, "preconditions")

    def grounded_effects(self, action: GroundAction) -> Tuple[GroundLiteral, ...]:
        return self._ground_schema_literals(action, "effects")

    def evaluate_preconditions(
        self, action: GroundAction
    ) -> Tuple[PredicateCheck, ...]:
        return tuple(
            PredicateCheck(
                literal=literal,
                value=bool(self.predicate_evaluator.evaluate_literal(literal)),
            )
            for literal in self.grounded_preconditions(action)
        )

    def preconditions_satisfied(self, action: GroundAction) -> bool:
        checks = self.evaluate_preconditions(action)
        return all(check.value for check in checks)

    def evaluate(self, action: GroundAction) -> Tuple[PredicateCheck, ...]:
        return tuple(
            PredicateCheck(
                literal=literal,
                value=bool(self.predicate_evaluator.evaluate_literal(literal)),
            )
            for literal in self.grounded_effects(action)
        )

    def satisfied(self, action: GroundAction) -> bool:
        checks = self.evaluate(action)
        return bool(checks) and all(check.value for check in checks)


GRIPPER_MODE_DISABLED = "disabled"
GRIPPER_MODE_HOLD_OPEN = "hold_open"
GRIPPER_MODE_HOLD_CLOSED = "hold_closed"
GRIPPER_MODE_CLOSE_ONCE = "close_once"
GRIPPER_MODE_OPEN_ONCE = "open_once"


@dataclass(frozen=True)
class GripperConstraintSummary:
    """Diagnostics for one primitive's policy-preserving gripper filter."""

    mode: str
    policy_commands: int
    blocked_commands: int
    transition_committed: bool
    transition_step: Optional[int]


@dataclass(frozen=True)
class PhysicalExecutionDiagnostics:
    """First-hit physical events observed without affecting execution."""

    target_object_id: Optional[int]
    attachment_observed: bool
    attachment_first_step: Optional[int]
    placement_observed: bool
    placement_first_step: Optional[int]


class PDDLGripperActionFilter:
    """Prevent policy gripper reversals implied impossible by PDDL effects."""

    def __init__(self, mode: str):
        valid_modes = {
            GRIPPER_MODE_DISABLED,
            GRIPPER_MODE_HOLD_OPEN,
            GRIPPER_MODE_HOLD_CLOSED,
            GRIPPER_MODE_CLOSE_ONCE,
            GRIPPER_MODE_OPEN_ONCE,
        }
        if mode not in valid_modes:
            raise ValueError(f"Unsupported gripper constraint mode: {mode!r}")
        self.mode = mode
        self.policy_commands = 0
        self.blocked_commands = 0
        self.transition_committed = False
        self.transition_step = None

    @staticmethod
    def _has_literal(literals, predicate: str, negated: bool = False) -> bool:
        return any(
            literal.predicate == predicate and literal.negated == negated
            for literal in literals
        )

    @classmethod
    def from_action(
        cls,
        action: GroundAction,
        monitor: "PostconditionMonitor",
        enabled: bool = True,
    ) -> "PDDLGripperActionFilter":
        if not enabled:
            return cls(GRIPPER_MODE_DISABLED)

        preconditions = monitor.grounded_preconditions(action)
        effects = monitor.grounded_effects(action)
        has_effect = lambda predicate, negated=False: cls._has_literal(
            effects, predicate, negated
        )
        has_precondition = lambda predicate, negated=False: cls._has_literal(
            preconditions, predicate, negated
        )

        # Ownership-changing effects define one-way policy-controlled transitions.
        if has_effect("holding") and has_effect("handempty", negated=True):
            return cls(GRIPPER_MODE_CLOSE_ONCE)
        if has_effect("handempty") and has_effect("holding", negated=True):
            return cls(GRIPPER_MODE_OPEN_ONCE)

        # Ownership-preserving primitives retain the gripper state in their
        # preconditions/effects. The policy may reinforce or hold that state.
        if has_effect("holding") or has_precondition("holding"):
            return cls(GRIPPER_MODE_HOLD_CLOSED)
        if has_effect("handempty") or has_precondition("handempty"):
            return cls(GRIPPER_MODE_HOLD_OPEN)
        return cls(GRIPPER_MODE_DISABLED)

    def apply(self, policy_action: np.ndarray, step: int) -> np.ndarray:
        control = np.asarray(policy_action, dtype=np.float32).copy()
        if control.shape != (4,) or not np.all(np.isfinite(control)):
            raise ValueError(f"Expected one finite 4-D policy action, got {control}")

        self.policy_commands += 1
        gripper = float(control[3])
        blocked = False

        if self.mode == GRIPPER_MODE_HOLD_OPEN:
            blocked = gripper < 0.0
        elif self.mode == GRIPPER_MODE_HOLD_CLOSED:
            blocked = gripper > 0.0
        elif self.mode == GRIPPER_MODE_CLOSE_ONCE:
            if not self.transition_committed and gripper < 0.0:
                self.transition_committed = True
                self.transition_step = int(step)
            elif self.transition_committed and gripper > 0.0:
                blocked = True
        elif self.mode == GRIPPER_MODE_OPEN_ONCE:
            if not self.transition_committed and gripper > 0.0:
                self.transition_committed = True
                self.transition_step = int(step)
            elif self.transition_committed and gripper < 0.0:
                blocked = True

        if blocked:
            control[3] = 0.0
            self.blocked_commands += 1
        return control

    def summary(self) -> GripperConstraintSummary:
        return GripperConstraintSummary(
            mode=self.mode,
            policy_commands=self.policy_commands,
            blocked_commands=self.blocked_commands,
            transition_committed=self.transition_committed,
            transition_step=self.transition_step,
        )


@dataclass(frozen=True)
class GenericExecutionResult:
    action: GroundAction
    success: bool
    steps: int
    effect_checks: Tuple[PredicateCheck, ...]
    last_control: Optional[np.ndarray] = None
    gripper_constraint: Optional[GripperConstraintSummary] = None
    controller_diagnostics: Optional[Mapping[str, Any]] = None
    physical_diagnostics: Optional[PhysicalExecutionDiagnostics] = None


class GenericActionExecutor:
    """Execute grounded actions through a policy-agnostic low-level controller."""

    def __init__(
        self,
        env,
        goal_renderers: GoalRendererRegistry,
        policy_runner: SCRLPolicyRunner,
        postcondition_monitor: PostconditionMonitor,
        observation_renderer: RGBObservationRenderer,
        constrain_gripper: bool = True,
        policy_runners: Optional[Dict[str, SCRLPolicyRunner]] = None,
        controller: Optional[LowLevelController] = None,
    ):
        self.env = unwrap_env(env)
        self.goal_renderers = goal_renderers
        self.policy_runner = policy_runner
        self.policy_runners = dict(policy_runners or {})
        self.postcondition_monitor = postcondition_monitor
        self.observation_renderer = observation_renderer
        self.constrain_gripper = bool(constrain_gripper)
        self.controller = controller or SCRLController(
            goal_renderers=goal_renderers,
            observation_renderer=observation_renderer,
            policy_runner=policy_runner,
            policy_runners=policy_runners,
        )

    def _target_object_id(self, action: GroundAction) -> Optional[int]:
        if not action.args or not action.args[0].startswith("object"):
            return None
        return MuJoCoPredicateEvaluator.object_id(action.args[0])

    def _is_physically_attached(self, object_id: Optional[int]) -> bool:
        if object_id is None:
            return False
        if (
            getattr(self.env, "_move_align_object_attached", False)
            and getattr(self.env, "_attached_obj_id", None) == object_id
        ):
            return True

        weld_lookup = getattr(self.env, "_attachment_weld_id", None)
        if object_id == 0 and callable(weld_lookup):
            weld_id = int(weld_lookup())
            eq_active = getattr(self.env.data, "eq_active", ())
            if 0 <= weld_id < len(eq_active) and bool(eq_active[weld_id]):
                return True
        return False

    def _placement_satisfied(self, action: GroundAction) -> bool:
        if len(action.args) < 2 or not action.args[1].startswith("container"):
            return False
        evaluator = self.postcondition_monitor.predicate_evaluator
        return bool(
            evaluator.evaluate_literal(
                GroundLiteral("in", (action.args[0], action.args[1]))
            )
            and evaluator.evaluate_literal(GroundLiteral("handempty"))
        )

    def execute(self, action: GroundAction, max_steps: int) -> GenericExecutionResult:
        if max_steps <= 0:
            raise ValueError("max_steps must be positive")

        prepared_goal = self.controller.prepare_goal(action)
        target_object_id = self._target_object_id(action)
        attachment_first_step = (
            0 if self._is_physically_attached(target_object_id) else None
        )
        placement_first_step = 0 if self._placement_satisfied(action) else None

        def physical_diagnostics():
            return PhysicalExecutionDiagnostics(
                target_object_id=target_object_id,
                attachment_observed=attachment_first_step is not None,
                attachment_first_step=attachment_first_step,
                placement_observed=placement_first_step is not None,
                placement_first_step=placement_first_step,
            )

        gripper_filter = PDDLGripperActionFilter.from_action(
            action,
            self.postcondition_monitor,
            enabled=self.constrain_gripper,
        )
        checks = self.postcondition_monitor.evaluate(action)
        if checks and all(check.value for check in checks):
            return GenericExecutionResult(
                action,
                True,
                0,
                checks,
                None,
                gripper_filter.summary(),
                dict(self.controller.diagnostics()),
                physical_diagnostics(),
            )

        last_control = None
        for step in range(1, max_steps + 1):
            policy_control = self.controller.action(prepared_goal)
            last_control = gripper_filter.apply(policy_control, step)
            self.env.step(last_control)
            if (
                attachment_first_step is None
                and self._is_physically_attached(target_object_id)
            ):
                attachment_first_step = step
            if placement_first_step is None and self._placement_satisfied(action):
                placement_first_step = step
            checks = self.postcondition_monitor.evaluate(action)
            if checks and all(check.value for check in checks):
                return GenericExecutionResult(
                    action,
                    True,
                    step,
                    checks,
                    last_control.copy(),
                    gripper_filter.summary(),
                    dict(self.controller.diagnostics()),
                    physical_diagnostics(),
                )

        return GenericExecutionResult(
            action,
            False,
            max_steps,
            checks,
            None if last_control is None else last_control.copy(),
            gripper_filter.summary(),
            dict(self.controller.diagnostics()),
            physical_diagnostics(),
        )


# Compatibility path for the unfinished Delta-1 checkpoint. Production code
# should use GoalRendererRegistry + SCRLPolicyRunner + PostconditionMonitor +
# GenericActionExecutor above.
DeterministicSCRLCheckpointPolicy = SCRLPolicyRunner


class RuntimeAlignGoalRenderer(AlignGoalRenderer):
    """Backward-compatible adapter used by the Milestone-2 align smoke tests."""

    def __init__(
        self,
        env,
        image_size: int = DEFAULT_IMAGE_SIZE,
        camera_name: str = DEFAULT_CAMERA_NAME,
        ik_solver: Optional[Callable] = None,
        rgb_renderer: Optional[Callable] = None,
    ):
        observation_renderer = RGBObservationRenderer(
            env, image_size, camera_name, rgb_renderer
        )
        super().__init__(env, observation_renderer, ik_solver)

    def render_current(self) -> np.ndarray:
        return self.observation_renderer.render_current()

    def render_goal(self, object_name: str) -> np.ndarray:
        return self.render(GroundAction("align", (object_name,)))


@dataclass(frozen=True)
class AlignExecutionResult:
    action: GroundAction
    success: bool
    steps: int
    final_alignment_details: dict


class AlignActionExecutor:
    """Delta-1 compatibility executor with a policy-preserving hold-open filter."""

    def __init__(
        self,
        env,
        policy: SCRLPolicyRunner,
        goal_renderer: Optional[RuntimeAlignGoalRenderer] = None,
        predicate_evaluator: Optional[MuJoCoPredicateEvaluator] = None,
    ):
        self.env = unwrap_env(env)
        self.policy = policy
        self.goal_renderer = goal_renderer or RuntimeAlignGoalRenderer(self.env)
        self.predicate_evaluator = predicate_evaluator or MuJoCoPredicateEvaluator(
            self.env
        )

    def execute(self, action: GroundAction, max_steps: int) -> AlignExecutionResult:
        if action.name != "align" or len(action.args) != 1:
            raise ValueError(
                f"AlignActionExecutor accepts only '(align object_i)', got {action}"
            )
        if max_steps <= 0:
            raise ValueError("max_steps must be positive")

        object_name = action.args[0]
        object_id = self.predicate_evaluator.object_id(object_name)
        if object_id not in tuple(int(i) for i in self.env.objects):
            raise ValueError(f"Target {object_name!r} is not active in this scene")
        self.env.target_obj_id = object_id
        desired_goal = self.goal_renderer.render_goal(object_name)
        gripper_filter = PDDLGripperActionFilter(GRIPPER_MODE_HOLD_OPEN)

        for step in range(max_steps + 1):
            success = self.predicate_evaluator.evaluate_positive(
                "gripper-aligned", (object_name,)
            )
            if success or step == max_steps:
                details = dict(
                    self.env._curriculum_gripper_alignment_details(object_id)
                )
                return AlignExecutionResult(action, bool(success), step, details)
            current = self.goal_renderer.render_current()
            control = gripper_filter.apply(
                self.policy.action(current, desired_goal), step=step + 1
            )
            self.env.step(control)
