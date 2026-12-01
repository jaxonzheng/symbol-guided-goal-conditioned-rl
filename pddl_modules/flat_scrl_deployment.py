"""Planner-free SCRL evaluation on the complete two-object task.

This module deliberately contains no symbolic planner, grounded actions, primitive
sequencing, replanning, or goal switching.  One full-task RGB goal is rendered
transactionally after reset and remains fixed for the entire physical rollout.
"""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
from typing import Any, Dict, Mapping, Optional, Sequence, Tuple

import numpy as np

from pddl_modules.align_deployment import (
    CURRICULUM_MIN_PLACEMENT_DISTANCE,
    DEFAULT_IMAGE_SIZE,
    RGBObservationRenderer,
    SCRLPolicyRunner,
    _SimulatorStateSnapshot,
)
from pddl_modules.pddl_predicate_evaluator import (
    MuJoCoPredicateEvaluator,
    unwrap_env,
)


FULL_TASK_GOAL_X_OFFSETS = (-0.06, 0.06)


def flat_deployment_environment_kwargs(
    *,
    num_objects: int = 2,
    scene_xml: str = "simple_scene_two_objects_container.xml",
    goal_problem: str,
) -> Dict[str, Any]:
    """Return the same physical environment configuration as matched deployment."""
    return {
        "num_objects": int(num_objects),
        "scene_xml": str(scene_xml),
        "task_stage": "sequence_pick_place",
        "curriculum_problem_file": str(goal_problem),
        "target_obj_id": 0,
        "debug_step_logging": False,
        "force_pick_grasp_gripper": False,
        "force_place_move_align_gripper": True,
        "pick_grasp_reset_to_pregrasp": False,
        "pick_grasp_attach_mode": "contact",
        "terminate_on_curriculum_success": False,
        "render_mode": "rgb_array",
        "camera_name": "left_front_view",
    }


def _entity_qpos_slice(env, entity_name: str) -> slice:
    import mujoco

    joint_id = mujoco.mj_name2id(
        env.model, mujoco.mjtObj.mjOBJ_JOINT, f"{entity_name}:joint"
    )
    if joint_id < 0:
        raise ValueError(f"No free joint found for {entity_name!r}")
    start = int(env.model.jnt_qposadr[joint_id])
    return slice(start, start + 7)


def _entity_position(env, entity_name: str) -> np.ndarray:
    import mujoco

    body_id = mujoco.mj_name2id(
        env.model, mujoco.mjtObj.mjOBJ_BODY, entity_name
    )
    if body_id < 0:
        raise ValueError(f"No MuJoCo body named {entity_name!r}")
    return np.asarray(env.data.xpos[body_id], dtype=np.float64).copy()


def _body_geom_ids(env, body_name: str) -> Tuple[int, ...]:
    import mujoco

    body_id = mujoco.mj_name2id(env.model, mujoco.mjtObj.mjOBJ_BODY, body_name)
    if body_id < 0:
        raise ValueError(f"No MuJoCo body named {body_name!r}")
    start = int(env.model.body_geomadr[body_id])
    count = int(env.model.body_geomnum[body_id])
    return tuple(range(start, start + count))


def _geom_vertical_half_extent(env, geom_id: int) -> float:
    rotation = np.asarray(env.data.geom_xmat[geom_id]).reshape(3, 3)
    return float(env._geom_vertical_half_extent(geom_id, rotation))


def _container_floor_top(env) -> float:
    import mujoco

    geom_id = mujoco.mj_name2id(
        env.model, mujoco.mjtObj.mjOBJ_GEOM, "container0_base"
    )
    if geom_id < 0:
        raise ValueError("No container0_base collision geometry")
    return float(env.data.geom_xpos[geom_id, 2]) + _geom_vertical_half_extent(
        env, geom_id
    )


def _object_bottom(env, object_name: str) -> float:
    return min(
        float(env.data.geom_xpos[geom_id, 2])
        - _geom_vertical_half_extent(env, geom_id)
        for geom_id in _body_geom_ids(env, object_name)
    )


def _object_vertical_half_extent(env, object_name: str) -> float:
    return max(
        _geom_vertical_half_extent(env, geom_id)
        for geom_id in _body_geom_ids(env, object_name)
    )


def _state_signature(env) -> Mapping[str, Any]:
    env = unwrap_env(env)
    return {
        "qpos": np.asarray(env.data.qpos).copy(),
        "qvel": np.asarray(env.data.qvel).copy(),
        "ctrl": np.asarray(env.data.ctrl).copy(),
        "time": float(env.data.time),
        "eq_active": np.asarray(getattr(env.data, "eq_active", ())).copy(),
        "ctrl_target": np.asarray(getattr(env, "_ctrl_target", ())).copy(),
        "attached_object_id": getattr(env, "_attached_obj_id", None),
        "attachment_marker": bool(
            getattr(env, "_move_align_object_attached", False)
        ),
    }


def compare_state_signatures(
    before: Mapping[str, Any], after: Mapping[str, Any]
) -> Mapping[str, Any]:
    array_fields = ("qpos", "qvel", "ctrl", "eq_active", "ctrl_target")
    max_abs = {}
    arrays_equal = True
    for name in array_fields:
        lhs = np.asarray(before[name])
        rhs = np.asarray(after[name])
        equal = lhs.shape == rhs.shape and np.array_equal(lhs, rhs)
        arrays_equal = arrays_equal and equal
        max_abs[name] = (
            0.0
            if lhs.size == 0 and rhs.size == 0
            else float(np.max(np.abs(lhs - rhs)))
        )
    scalar_equal = all(
        before[name] == after[name]
        for name in ("time", "attached_object_id", "attachment_marker")
    )
    return {
        "exact": bool(arrays_equal and scalar_equal),
        "max_abs_difference": max_abs,
        "time_equal": bool(before["time"] == after["time"]),
        "attachment_state_equal": bool(
            before["attached_object_id"] == after["attached_object_id"]
            and before["attachment_marker"] == after["attachment_marker"]
        ),
    }


@dataclass(frozen=True)
class FullTaskGoal:
    encoded_rgb: np.ndarray
    target_positions: Mapping[str, Tuple[float, float, float]]
    predicate_checks: Mapping[str, bool]
    gripper_open: bool
    object_separation_m: float
    sha256: str


class FullTaskGoalRenderer:
    """Render both objects placed in the container with an open, empty hand."""

    def __init__(
        self,
        env,
        observation_renderer: Optional[RGBObservationRenderer] = None,
    ):
        self.env = unwrap_env(env)
        self.observation_renderer = observation_renderer or RGBObservationRenderer(env)
        if tuple(int(i) for i in self.env.objects) != (0, 1):
            raise ValueError("The complete flat task requires exactly object0 and object1")

    def render(self) -> FullTaskGoal:
        import mujoco

        container = _entity_position(self.env, "container0")
        floor_top = _container_floor_top(self.env)
        target_positions = {
            f"object{object_id}": np.array(
                [
                    container[0] + FULL_TASK_GOAL_X_OFFSETS[object_id],
                    container[1],
                    floor_top
                    + _object_vertical_half_extent(
                        self.env, f"object{object_id}"
                    ),
                ],
                dtype=np.float64,
            )
            for object_id in (0, 1)
        }
        separation = float(
            np.linalg.norm(target_positions["object0"][:2] - target_positions["object1"][:2])
        )
        if separation < CURRICULUM_MIN_PLACEMENT_DISTANCE:
            raise RuntimeError(
                "Full-task goal positions are not collision-clear: "
                f"{separation:.6f} m"
            )

        with _SimulatorStateSnapshot(self.env):
            qpos = self.env.data.qpos.copy()
            qvel = np.zeros(self.env.model.nv, dtype=np.float64)
            for object_name, position in target_positions.items():
                entity_slice = _entity_qpos_slice(self.env, object_name)
                qpos[entity_slice.start : entity_slice.start + 3] = position

            open_qpos = float(self.env.model.actuator_ctrlrange[3, 1])
            self.env._set_gripper_qpos(qpos, open_qpos)
            self.env._attached_obj_id = None
            self.env._move_align_object_attached = False
            if hasattr(self.env, "_set_object_attachment_active"):
                self.env._set_object_attachment_active(False)
            self.env.set_state(qpos, qvel)
            if hasattr(self.env, "_ctrl_target"):
                self.env._ctrl_target[3] = open_qpos
            self.env.data.ctrl[3] = open_qpos
            mujoco.mj_forward(self.env.model, self.env.data)

            evaluator = MuJoCoPredicateEvaluator(
                self.env, object_ids=(0, 1), container_ids=(0,)
            )
            checks = {
                "in_object0_container0": evaluator.evaluate_positive(
                    "in", ("object0", "container0")
                ),
                "in_object1_container0": evaluator.evaluate_positive(
                    "in", ("object1", "container0")
                ),
                "handempty": evaluator.evaluate_positive("handempty", ()),
            }
            support_gaps = {
                f"object{object_id}": float(
                    _object_bottom(self.env, f"object{object_id}")
                    - _container_floor_top(self.env)
                )
                for object_id in (0, 1)
            }
            checks.update(
                {
                    f"supported_object{object_id}": abs(
                        support_gaps[f"object{object_id}"]
                    )
                    <= 1e-6
                    for object_id in (0, 1)
                }
            )
            gripper_open = bool(self.env._curriculum_gripper_is_open())
            encoded = self.observation_renderer.render_current().copy()

        if not all(checks.values()) or not gripper_open:
            raise RuntimeError(
                "Could not construct a valid complete-task RGB goal: "
                f"predicates={checks}, gripper_open={gripper_open}"
            )
        expected = 3 * DEFAULT_IMAGE_SIZE * DEFAULT_IMAGE_SIZE
        if encoded.shape != (expected,) or not np.all(np.isfinite(encoded)):
            raise RuntimeError(f"Invalid encoded goal shape/content: {encoded.shape}")

        return FullTaskGoal(
            encoded_rgb=encoded,
            target_positions={
                name: tuple(float(value) for value in position)
                for name, position in target_positions.items()
            },
            predicate_checks={name: bool(value) for name, value in checks.items()},
            gripper_open=gripper_open,
            object_separation_m=separation,
            sha256=hashlib.sha256(encoded.tobytes()).hexdigest(),
        )


def _physically_attached(env, object_id: int) -> bool:
    env = unwrap_env(env)
    if (
        bool(getattr(env, "_move_align_object_attached", False))
        and getattr(env, "_attached_obj_id", None) == object_id
    ):
        return True
    weld_lookup = getattr(env, "_attachment_weld_id", None)
    if object_id == 0 and callable(weld_lookup):
        weld_id = int(weld_lookup())
        eq_active = np.asarray(getattr(env.data, "eq_active", ()))
        if 0 <= weld_id < eq_active.size and bool(eq_active[weld_id]):
            return getattr(env, "_attached_obj_id", object_id) in (None, object_id)
    return False


def physical_status(env) -> Mapping[str, Any]:
    env = unwrap_env(env)
    evaluator = MuJoCoPredicateEvaluator(env, object_ids=(0, 1), container_ids=(0,))
    handempty = bool(evaluator.evaluate_positive("handempty", ()))
    attached = {
        f"object{object_id}": _physically_attached(env, object_id)
        for object_id in (0, 1)
    }
    inside = {
        f"object{object_id}": bool(
            evaluator.evaluate_positive(
                "in", (f"object{object_id}", "container0")
            )
        )
        for object_id in (0, 1)
    }
    placed = {name: bool(value and handempty) for name, value in inside.items()}
    return {
        "attached": attached,
        "inside_container": inside,
        "placed_and_handempty": placed,
        "handempty": handempty,
        "full_task_success": bool(all(inside.values()) and handempty),
        "gripper_open": bool(env._curriculum_gripper_is_open()),
        "attached_object_id": getattr(env, "_attached_obj_id", None),
        "object_positions": {
            f"object{object_id}": [
                float(value)
                for value in env.get_body_com(f"object{object_id}").copy()
            ]
            for object_id in (0, 1)
        },
    }


class FlatSCRLEpisodeRunner:
    """Run one fixed-goal SCRL rollout without any task decomposition."""

    def __init__(
        self,
        env,
        policy_runner: SCRLPolicyRunner,
        observation_renderer: RGBObservationRenderer,
        total_horizon: int = 2400,
        trace_stride: int = 25,
    ):
        if total_horizon <= 0:
            raise ValueError("total_horizon must be positive")
        self.env = unwrap_env(env)
        self.policy_runner = policy_runner
        self.observation_renderer = observation_renderer
        self.total_horizon = int(total_horizon)
        self.trace_stride = max(1, int(trace_stride))

    def run(self, seed: int) -> Tuple[Mapping[str, Any], np.ndarray]:
        self.env.reset(seed=int(seed))
        initial_status = physical_status(self.env)
        before = _state_signature(self.env)
        goal = FullTaskGoalRenderer(self.env, self.observation_renderer).render()
        leak_check = compare_state_signatures(before, _state_signature(self.env))
        if not leak_check["exact"]:
            raise RuntimeError(f"Goal rendering changed live simulator state: {leak_check}")

        first_grasp = {"object0": None, "object1": None}
        first_placement = {"object0": None, "object1": None}
        first_full_task = None
        trace = []
        actions = []
        terminated = False
        truncated = False
        steps = 0

        for step in range(self.total_horizon):
            current = self.observation_renderer.render_current()
            action = self.policy_runner.action(current, goal.encoded_rgb)
            actions.append(np.asarray(action, dtype=np.float32).copy())
            _, _, terminated, truncated, _ = self.env.step(action)
            steps = step + 1
            status = physical_status(self.env)

            for object_name in ("object0", "object1"):
                if status["attached"][object_name] and first_grasp[object_name] is None:
                    first_grasp[object_name] = steps
                if (
                    status["placed_and_handempty"][object_name]
                    and first_placement[object_name] is None
                ):
                    first_placement[object_name] = steps
            if status["full_task_success"] and first_full_task is None:
                first_full_task = steps

            if step % self.trace_stride == 0 or terminated or truncated:
                trace.append({"step": steps, "action": action.tolist(), **status})
            if terminated or truncated:
                break

        final_status = physical_status(self.env)
        action_array = np.asarray(actions, dtype=np.float32)
        grasp_count = sum(value is not None for value in first_grasp.values())
        placement_count = sum(value is not None for value in first_placement.values())
        if final_status["full_task_success"]:
            failure_category = "success"
        elif first_full_task is not None:
            failure_category = "full_task_success_not_retained"
        elif grasp_count == 0:
            failure_category = "no_physical_grasp"
        elif placement_count == 0:
            failure_category = "grasp_without_placement"
        elif placement_count == 1 and grasp_count == 1:
            failure_category = "one_object_placed_other_not_grasped"
        elif placement_count == 1:
            failure_category = "one_object_placed_other_not_placed"
        else:
            failure_category = "placements_not_simultaneously_retained"
        result = {
            "schema_version": 1,
            "controller": "flat_scrl",
            "seed": int(seed),
            "checkpoint": str(self.policy_runner.checkpoint_path),
            "planner_invoked": False,
            "symbolic_action_sequence_used": False,
            "manual_primitive_sequence_used": False,
            "replanning_used": False,
            "goal_switch_count": 0,
            "gripper_constraints_used": False,
            "total_horizon": self.total_horizon,
            "total_steps": steps,
            "environment_terminated": bool(terminated),
            "environment_truncated": bool(truncated),
            "termination_reason": (
                "environment_terminated"
                if terminated
                else "environment_truncated"
                if truncated
                else "horizon_exhausted"
            ),
            "flat_failure_category": failure_category,
            "goal": {
                "fixed_for_entire_episode": True,
                "encoding": "SCRL RGB 48x48 CHW-compatible flattened",
                "shape": list(goal.encoded_rgb.shape),
                "sha256": goal.sha256,
                "target_positions": goal.target_positions,
                "predicate_checks": goal.predicate_checks,
                "gripper_open": goal.gripper_open,
                "object_separation_m": goal.object_separation_m,
                "state_leak_check": leak_check,
            },
            "initial_status": initial_status,
            "final_status": final_status,
            "metrics": {
                "object0_physical_grasp": {
                    "ever": first_grasp["object0"] is not None,
                    "first_step": first_grasp["object0"],
                    "endpoint": final_status["attached"]["object0"],
                },
                "object0_placement": {
                    "ever": first_placement["object0"] is not None,
                    "first_step": first_placement["object0"],
                    "endpoint": final_status["placed_and_handempty"]["object0"],
                },
                "object1_physical_grasp": {
                    "ever": first_grasp["object1"] is not None,
                    "first_step": first_grasp["object1"],
                    "endpoint": final_status["attached"]["object1"],
                },
                "object1_placement": {
                    "ever": first_placement["object1"] is not None,
                    "first_step": first_placement["object1"],
                    "endpoint": final_status["placed_and_handempty"]["object1"],
                },
                "full_task_success": {
                    "ever": first_full_task is not None,
                    "first_step": first_full_task,
                    "endpoint": final_status["full_task_success"],
                },
            },
            "action_statistics": {
                "minimum": action_array.min(axis=0).tolist(),
                "maximum": action_array.max(axis=0).tolist(),
                "mean": action_array.mean(axis=0).tolist(),
                "saturated_fraction": np.mean(
                    np.abs(action_array) >= 1.0 - 1e-6, axis=0
                ).tolist(),
            },
            "trace_stride": self.trace_stride,
            "trace": trace,
        }
        return result, goal.encoded_rgb


def decode_scrl_rgb(encoded: Sequence[float], image_size: int = 48) -> np.ndarray:
    array = np.asarray(encoded, dtype=np.float32).reshape(3, image_size, image_size)
    return np.clip(array.transpose(2, 1, 0) * 255.0, 0, 255).astype(np.uint8)
