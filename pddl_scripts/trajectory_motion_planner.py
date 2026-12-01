#!/usr/bin/env python3
"""
Trajectory Motion Planning Pipeline: sampled poses → IK → RRTConnect → trajectory

Usage:
    python pddl_scripts/trajectory_motion_planner.py
    python pddl_scripts/trajectory_motion_planner.py --input json_samples/sampled_states_align_1samples.json
"""

import sys
import json
from pathlib import Path
import numpy as np
from typing import Tuple, List, Optional, Dict, Any
from scipy.spatial import KDTree
from scipy.spatial.transform import Rotation

repo_root = Path(__file__).parent.parent
sys.path.insert(0, str(repo_root))

from stretch_env.stretch_pick_env import StretchPickEnv
from stretch_env.stretch_pick_env import (
    IDX_ARM_L0,
    IDX_ARM_L1,
    IDX_ARM_L2,
    IDX_ARM_L3,
    IDX_BASE_X,
    IDX_GRIPPER,
    IDX_GRIPPER_LEFT,
    IDX_GRIPPER_RIGHT,
    IDX_LIFT,
    IDX_OBJ_X,
    IDX_WRIST_PITCH,
    IDX_WRIST_ROLL,
    IDX_WRIST_YAW,
)
from pddl_modules.pddl_predicates import (
    ALIGNMENT_FRONT_MARGIN,
    ALIGNMENT_X_TOLERANCE,
    ALIGNMENT_Z_OFFSET,
    check_alignment,
)

STRETCH_CONTROL_DELTA_SCALE = np.array([0.017, 0.015, 0.015, 0.05], dtype=np.float64)


class RRTConnectPlanner:
    """
    RRTConnect bidirectional motion planner.
    
    Builds two RRTs from start and goal, attempts to connect them.
    """
    
    def __init__(
        self,
        env,
        max_iterations: int = 5000,
        step_size: float = 0.1,
        goal_sample_rate: float = 0.1,
        timeout: float = 30.0,
    ):
        """
        Args:
            env: MuJoCo environment with collision checking
            max_iterations: Maximum RRT iterations
            step_size: Maximum step distance in configuration space
            goal_sample_rate: Probability to sample goal directly (vs random)
            timeout: Maximum wall-clock seconds for each RRT planning call
        """
        self.env = env
        self.max_iterations = max_iterations
        self.step_size = step_size
        self.goal_sample_rate = goal_sample_rate
        self.timeout = timeout
        self.planning_indices = np.array([
            IDX_BASE_X,
            IDX_LIFT,
            IDX_ARM_L3,
            IDX_ARM_L2,
            IDX_ARM_L1,
            IDX_ARM_L0,
            IDX_WRIST_YAW,
            IDX_WRIST_PITCH,
            IDX_WRIST_ROLL,
            IDX_GRIPPER,
            IDX_GRIPPER_LEFT,
            IDX_GRIPPER_RIGHT,
        ], dtype=int)
        self._sample_base_config = None
        self.allowed_object_contact_ids = set()

        # RRT operates on full MuJoCo qpos, not joint-count vectors.
        self.qpos_limits_low, self.qpos_limits_high = self._build_qpos_limits()

    def _build_qpos_limits(self) -> Tuple[np.ndarray, np.ndarray]:
        """Build qpos-shaped limits from MuJoCo joint ranges."""
        qpos_low = self.env.data.qpos.copy()
        qpos_high = self.env.data.qpos.copy()

        for joint_id in range(self.env.model.njnt):
            qpos_addr = int(self.env.model.jnt_qposadr[joint_id])
            joint_range = self.env.model.jnt_range[joint_id]
            if qpos_addr >= self.env.model.nq:
                continue

            low, high = float(joint_range[0]), float(joint_range[1])
            if low < high:
                qpos_low[qpos_addr] = low
                qpos_high[qpos_addr] = high

        return qpos_low, qpos_high
    
    def _random_config(self) -> np.ndarray:
        """Sample a full qpos while only varying robot-controlled joints."""
        if self._sample_base_config is None:
            q = self.env.data.qpos.copy()
        else:
            q = self._sample_base_config.copy()

        q[self.planning_indices] = np.random.uniform(
            self.qpos_limits_low[self.planning_indices],
            self.qpos_limits_high[self.planning_indices],
        )
        return q
    
    def _distance(self, q1: np.ndarray, q2: np.ndarray) -> float:
        """Euclidean distance over robot-controlled qpos dimensions."""
        return np.linalg.norm(q1[self.planning_indices] - q2[self.planning_indices])
    
    def _steer(self, q_from: np.ndarray, q_to: np.ndarray) -> np.ndarray:
        """Steer from q_from toward q_to by at most step_size."""
        direction = q_to[self.planning_indices] - q_from[self.planning_indices]
        dist = np.linalg.norm(direction)
        
        if dist < 1e-6:
            return q_to.copy()
        
        # Take step_size toward goal, or reach it if closer
        step = min(self.step_size, dist)
        q_new = q_from.copy()
        q_new[self.planning_indices] = (
            q_from[self.planning_indices]
            + (step / dist) * direction
        )
        
        return q_new

    def _contact_name(self, geom_id: int) -> str:
        """Return a readable name for a contact geom, falling back to its body name."""
        import mujoco

        geom_name = mujoco.mj_id2name(self.env.model, mujoco.mjtObj.mjOBJ_GEOM, geom_id)
        if geom_name:
            return geom_name.lower()

        body_id = int(self.env.model.geom_bodyid[geom_id])
        body_name = mujoco.mj_id2name(self.env.model, mujoco.mjtObj.mjOBJ_BODY, body_id)
        return (body_name or f"geom_{geom_id}").lower()

    @staticmethod
    def _is_object_name(name: str) -> bool:
        return name.startswith("object")

    @staticmethod
    def _object_id_from_name(name: str) -> Optional[int]:
        if not name.startswith("object"):
            return None
        suffix = name[len("object"):]
        digits = []
        for ch in suffix:
            if ch.isdigit():
                digits.append(ch)
            else:
                break
        return int("".join(digits)) if digits else None

    @staticmethod
    def _is_support_name(name: str) -> bool:
        return any(token in name for token in ("floor", "table"))

    @staticmethod
    def _is_gripper_name(name: str) -> bool:
        return any(token in name for token in ("gripper", "finger", "rubber_tip", "sg3"))

    def _is_allowed_contact(self, geom1: int, geom2: int) -> bool:
        name1 = self._contact_name(geom1)
        name2 = self._contact_name(geom2)

        support1 = self._is_support_name(name1)
        support2 = self._is_support_name(name2)
        object1 = self._is_object_name(name1)
        object2 = self._is_object_name(name2)
        gripper1 = self._is_gripper_name(name1)
        gripper2 = self._is_gripper_name(name2)
        object_id1 = self._object_id_from_name(name1)
        object_id2 = self._object_id_from_name(name2)

        # The simplified gripper model can report internal contacts when the
        # fingers are closed. Those should not block high-level pick planning.
        if gripper1 and gripper2:
            return True

        # During object-moving skills, the final trajectory restores the object
        # motion separately. Allow contacts with those moving objects while RRT
        # searches robot qpos in a frozen scene.
        if object_id1 in self.allowed_object_contact_ids:
            return True
        if object_id2 in self.allowed_object_contact_ids:
            return True

        # At a table-top grasp pose, the gripper/fingers may lightly contact the
        # table. For pick-mode planning this is expected around attachment and
        # should not make the lift phase impossible to start.
        if self.allowed_object_contact_ids:
            if support1 and gripper2:
                return True
            if support2 and gripper1:
                return True

        # Floor/table support contacts are expected in this scene.
        if support1 and support2:
            return True
        if support1 and object2:
            return True
        if support2 and object1:
            return True
        if "floor" in name1 or "floor" in name2:
            return True

        return False
    
    def _blocking_contacts_at(self, q: np.ndarray) -> Dict[Tuple[str, str], int]:
        """Return disallowed contact pairs at one configuration."""
        import mujoco

        self.env.set_state(q, np.zeros(self.env.model.nv))
        mujoco.mj_forward(self.env.model, self.env.data)

        contacts = {}
        for contact_idx in range(self.env.data.ncon):
            contact = self.env.data.contact[contact_idx]
            if self._is_allowed_contact(contact.geom1, contact.geom2):
                continue

            pair = tuple(sorted((
                self._contact_name(contact.geom1),
                self._contact_name(contact.geom2),
            )))
            contacts[pair] = contacts.get(pair, 0) + 1

        return contacts

    def _direct_path_blocking_contacts(
        self,
        q1: np.ndarray,
        q2: np.ndarray,
        num_checks: int = 20,
    ) -> Dict[Tuple[str, str], int]:
        """Return disallowed contacts seen while interpolating q1 -> q2."""
        contacts = {}
        for i in range(num_checks + 1):
            t = i / num_checks
            q = (1 - t) * q1 + t * q2
            for pair, count in self._blocking_contacts_at(q).items():
                contacts[pair] = contacts.get(pair, 0) + count
        return contacts

    @staticmethod
    def _format_contact_summary(contacts: Dict[Tuple[str, str], int], limit: int = 8) -> str:
        if not contacts:
            return "none"

        sorted_contacts = sorted(contacts.items(), key=lambda item: item[1], reverse=True)
        parts = [
            f"{name1} <-> {name2}: {count}"
            for (name1, name2), count in sorted_contacts[:limit]
        ]
        if len(sorted_contacts) > limit:
            parts.append(f"... +{len(sorted_contacts) - limit} more")
        return "; ".join(parts)

    def print_failure_diagnostics(
        self,
        q_start: np.ndarray,
        q_goal: np.ndarray,
        label: str = "RRT failure diagnostics",
    ) -> None:
        """Print useful collision diagnostics after RRT fails."""
        start_contacts = self._blocking_contacts_at(q_start)
        goal_contacts = self._blocking_contacts_at(q_goal)
        direct_contacts = self._direct_path_blocking_contacts(q_start, q_goal)

        print(f"  {label}:")
        print(f"    start collision-free: {not bool(start_contacts)}")
        print(f"    goal collision-free:  {not bool(goal_contacts)}")
        print(f"    direct path free:     {not bool(direct_contacts)}")
        print(f"    start contacts:       {self._format_contact_summary(start_contacts)}")
        print(f"    goal contacts:        {self._format_contact_summary(goal_contacts)}")
        print(f"    direct path contacts: {self._format_contact_summary(direct_contacts)}")

    def _is_collision_free(self, q1: np.ndarray, q2: np.ndarray, num_checks: int = 10) -> bool:
        """
        Check if linear path from q1 to q2 is collision-free.
        
        Args:
            q1: Start configuration
            q2: End configuration
            num_checks: Number of interpolation points to check
        
        Returns:
            True if path is collision-free
        """
        import mujoco
        
        for i in range(num_checks + 1):
            t = i / num_checks
            q = (1 - t) * q1 + t * q2
            
            # Set configuration and check collisions
            self.env.set_state(q, np.zeros(self.env.model.nv))
            mujoco.mj_forward(self.env.model, self.env.data)
            
            for contact_idx in range(self.env.data.ncon):
                contact = self.env.data.contact[contact_idx]
                if not self._is_allowed_contact(contact.geom1, contact.geom2):
                    return False
        
        return True
    
    def plan(
        self,
        q_start: np.ndarray,
        q_goal: np.ndarray,
        timeout: Optional[float] = None,
    ) -> Optional[List[np.ndarray]]:
        """
        Plan trajectory from start to goal using RRTConnect.
        
        Args:
            q_start: Start configuration
            q_goal: Goal configuration
            timeout: Planning timeout in seconds; defaults to the planner setting
        
        Returns:
            List of configurations (trajectory) or None if planning failed
        """
        import time
        if timeout is None:
            timeout = self.timeout
        start_time = time.time()

        if self._is_collision_free(q_start, q_goal):
            print("  ✓ Direct start-goal path is collision-free")
            return [q_start.copy(), q_goal.copy()]
        
        # Initialize trees: list of (config, parent_idx, distance_from_root)
        tree_start = [(q_start, -1, 0.0)]
        tree_goal = [(q_goal, -1, 0.0)]
        self._sample_base_config = q_start.copy()
        
        print(f"RRTConnect: Planning from start to goal...")
        print(f"  Start: {q_start[:3]}...")
        print(f"  Goal:  {q_goal[:3]}...")
        
        for iteration in range(self.max_iterations):
            elapsed = time.time() - start_time
            if elapsed > timeout:
                print(f"  ✗ Timeout after {elapsed:.1f}s")
                return None
            
            # Random sample (or goal)
            if np.random.random() < self.goal_sample_rate:
                q_rand = q_goal
            else:
                q_rand = self._random_config()
            
            # Grow start tree toward q_rand
            q_near_start_idx, q_near_start = self._nearest_in_tree(q_rand, tree_start)
            q_new_start = self._steer(q_near_start, q_rand)
            
            if self._is_collision_free(q_near_start, q_new_start):
                tree_start.append((q_new_start, q_near_start_idx, 
                                 self._distance(q_new_start, q_start)))
                
                # Try to extend goal tree toward q_new_start
                q_near_goal_idx, q_near_goal = self._nearest_in_tree(q_new_start, tree_goal)
                q_new_goal = self._steer(q_near_goal, q_new_start)
                
                if self._is_collision_free(q_near_goal, q_new_goal):
                    tree_goal.append((q_new_goal, q_near_goal_idx,
                                    self._distance(q_new_goal, q_goal)))
                    
                    # Check if trees connected
                    if self._distance(q_new_start, q_new_goal) < self.step_size:
                        print(f"  ✓ Connected after {iteration} iterations ({elapsed:.2f}s)")
                        # Reconstruct path
                        path_start = self._reconstruct_path(len(tree_start) - 1, tree_start)
                        path_goal = self._reconstruct_path(len(tree_goal) - 1, tree_goal)
                        path_goal.reverse()
                        
                        trajectory = path_start + path_goal
                        if self._distance(trajectory[0], q_start) > self._distance(trajectory[-1], q_start):
                            trajectory.reverse()
                        return trajectory
                
                # Swap trees
                tree_start, tree_goal = tree_goal, tree_start
        
        print(f"  ✗ Failed to connect after {self.max_iterations} iterations")
        return None
    
    def _nearest_in_tree(self, q: np.ndarray, tree: List) -> Tuple[int, np.ndarray]:
        """Find nearest configuration in tree to q."""
        min_dist = float('inf')
        nearest_idx = 0
        
        for i, (config, _, _) in enumerate(tree):
            dist = self._distance(q, config)
            if dist < min_dist:
                min_dist = dist
                nearest_idx = i
        
        return nearest_idx, tree[nearest_idx][0]
    
    def _reconstruct_path(self, node_idx: int, tree: List) -> List[np.ndarray]:
        """Reconstruct path from root to node."""
        path = []
        current_idx = node_idx
        
        while current_idx >= 0:
            path.append(tree[current_idx][0])
            current_idx = tree[current_idx][1]
        
        path.reverse()
        return path

    def resample_trajectory(self, trajectory: List[np.ndarray], num_steps: int) -> List[np.ndarray]:
        """
        Resample a variable-length RRT path to a fixed number of waypoints.

        The interpolation spacing is measured only over robot-controlled qpos
        dimensions, which keeps the training trajectory consistent with the
        configuration space used by the planner.
        """
        if num_steps < 2:
            raise ValueError("num_steps must be at least 2")

        if not trajectory:
            return []

        if len(trajectory) == 1:
            return [trajectory[0].copy() for _ in range(num_steps)]

        segment_lengths = np.array([
            self._distance(trajectory[i], trajectory[i + 1])
            for i in range(len(trajectory) - 1)
        ])
        cumulative = np.concatenate(([0.0], np.cumsum(segment_lengths)))
        total_length = cumulative[-1]

        if total_length < 1e-9:
            return [trajectory[0].copy() for _ in range(num_steps)]

        target_distances = np.linspace(0.0, total_length, num_steps)
        resampled = []
        segment_idx = 0

        for target_distance in target_distances:
            while (
                segment_idx < len(segment_lengths) - 1
                and cumulative[segment_idx + 1] < target_distance
            ):
                segment_idx += 1

            segment_start = cumulative[segment_idx]
            segment_length = segment_lengths[segment_idx]
            if segment_length < 1e-9:
                alpha = 0.0
            else:
                alpha = (target_distance - segment_start) / segment_length

            q = (
                (1.0 - alpha) * trajectory[segment_idx]
                + alpha * trajectory[segment_idx + 1]
            )
            resampled.append(q)

        return resampled


def ik_solve(env, ee_pos_target: np.ndarray, ee_quat_target: np.ndarray = None, 
             initial_qpos: np.ndarray = None, dt: float = 0.001) -> Optional[np.ndarray]:
    """
    Solve IK to reach ee_pos target using environment's IK solver.
    Only constrains position, not orientation (allows free orientation).
    
    Args:
        env: StretchPickEnv instance with IK solver
        ee_pos_target: Target end-effector position [x, y, z]
        ee_quat_target: Ignored - we use current gripper orientation
        initial_qpos: Initial joint configuration (uses current if None)
        dt: Time step for IK solver
    
    Returns:
        Joint configuration or None if IK failed
    """
    import mujoco
    
    if initial_qpos is not None:
        env.set_state(initial_qpos, np.zeros(env.model.nv))
    
    # Get current qpos and forward kinematics to find EE orientation
    current_qpos = env.data.qpos.copy()
    mujoco.mj_forward(env.model, env.data)
    
    # Get current EE orientation
    ee_site_id = mujoco.mj_name2id(env.model, mujoco.mjtObj.mjOBJ_SITE, "ee_site")
    current_ee_quat = env.data.site_xmat[ee_site_id].reshape(3, 3)
    
    # Convert rotation matrix to quaternion
    import scipy.spatial
    from scipy.spatial.transform import Rotation
    r = Rotation.from_matrix(current_ee_quat)
    current_ee_quat_wxyz = r.as_quat()[[3, 0, 1, 2]]  # Convert [xyzw] to [wxyz]
    
    # Use environment's IK solver
    ik = env.ik
    
    # Set target: position=target, orientation=current (don't force rotation)
    ik.set_target_position(ee_pos_target, current_ee_quat_wxyz)
    ik.update_configuration(current_qpos)
    
    # Run IK solver
    success = ik.converge_ik(dt)
    
    if not success:
        print(f"    ⚠ IK failed to converge for target {ee_pos_target}")
        return None
    
    # Get resulting qpos from configuration
    qpos_result = ik.configuration.q.copy()
    
    # The IK configuration may have different sizes depending on setup:
    # - If 21 DOF: only robot joints
    # - If >21 DOF: full state with one or more free-joint objects
    # In all cases, use robot joints from IK and preserve sampled object qpos.
    full_qpos = env.data.qpos.copy()
    
    if len(qpos_result) >= 21:
        full_qpos[:21] = qpos_result[:21]
    else:
        print(
            f"    ⚠ Unexpected IK configuration size: {len(qpos_result)} "
            "(expected at least 21 robot joints)"
        )
        return None
    
    # Verify we reached the target
    env.set_state(full_qpos, np.zeros(env.model.nv))
    mujoco.mj_forward(env.model, env.data)
    
    # Get actual EE position
    actual_ee_pos = env.data.site_xpos[ee_site_id]
    distance_to_target = np.linalg.norm(actual_ee_pos - ee_pos_target)
    
    if distance_to_target > 0.01:  # 1cm tolerance
        print(f"    ⚠ IK accuracy: {distance_to_target:.4f}m (target reached)")
    
    return full_qpos


def print_robot_pose_after_ik(label: str, env, qpos: np.ndarray, target_ee: np.ndarray = None) -> None:
    """Print the robot/object pose represented by an IK solution."""
    import mujoco

    env.set_state(qpos, np.zeros(env.model.nv))
    mujoco.mj_forward(env.model, env.data)

    arm_ext = (
        qpos[IDX_ARM_L0]
        + qpos[IDX_ARM_L1]
        + qpos[IDX_ARM_L2]
        + qpos[IDX_ARM_L3]
    )
    obj_slice = object_qpos_slice(0, env)
    obj_pos = qpos[obj_slice.start : obj_slice.start + 3]

    ee_site_id = mujoco.mj_name2id(env.model, mujoco.mjtObj.mjOBJ_SITE, "ee_site")
    actual_ee = env.data.site_xpos[ee_site_id].copy()

    print(f"    {label} robot pose after IK:")
    print(f"      base_x:  {qpos[IDX_BASE_X]:+.4f}")
    print(f"      lift:    {qpos[IDX_LIFT]:+.4f}")
    print(f"      arm_ext: {arm_ext:+.4f}")
    print(f"      gripper: {qpos[IDX_GRIPPER]:+.4f}")
    print(f"      object0_pos: ({obj_pos[0]:+.4f}, {obj_pos[1]:+.4f}, {obj_pos[2]:+.4f})")
    print(f"      ee_pos:      ({actual_ee[0]:+.4f}, {actual_ee[1]:+.4f}, {actual_ee[2]:+.4f})")

    if target_ee is not None:
        err = np.linalg.norm(actual_ee - target_ee)
        print(f"      ee_error:   {err:.6f}m")


def apply_sampled_state_to_mujoco(env, state: dict, base_qpos: np.ndarray = None) -> np.ndarray:
    """
    Apply sampled object and gripper state from JSON to MuJoCo before IK.

    This keeps IK, collision checking, and predicate verification aligned with
    the descriptor that produced the target ee_pos.
    """
    import mujoco

    qpos = env.data.qpos.copy() if base_qpos is None else np.array(base_qpos, dtype=float).copy()

    obj_ids = sorted(
        int(key[len("object") : key.index("_pos")])
        for key in state.keys()
        if key.startswith("object") and "_pos" in key
    )

    for obj_id in obj_ids:
        pos_key = f"object{obj_id}_pos"
        quat_key = f"object{obj_id}_quat"
        obj_slice = object_qpos_slice(obj_id, env)
        start = obj_slice.start

        if obj_slice.stop > len(qpos):
            print(f"    ⚠ Skipping object{obj_id}: qpos index {start} is out of range")
            continue

        qpos[start : start + 3] = np.asarray(state[pos_key], dtype=float)
        qpos[start + 3 : start + 7] = np.asarray(state.get(quat_key, [1.0, 0.0, 0.0, 0.0]), dtype=float)

    container_ids = sorted(
        int(key[len("container") : key.index("_pos")])
        for key in state.keys()
        if key.startswith("container") and "_pos" in key
    )

    for container_id in container_ids:
        body_name = f"container{container_id}"
        joint_name = f"container{container_id}:joint"
        joint_id = mujoco.mj_name2id(env.model, mujoco.mjtObj.mjOBJ_JOINT, joint_name)
        if joint_id < 0:
            print(f"    ⚠ Skipping {body_name}: no free joint named {joint_name}")
            continue

        start = int(env.model.jnt_qposadr[joint_id])
        pos_key = f"container{container_id}_pos"
        quat_key = f"container{container_id}_quat"

        if start + 6 >= len(qpos):
            print(f"    ⚠ Skipping {body_name}: qpos index {start} is out of range")
            continue

        qpos[start : start + 3] = np.asarray(state[pos_key], dtype=float)
        qpos[start + 3 : start + 7] = np.asarray(state.get(quat_key, [1.0, 0.0, 0.0, 0.0]), dtype=float)

    gripper_state = state.get("gripper_state")
    if gripper_state is not None:
        gripper_open = gripper_state == "open"
        gripper_slide = float(getattr(env, "_obs_robot_high", [0, 0, 0, 0.04])[3] if gripper_open else -0.02)
        qpos[IDX_GRIPPER] = gripper_slide
        if IDX_GRIPPER_LEFT < len(qpos):
            qpos[IDX_GRIPPER_LEFT] = 10.0 * gripper_slide
        if IDX_GRIPPER_RIGHT < len(qpos):
            qpos[IDX_GRIPPER_RIGHT] = 10.0 * gripper_slide

    env.set_state(qpos, np.zeros(env.model.nv))
    mujoco.mj_forward(env.model, env.data)
    return qpos


def object_qpos_slice(obj_id: int, env=None) -> slice:
    """Return the qpos slice for an object's free joint."""
    if env is not None:
        import mujoco

        joint_name = f"object{obj_id}:joint"
        joint_id = mujoco.mj_name2id(env.model, mujoco.mjtObj.mjOBJ_JOINT, joint_name)
        if joint_id >= 0:
            start = int(env.model.jnt_qposadr[joint_id])
            return slice(start, start + 7)

    start = IDX_OBJ_X + obj_id * 7
    return slice(start, start + 7)


def body_pose_from_qpos(env, qpos: np.ndarray, body_name: str) -> Tuple[np.ndarray, Rotation]:
    """Return a body pose after applying a full MuJoCo qpos."""
    import mujoco

    body_id = mujoco.mj_name2id(env.model, mujoco.mjtObj.mjOBJ_BODY, body_name)
    if body_id < 0:
        raise ValueError(f"Body '{body_name}' not found in MuJoCo model")

    env.set_state(np.asarray(qpos, dtype=np.float64), np.zeros(env.model.nv))
    mujoco.mj_forward(env.model, env.data)

    pos = env.data.xpos[body_id].copy()
    rot = Rotation.from_matrix(env.data.xmat[body_id].reshape(3, 3).copy())
    return pos, rot


def quat_wxyz_from_rotation(rot: Rotation) -> np.ndarray:
    """Convert scipy xyzw quaternion convention to MuJoCo wxyz convention."""
    quat_xyzw = rot.as_quat()
    return np.array([quat_xyzw[3], quat_xyzw[0], quat_xyzw[1], quat_xyzw[2]])


def apply_attached_object_motion(
    env,
    trajectory: List[np.ndarray],
    q_attach: np.ndarray,
    moving_objects: List[int],
    attach_step: int,
    parent_body: str = "ee_body",
) -> List[np.ndarray]:
    """
    Move attached objects as a rigid child of the gripper body after attachment.

    This keeps the complete qpos waypoints renderable, while deriving object
    pose from the gripper transform instead of interpolating object pose
    independently from start to goal.
    """
    if not moving_objects or not trajectory:
        return trajectory

    attach_step = max(0, min(len(trajectory) - 1, attach_step))
    ee_attach_pos, ee_attach_rot = body_pose_from_qpos(env, q_attach, parent_body)

    attached_offsets = {}
    for obj_id in moving_objects:
        obj_pos, obj_rot = body_pose_from_qpos(env, q_attach, f"object{obj_id}")
        attached_offsets[obj_id] = (
            ee_attach_rot.inv().apply(obj_pos - ee_attach_pos),
            ee_attach_rot.inv() * obj_rot,
        )

    attached = []
    for step, q in enumerate(trajectory):
        q_new = q.copy()
        if step < attach_step:
            attached.append(q_new)
            continue

        # Compute gripper pose with objects held at the attach pose so object
        # free joints never influence the robot forward kinematics query.
        q_probe = q_new.copy()
        for obj_id in moving_objects:
            obj_slice = object_qpos_slice(obj_id, env)
            q_probe[obj_slice] = q_attach[obj_slice]

        ee_pos, ee_rot = body_pose_from_qpos(env, q_probe, parent_body)
        for obj_id, (rel_pos, rel_rot) in attached_offsets.items():
            obj_slice = object_qpos_slice(obj_id, env)
            obj_pos = ee_pos + ee_rot.apply(rel_pos)
            obj_rot = ee_rot * rel_rot
            q_new[obj_slice.start : obj_slice.start + 3] = obj_pos
            q_new[obj_slice.start + 3 : obj_slice.stop] = quat_wxyz_from_rotation(obj_rot)

        attached.append(q_new)

    return attached


def detect_moving_objects(env, q_start: np.ndarray, q_goal: np.ndarray, num_objects: int = 1) -> List[int]:
    """Detect objects whose start and goal free-joint qpos differ."""
    moving = []
    for obj_id in range(num_objects):
        obj_slice = object_qpos_slice(obj_id, env)
        if obj_slice.stop > len(q_start) or obj_slice.stop > len(q_goal):
            continue
        if np.linalg.norm(q_goal[obj_slice] - q_start[obj_slice]) > 1e-5:
            moving.append(obj_id)
    return moving


def freeze_moving_objects_for_planning(
    env,
    q_start: np.ndarray,
    q_goal: np.ndarray,
    moving_objects: List[int],
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Keep moving objects fixed during RRT planning.

    RRT samples only robot-controlled joints. If object qpos differs between the
    start and goal roots, the two trees can become disconnected in unplanned
    object dimensions. Freezing those object qpos during planning lets RRT solve
    the robot motion first; object motion is restored afterward.
    """
    q_start_plan = q_start.copy()
    q_goal_plan = q_goal.copy()

    for obj_id in moving_objects:
        obj_slice = object_qpos_slice(obj_id, env)
        q_goal_plan[obj_slice] = q_start[obj_slice]

    return q_start_plan, q_goal_plan


def interpolate_moving_objects(
    env,
    trajectory: List[np.ndarray],
    q_start: np.ndarray,
    q_goal: np.ndarray,
    moving_objects: List[int],
) -> List[np.ndarray]:
    """
    Add object motion back to a planned robot trajectory.

    This is generic for symbolic effects that change object predicates, e.g.
    on-table -> holding. The object free-joint position is linearly interpolated;
    quaternion is normalized after interpolation.
    """
    if not moving_objects or not trajectory:
        return trajectory

    if len(trajectory) == 1:
        alphas = [1.0]
    else:
        alphas = np.linspace(0.0, 1.0, len(trajectory))

    restored = []
    for q, alpha in zip(trajectory, alphas):
        q_new = q.copy()
        for obj_id in moving_objects:
            obj_slice = object_qpos_slice(obj_id, env)
            start_obj = q_start[obj_slice]
            goal_obj = q_goal[obj_slice]
            q_new[obj_slice.start : obj_slice.start + 3] = (
                (1.0 - alpha) * start_obj[:3] + alpha * goal_obj[:3]
            )

            quat = (1.0 - alpha) * start_obj[3:7] + alpha * goal_obj[3:7]
            quat_norm = np.linalg.norm(quat)
            if quat_norm > 1e-8:
                quat = quat / quat_norm
            q_new[obj_slice.start + 3 : obj_slice.stop] = quat

        restored.append(q_new)

    return restored


def ee_position_from_qpos(env, qpos: np.ndarray) -> np.ndarray:
    """Return ee_site world position for a full MuJoCo qpos."""
    import mujoco

    env.set_state(np.asarray(qpos, dtype=np.float64), np.zeros(env.model.nv))
    mujoco.mj_forward(env.model, env.data)
    ee_site_id = mujoco.mj_name2id(env.model, mujoco.mjtObj.mjOBJ_SITE, "ee_site")
    return env.data.site_xpos[ee_site_id].copy()


def final_alignment_info(env, qpos: np.ndarray, obj_id: int = 0) -> Tuple[bool, float, float, float]:
    """Check whether a final qpos satisfies the aligned predicate."""
    ee_pos = ee_position_from_qpos(env, qpos)
    obj_slice = object_qpos_slice(obj_id, env)
    obj_pos = np.asarray(qpos[obj_slice.start : obj_slice.start + 3], dtype=float)
    aligned = check_alignment(ee_pos, obj_pos)
    dx, dy, dz = ee_pos - obj_pos
    return aligned, float(dx), float(dy), float(dz)


def xy_alignment_info(env, qpos: np.ndarray, obj_id: int = 0) -> Tuple[bool, float, float, float]:
    """Check the x/y part of align while ignoring z descent."""
    ee_pos = ee_position_from_qpos(env, qpos)
    obj_slice = object_qpos_slice(obj_id, env)
    obj_pos = np.asarray(qpos[obj_slice.start : obj_slice.start + 3], dtype=float)
    dx, dy, dz = ee_pos - obj_pos
    aligned_xy = abs(dx) <= ALIGNMENT_X_TOLERANCE and 0.0 <= dy <= ALIGNMENT_FRONT_MARGIN
    return bool(aligned_xy), float(dx), float(dy), float(dz)


def set_arm_extension(qpos: np.ndarray, extension: float) -> None:
    """Distribute a target arm extension across the four telescoping arm joints."""
    per_joint = extension / 4.0
    for idx in (IDX_ARM_L0, IDX_ARM_L1, IDX_ARM_L2, IDX_ARM_L3):
        qpos[idx] = per_joint


def build_staged_align_fallback(
    planner: RRTConnectPlanner,
    q_start: np.ndarray,
    q_goal: np.ndarray,
    num_steps: Optional[int] = None,
) -> List[np.ndarray]:
    """
    Build a safer align fallback than direct start-goal interpolation.

    Stages:
    1) lift high, retract arm, open gripper;
    2) while high/retracted, move base to the final aligned base position;
    3) descend/extend to the already-solved aligned IK goal.
    """
    q_retract_high = q_start.copy()
    safe_lift = np.clip(
        0.85,
        planner.qpos_limits_low[IDX_LIFT],
        planner.qpos_limits_high[IDX_LIFT],
    )
    q_retract_high[IDX_LIFT] = safe_lift
    set_arm_extension(q_retract_high, 0.0)
    _set_gripper_value(q_retract_high, q_goal[IDX_GRIPPER])

    q_base_goal_high = q_retract_high.copy()
    q_base_goal_high[IDX_BASE_X] = np.clip(
        q_goal[IDX_BASE_X],
        planner.qpos_limits_low[IDX_BASE_X],
        planner.qpos_limits_high[IDX_BASE_X],
    )

    q_goal_open = q_goal.copy()

    keyframes = [
        q_start.copy(),
        q_retract_high,
        q_base_goal_high,
        q_goal_open,
    ]
    if num_steps is None:
        return keyframes

    phase_steps = distribute_phase_steps(num_steps, phase_count=3)
    phases = [
        planner.resample_trajectory([keyframes[0], keyframes[1]], phase_steps[0]),
        planner.resample_trajectory([keyframes[1], keyframes[2]], phase_steps[1]),
        planner.resample_trajectory([keyframes[2], keyframes[3]], phase_steps[2]),
    ]
    return concatenate_phases(phases)


def plan_staged_align_rrt(
    planner: RRTConnectPlanner,
    q_start: np.ndarray,
    q_goal: np.ndarray,
    num_steps: Optional[int] = None,
    debug_rrt_failures: bool = False,
) -> Optional[Tuple[List[np.ndarray], Dict[str, Any], int]]:
    """
    Plan align with two RRT phases.

    Phase 1 moves the gripper in XY while preserving the high initial lift.
    Phase 2 descends/finishes to the IK goal. This keeps lateral motion away
    from the object instead of sweeping sideways while the gripper is low.
    """
    q_start = q_start.copy()
    q_goal = q_goal.copy()
    q_mid = q_start.copy()

    # In this model, base_x and telescoping arm extension control the EE XY
    # position. Keep the initial high lift, but copy the goal base/arm values.
    q_mid[IDX_BASE_X] = q_goal[IDX_BASE_X]
    for idx in (IDX_ARM_L0, IDX_ARM_L1, IDX_ARM_L2, IDX_ARM_L3):
        q_mid[idx] = q_goal[idx]

    # Align should stay open; preserve the goal aperture across both phases.
    _set_gripper_value(q_start, q_goal[IDX_GRIPPER])
    _set_gripper_value(q_mid, q_goal[IDX_GRIPPER])

    print("  ℹ Trying staged align RRT plan")
    print("    Stage 1: RRT high XY move")
    stage1 = planner.plan(q_start, q_mid)
    if stage1 is None:
        if debug_rrt_failures:
            planner.print_failure_diagnostics(
                q_start,
                q_mid,
                label="align staged RRT stage-1 XY failure diagnostics",
            )
        return None

    print("    Stage 2: RRT descend/finish align")
    stage2 = planner.plan(q_mid, q_goal)
    if stage2 is None:
        if debug_rrt_failures:
            planner.print_failure_diagnostics(
                q_mid,
                q_goal,
                label="align staged RRT stage-2 descend failure diagnostics",
            )
        return None

    if num_steps is None:
        trajectory = concatenate_phases([stage1, stage2])
    else:
        phase_steps = distribute_phase_steps(num_steps, phase_count=2)
        trajectory = concatenate_phases([
            planner.resample_trajectory(stage1, phase_steps[0]),
            planner.resample_trajectory(stage2, phase_steps[1]),
        ])

    metadata = {
        "enabled": True,
        "mode": "staged_align_rrt",
        "stage_count": 2,
        "stage_1": "high_xy_move",
        "stage_2": "descend_finish_align",
        "raw_waypoints": len(stage1) + len(stage2) - 1,
    }
    return trajectory, metadata, metadata["raw_waypoints"]


def plan_staged_align_controller_descent(
    planner: RRTConnectPlanner,
    q_start: np.ndarray,
    q_goal: np.ndarray,
    num_steps: Optional[int] = None,
    debug_rrt_failures: bool = False,
    lift_gain: float = 6.0,
    base_gain: float = 6.0,
    arm_gain: float = 6.0,
    goal_tolerance: float = 5e-3,
    stop_on_alignment: bool = False,
    alignment_check: str = "full",
) -> Optional[Tuple[List[np.ndarray], Dict[str, Any], int]]:
    """
    Plan normal align with RRT for high x/y, then controller descent.

    This preserves the safe high approach from the staged planner, while making
    the descent action labels proportional to the current goal error.
    """
    q_start = q_start.copy()
    q_goal = q_goal.copy()
    q_mid = q_start.copy()

    q_mid[IDX_BASE_X] = q_goal[IDX_BASE_X]
    for idx in (IDX_ARM_L0, IDX_ARM_L1, IDX_ARM_L2, IDX_ARM_L3):
        q_mid[idx] = q_goal[idx]

    _set_gripper_value(q_start, q_goal[IDX_GRIPPER])
    _set_gripper_value(q_mid, q_goal[IDX_GRIPPER])

    print("  ℹ Trying staged align plan with controller descent")
    print("    Stage 1: RRT high XY move")
    stage1 = planner.plan(q_start, q_mid)
    if stage1 is None:
        if debug_rrt_failures:
            planner.print_failure_diagnostics(
                q_start,
                q_mid,
                label="align controller stage-1 XY failure diagnostics",
            )
        return None

    if num_steps is None:
        stage2_result = plan_controller_align_descent(
            planner,
            q_mid,
            q_goal,
            num_steps=None,
            lift_gain=lift_gain,
            base_gain=base_gain,
            arm_gain=arm_gain,
            goal_tolerance=goal_tolerance,
            stop_on_alignment=stop_on_alignment,
            alignment_check=alignment_check,
        )
        if stage2_result is None:
            return None
        stage2, stage2_metadata, stage2_raw_waypoints = stage2_result
        trajectory = concatenate_phases([stage1, stage2])
    else:
        phase_steps = distribute_phase_steps(num_steps, phase_count=2)
        stage1_resampled = planner.resample_trajectory(stage1, phase_steps[0])
        stage2_result = plan_controller_align_descent(
            planner,
            q_mid,
            q_goal,
            num_steps=phase_steps[1],
            active_steps=phase_steps[1] - 1,
            lift_gain=lift_gain,
            base_gain=base_gain,
            arm_gain=arm_gain,
            goal_tolerance=goal_tolerance,
            stop_on_alignment=stop_on_alignment,
            alignment_check=alignment_check,
        )
        if stage2_result is None:
            return None
        stage2, stage2_metadata, stage2_raw_waypoints = stage2_result
        trajectory = concatenate_phases([stage1_resampled, stage2])

    metadata = {
        "enabled": True,
        "mode": "staged_align_controller_descent",
        "stage_count": 2,
        "stage_1": "high_xy_move",
        "stage_2": "controller_descend_finish_align",
        "stage_2_metadata": stage2_metadata,
        "raw_waypoints": len(stage1) + stage2_raw_waypoints - 1,
    }
    return trajectory, metadata, metadata["raw_waypoints"]


def plan_direct_align_descent(
    planner: RRTConnectPlanner,
    q_start: np.ndarray,
    q_goal: np.ndarray,
    num_steps: Optional[int] = None,
    active_steps: Optional[int] = None,
) -> Optional[Tuple[List[np.ndarray], Dict[str, Any], int]]:
    """
    Plan focused align z-descent as one continuous start-to-goal segment.

    These descriptors already start with x/y solved, so splitting the horizon
    into a high-XY phase and a descent phase would add a long idle prefix. The
    direct path gives every timestep a descent signal.
    """
    q_start = q_start.copy()
    q_goal = q_goal.copy()
    _set_gripper_value(q_start, q_goal[IDX_GRIPPER])

    if num_steps is None:
        trajectory = [q_start, q_goal]
    elif active_steps is None:
        trajectory = planner.resample_trajectory([q_start, q_goal], num_steps)
    else:
        if active_steps < 1:
            raise ValueError("active_steps must be at least 1")
        if active_steps >= num_steps:
            raise ValueError("active_steps must be smaller than total num_steps")
        active_waypoints = active_steps + 1
        trajectory = planner.resample_trajectory([q_start, q_goal], active_waypoints)
        trajectory.extend(q_goal.copy() for _ in range(num_steps - active_waypoints))

    if not planner._is_collision_free(q_start, q_goal, num_checks=max(len(trajectory) - 1, 1)):
        return None

    metadata = {
        "enabled": True,
        "mode": "direct_align_z_descent",
        "stage_count": 1,
        "active_steps": active_steps,
        "raw_waypoints": 2,
    }
    return trajectory, metadata, metadata["raw_waypoints"]


def _arm_extension(qpos: np.ndarray) -> float:
    return float(qpos[IDX_ARM_L0] + qpos[IDX_ARM_L1] + qpos[IDX_ARM_L2] + qpos[IDX_ARM_L3])


def _set_arm_extension(qpos: np.ndarray, arm_ext: float) -> None:
    arm_per_joint = arm_ext / 4.0
    qpos[IDX_ARM_L0] = arm_per_joint
    qpos[IDX_ARM_L1] = arm_per_joint
    qpos[IDX_ARM_L2] = arm_per_joint
    qpos[IDX_ARM_L3] = arm_per_joint


def plan_controller_align_descent(
    planner: RRTConnectPlanner,
    q_start: np.ndarray,
    q_goal: np.ndarray,
    num_steps: Optional[int] = None,
    active_steps: Optional[int] = None,
    lift_gain: float = 6.0,
    base_gain: float = 6.0,
    arm_gain: float = 6.0,
    goal_tolerance: float = 5e-3,
    stop_on_alignment: bool = False,
    alignment_check: str = "full",
) -> Optional[Tuple[List[np.ndarray], Dict[str, Any], int]]:
    """
    Roll out a proportional controller from an x/y-aligned hover to align goal.

    This keeps the planner/IK goal but makes the generated descent trajectory
    look more like the Bullet scripted expert: larger errors produce larger
    clipped actions, and the action naturally shrinks near the goal.
    """
    q_start = q_start.copy()
    q_goal = q_goal.copy()
    _set_gripper_value(q_start, q_goal[IDX_GRIPPER])
    if alignment_check not in {"full", "xy"}:
        raise ValueError(f"Unsupported alignment_check: {alignment_check!r}")
    alignment_info_fn = xy_alignment_info if alignment_check == "xy" else final_alignment_info

    if num_steps is None:
        num_steps = 2
    if num_steps < 2:
        raise ValueError("num_steps must be at least 2")

    if active_steps is None:
        active_steps = num_steps - 1
    if active_steps < 1:
        raise ValueError("active_steps must be at least 1")
    if active_steps >= num_steps:
        raise ValueError("active_steps must be smaller than total num_steps")

    q = q_start.copy()
    trajectory = [q.copy()]
    generated_actions = []
    aligned_at_step = None

    if stop_on_alignment:
        aligned, _, _, _ = alignment_info_fn(planner.env, q, obj_id=0)
        if aligned:
            aligned_at_step = 0

    target_arm = _arm_extension(q_goal)
    for step_idx in range(active_steps):
        if aligned_at_step is not None:
            break

        current_arm = _arm_extension(q)
        base_error = float(q_goal[IDX_BASE_X] - q[IDX_BASE_X])
        lift_error = float(q_goal[IDX_LIFT] - q[IDX_LIFT])
        arm_error = float(target_arm - current_arm)

        action = np.array(
            [
                base_gain * base_error,
                lift_gain * lift_error,
                arm_gain * arm_error,
                0.0,
            ],
            dtype=np.float64,
        )
        action = np.clip(action, -1.0, 1.0)
        generated_actions.append(action.copy())

        q_next = q.copy()
        q_next[IDX_BASE_X] += action[0] * STRETCH_CONTROL_DELTA_SCALE[0]
        q_next[IDX_LIFT] += action[1] * STRETCH_CONTROL_DELTA_SCALE[1]
        next_arm = current_arm + action[2] * STRETCH_CONTROL_DELTA_SCALE[2]
        _set_arm_extension(q_next, next_arm)
        _set_gripper_value(q_next, q_goal[IDX_GRIPPER])

        for idx in (IDX_BASE_X, IDX_LIFT, IDX_ARM_L0, IDX_ARM_L1, IDX_ARM_L2, IDX_ARM_L3):
            q_next[idx] = np.clip(q_next[idx], planner.qpos_limits_low[idx], planner.qpos_limits_high[idx])

        if not planner._is_collision_free(q, q_next, num_checks=2):
            return None

        trajectory.append(q_next.copy())
        q = q_next

        if stop_on_alignment:
            aligned, _, _, _ = alignment_info_fn(planner.env, q, obj_id=0)
            if aligned:
                aligned_at_step = step_idx + 1
                break

        ctrl_error = np.array([base_error, lift_error, arm_error], dtype=np.float64)
        if np.linalg.norm(ctrl_error, ord=np.inf) <= goal_tolerance:
            break

    if stop_on_alignment:
        if aligned_at_step is None:
            return None
    else:
        final_ctrl_error = np.array(
            [
                q_goal[IDX_BASE_X] - q[IDX_BASE_X],
                q_goal[IDX_LIFT] - q[IDX_LIFT],
                target_arm - _arm_extension(q),
            ],
            dtype=np.float64,
        )
        if np.linalg.norm(final_ctrl_error, ord=np.inf) > goal_tolerance:
            return None

    while len(trajectory) < num_steps:
        trajectory.append(trajectory[-1].copy())
    if len(trajectory) > num_steps:
        trajectory = trajectory[:num_steps]

    if not all(
        planner._is_collision_free(q_a, q_b, num_checks=2)
        for q_a, q_b in zip(trajectory[:-1], trajectory[1:])
    ):
        return None

    action_array = np.asarray(generated_actions, dtype=np.float64)
    lift_action_mean = float(action_array[:, 1].mean()) if action_array.size else 0.0
    lift_action_min = float(action_array[:, 1].min()) if action_array.size else 0.0

    metadata = {
        "enabled": True,
        "mode": "controller_align_z_descent",
        "stage_count": 1,
        "active_steps": active_steps,
        "controller": "proportional",
        "stop_on_alignment": bool(stop_on_alignment),
        "alignment_check": alignment_check,
        "aligned_at_step": aligned_at_step,
        "lift_gain": float(lift_gain),
        "base_gain": float(base_gain),
        "arm_gain": float(arm_gain),
        "lift_action_mean": lift_action_mean,
        "lift_action_min": lift_action_min,
        "raw_waypoints": len(trajectory),
    }
    return trajectory, metadata, metadata["raw_waypoints"]


def _set_gripper_from_goal(qpos: np.ndarray, q_goal: np.ndarray) -> None:
    """Copy the goal gripper closure into a qpos vector."""
    qpos[IDX_GRIPPER] = q_goal[IDX_GRIPPER]
    if IDX_GRIPPER_LEFT < len(qpos):
        qpos[IDX_GRIPPER_LEFT] = q_goal[IDX_GRIPPER_LEFT]
    if IDX_GRIPPER_RIGHT < len(qpos):
        qpos[IDX_GRIPPER_RIGHT] = q_goal[IDX_GRIPPER_RIGHT]


def _set_gripper_value(qpos: np.ndarray, gripper_value: float) -> None:
    """Set the coupled gripper/finger qpos values consistently."""
    qpos[IDX_GRIPPER] = gripper_value
    if IDX_GRIPPER_LEFT < len(qpos):
        qpos[IDX_GRIPPER_LEFT] = 10.0 * gripper_value
    if IDX_GRIPPER_RIGHT < len(qpos):
        qpos[IDX_GRIPPER_RIGHT] = 10.0 * gripper_value


def gripper_object_contact_sides(env, qpos: np.ndarray, obj_id: int) -> Tuple[bool, bool, bool]:
    """Return whether left/right/any gripper-side geom touches the target object."""
    import mujoco

    object_geom_id = mujoco.mj_name2id(
        env.model,
        mujoco.mjtObj.mjOBJ_GEOM,
        f"object{obj_id}",
    )
    if object_geom_id < 0:
        return False, False, False

    env.set_state(qpos, np.zeros(env.model.nv))
    mujoco.mj_forward(env.model, env.data)

    # Use the evaluator's complete finger-assembly definition when available.
    # This keeps planning probes and physical rollout validation identical.
    if hasattr(env, "_finger_contact_sides"):
        left_touch, right_touch = env._finger_contact_sides(obj_id)
        return left_touch, right_touch, bool(left_touch or right_touch)

    gripper_tokens = ("gripper", "finger", "rubber_tip", "sg3")
    left_touch = False
    right_touch = False
    any_touch = False
    for contact_idx in range(env.data.ncon):
        contact = env.data.contact[contact_idx]
        g1, g2 = contact.geom1, contact.geom2
        if g1 != object_geom_id and g2 != object_geom_id:
            continue

        other_geom = g2 if g1 == object_geom_id else g1
        geom_name = mujoco.mj_id2name(env.model, mujoco.mjtObj.mjOBJ_GEOM, other_geom)
        if not geom_name:
            body_id = int(env.model.geom_bodyid[other_geom])
            geom_name = mujoco.mj_id2name(env.model, mujoco.mjtObj.mjOBJ_BODY, body_id)

        name = (geom_name or "").lower()
        if any(token in name for token in gripper_tokens):
            any_touch = True
            if "left" in name:
                left_touch = True
            if "right" in name:
                right_touch = True

    return left_touch, right_touch, any_touch


def gripper_touches_object(env, qpos: np.ndarray, obj_id: int) -> bool:
    """Return True when any gripper/finger/tip geom touches the target object."""
    _, _, any_touch = gripper_object_contact_sides(env, qpos, obj_id)
    return any_touch


def build_contact_aware_close_phase(
    env,
    q_start: np.ndarray,
    q_goal: np.ndarray,
    moving_objects: List[int],
    num_steps: int,
) -> Tuple[List[np.ndarray], np.ndarray, bool]:
    """
    Close the gripper until a safe grasp-like contact is reached.

    Two-sided contact is preferred. Once one side touches, the close motion is
    capped by max_one_sided_extra_close so the first finger cannot keep pushing
    deeply through the object while waiting for the other side.
    """
    if num_steps < 2:
        raise ValueError("num_steps must be at least 2")

    target_obj_id = moving_objects[0] if moving_objects else 0
    start_gripper = float(q_start[IDX_GRIPPER])
    goal_gripper = float(q_goal[IDX_GRIPPER])
    post_contact_close_margin = 0.002
    max_one_sided_extra_close = 0.004

    contact_gripper = goal_gripper
    contact_found = False
    first_one_sided_contact_gripper = None
    close_direction = np.sign(goal_gripper - start_gripper)
    for gripper_value in np.linspace(start_gripper, goal_gripper, 50):
        q_probe = q_start.copy()
        _set_gripper_value(q_probe, float(gripper_value))
        left_touch, right_touch, any_touch = gripper_object_contact_sides(env, q_probe, target_obj_id)
        if left_touch and right_touch:
            contact_gripper = float(gripper_value)
            contact_found = True
            break

        if any_touch and first_one_sided_contact_gripper is None:
            first_one_sided_contact_gripper = float(gripper_value)

        if first_one_sided_contact_gripper is not None:
            one_sided_limit = (
                first_one_sided_contact_gripper
                + close_direction * max_one_sided_extra_close
            )
            reached_limit = (
                close_direction < 0 and float(gripper_value) <= one_sided_limit
            ) or (
                close_direction > 0 and float(gripper_value) >= one_sided_limit
            )
            if reached_limit:
                contact_gripper = float(gripper_value)
                contact_found = True
                break

    if contact_found:
        contact_gripper += close_direction * post_contact_close_margin
        if close_direction < 0:
            contact_gripper = max(contact_gripper, goal_gripper)
        elif close_direction > 0:
            contact_gripper = min(contact_gripper, goal_gripper)

    q_attach = q_start.copy()
    _set_gripper_value(q_attach, contact_gripper)

    phase = []
    for alpha in np.linspace(0.0, 1.0, num_steps):
        q = q_start.copy()
        gripper_value = (1.0 - alpha) * start_gripper + alpha * contact_gripper
        _set_gripper_value(q, float(gripper_value))
        phase.append(q)

    return phase, q_attach, contact_found


def build_staged_attachment_trajectory(
    env,
    q_start: np.ndarray,
    q_goal: np.ndarray,
    moving_objects: List[int],
    num_steps: int,
    attach_fraction: float = 0.25,
) -> Tuple[List[np.ndarray], int]:
    """
    Build a close-then-lift fallback trajectory for object-moving skills.

    Phase 1 keeps the scene fixed and only closes the gripper. Phase 2 moves
    the robot to the goal while the object follows from its initial pose to its
    goal pose. This prevents pick demos from showing the object floating upward
    before the gripper has "attached" to it.
    """
    if num_steps < 3:
        raise ValueError("num_steps must be at least 3")

    hold_after_attach_steps = 1
    attach_fraction = float(np.clip(attach_fraction, 0.05, 0.9))
    attach_step = int(round((num_steps - 1) * attach_fraction))
    attach_step = max(1, min(num_steps - 2 - hold_after_attach_steps, attach_step))

    close_phase, q_attach, contact_found = build_contact_aware_close_phase(
        env,
        q_start,
        q_goal,
        moving_objects,
        attach_step + 1,
    )

    trajectory = []
    for step in range(num_steps):
        if step <= attach_step:
            q = close_phase[step].copy()
        elif step <= attach_step + hold_after_attach_steps:
            q = q_attach.copy()
        else:
            alpha = (step - attach_step - hold_after_attach_steps) / (
                num_steps - 1 - attach_step - hold_after_attach_steps
            )
            q = (1.0 - alpha) * q_attach + alpha * q_goal
            _set_gripper_value(q, q_attach[IDX_GRIPPER])

            for obj_id in moving_objects:
                obj_slice = object_qpos_slice(obj_id, env)
                q[obj_slice] = q_attach[obj_slice]

        trajectory.append(q)

    trajectory = apply_attached_object_motion(
        env,
        trajectory,
        q_attach,
        moving_objects,
        attach_step,
    )

    return trajectory, attach_step, contact_found


def distribute_phase_steps(num_steps: Optional[int], phase_count: int) -> Optional[List[int]]:
    """Split a fixed trajectory length across phases while sharing boundary waypoints."""
    if num_steps is None:
        return None
    if phase_count < 1:
        raise ValueError("phase_count must be at least 1")
    if num_steps < phase_count + 1:
        raise ValueError(f"num_steps must be at least {phase_count + 1} for {phase_count} phases")

    transitions = num_steps - 1
    base = transitions // phase_count
    extra = transitions % phase_count
    return [base + 1 + (1 if i < extra else 0) for i in range(phase_count)]


def concatenate_phases(phases: List[List[np.ndarray]]) -> List[np.ndarray]:
    """Concatenate waypoint phases without duplicating shared boundary states."""
    trajectory = []
    for phase in phases:
        if not phase:
            continue
        if trajectory:
            trajectory.extend(q.copy() for q in phase[1:])
        else:
            trajectory.extend(q.copy() for q in phase)
    return trajectory


def restore_attached_object_motion(
    env,
    trajectory: List[np.ndarray],
    q_start: np.ndarray,
    q_goal: np.ndarray,
    moving_objects: List[int],
    attach_step: int,
) -> List[np.ndarray]:
    """Keep objects fixed until attach_step, then move them with the attached phase."""
    if not moving_objects or not trajectory:
        return trajectory

    attach_step = max(0, min(len(trajectory) - 1, attach_step))
    move_denominator = max(len(trajectory) - 1 - attach_step, 1)

    restored = []
    for step, q in enumerate(trajectory):
        q_new = q.copy()
        alpha = 0.0 if step <= attach_step else (step - attach_step) / move_denominator

        for obj_id in moving_objects:
            obj_slice = object_qpos_slice(obj_id, env)
            start_obj = q_start[obj_slice]
            goal_obj = q_goal[obj_slice]

            q_new[obj_slice.start : obj_slice.start + 3] = (
                (1.0 - alpha) * start_obj[:3] + alpha * goal_obj[:3]
            )

            quat = (1.0 - alpha) * start_obj[3:7] + alpha * goal_obj[3:7]
            quat_norm = np.linalg.norm(quat)
            if quat_norm > 1e-8:
                quat = quat / quat_norm
            q_new[obj_slice.start + 3 : obj_slice.stop] = quat

        restored.append(q_new)

    return restored


def plan_hybrid_attached_pick(
    planner: RRTConnectPlanner,
    q_start: np.ndarray,
    q_goal: np.ndarray,
    moving_objects: List[int],
    num_steps: Optional[int] = None,
) -> Optional[Tuple[List[np.ndarray], Dict[str, Any], int]]:
    """
    Try a mode-aware pick plan:
    1) deterministic gripper close while object is fixed;
    2) RRTConnect lift with gripper already closed and object frozen for search;
    3) restore object motion after the attachment boundary.
    """
    phase_steps = distribute_phase_steps(num_steps, phase_count=2)

    if phase_steps is None:
        close_steps = 2
        lift_steps = None
    else:
        close_steps = phase_steps[0]
        lift_steps = max(2, phase_steps[1] - 1)

    close_phase, q_attach, contact_found = build_contact_aware_close_phase(
        planner.env,
        q_start,
        q_goal,
        moving_objects,
        close_steps,
    )

    q_attach_plan, q_goal_plan = freeze_moving_objects_for_planning(
        planner.env,
        q_attach,
        q_goal,
        moving_objects,
    )
    _set_gripper_value(q_goal_plan, q_attach[IDX_GRIPPER])

    lift_raw = planner.plan(q_attach_plan, q_goal_plan)
    if lift_raw is None:
        return None

    if phase_steps is None:
        lift_phase = lift_raw
    else:
        lift_phase = planner.resample_trajectory(lift_raw, lift_steps)
    for q in lift_phase:
        _set_gripper_value(q, q_attach[IDX_GRIPPER])

    hold_phase = [q_attach.copy(), q_attach.copy()]
    trajectory_without_object = concatenate_phases([close_phase, hold_phase, lift_phase])
    attach_step = len(close_phase) - 1
    hold_step = attach_step + 1
    trajectory = apply_attached_object_motion(
        planner.env,
        trajectory_without_object,
        q_attach,
        moving_objects,
        attach_step,
    )

    metadata = {
        "enabled": True,
        "mode": "hybrid_rrt_close_then_rigid_attached_lift",
        "attach_step": attach_step,
        "hold_step": hold_step,
        "hold_after_attach_steps": 1,
        "attach_fraction": attach_step / max(len(trajectory) - 1, 1),
        "lift_raw_waypoints": len(lift_raw),
        "contact_aware_close": True,
        "contact_found": bool(contact_found),
        "attach_gripper": float(q_attach[IDX_GRIPPER]),
    }
    raw_num_waypoints = 2 + len(lift_raw) - 1
    return trajectory, metadata, raw_num_waypoints


def plan_attached_move_align(
    planner: RRTConnectPlanner,
    q_start: np.ndarray,
    q_goal: np.ndarray,
    moving_objects: List[int],
    num_steps: Optional[int] = None,
    debug_rrt_failures: bool = False,
) -> Optional[Tuple[List[np.ndarray], Dict[str, Any], int]]:
    """
    Plan move_align with the object already rigidly held by the gripper.

    Unlike pick, there is no close/attach phase: the sampled initial state is
    already holding the object, so RRT plans the robot motion while the object
    is frozen for search, then the object pose is reconstructed from the
    gripper transform for every waypoint.
    """
    q_start = q_start.copy()
    q_goal = q_goal.copy()

    # Descriptor-level "closed" is symbolic. For a held object, fully closing
    # the simplified gripper can visually/physically penetrate the block, so
    # recover a contact-aware aperture at the initial held pose and preserve it.
    if moving_objects:
        q_open = q_start.copy()
        _set_gripper_value(q_open, float(planner.qpos_limits_high[IDX_GRIPPER]))
        q_closed = q_start.copy()
        _set_gripper_value(q_closed, q_start[IDX_GRIPPER])
        _, q_attach, contact_found = build_contact_aware_close_phase(
            planner.env,
            q_open,
            q_closed,
            moving_objects,
            num_steps=2,
        )
        if contact_found:
            _set_gripper_value(q_start, q_attach[IDX_GRIPPER])
            _set_gripper_value(q_goal, q_attach[IDX_GRIPPER])
            print(
                "  ✓ Move-align held grasp aperture: "
                f"{q_attach[IDX_GRIPPER]:+.4f} (contact-aware)"
            )
        else:
            print("  ⚠ Move-align held grasp contact not found; using sampled gripper value")

    q_start_plan, q_goal_plan = freeze_moving_objects_for_planning(
        planner.env,
        q_start,
        q_goal,
        moving_objects,
    )
    _set_gripper_value(q_start_plan, q_start[IDX_GRIPPER])
    _set_gripper_value(q_goal_plan, q_start[IDX_GRIPPER])

    raw_trajectory = planner.plan(q_start_plan, q_goal_plan)
    if raw_trajectory is None:
        if debug_rrt_failures:
            planner.print_failure_diagnostics(
                q_start_plan,
                q_goal_plan,
                label="move_align attached-motion failure diagnostics",
            )
        return None

    trajectory = (
        planner.resample_trajectory(raw_trajectory, num_steps)
        if num_steps is not None
        else raw_trajectory
    )
    for q in trajectory:
        _set_gripper_value(q, q_start[IDX_GRIPPER])

    trajectory = apply_attached_object_motion(
        planner.env,
        trajectory,
        q_start,
        moving_objects,
        attach_step=0,
    )

    metadata = {
        "enabled": True,
        "mode": "attached_move_align",
        "attach_step": 0,
        "hold_step": 0,
        "hold_after_attach_steps": 0,
        "attach_fraction": 0.0,
        "raw_waypoints": len(raw_trajectory),
        "already_attached": True,
    }
    return trajectory, metadata, len(raw_trajectory)


def plan_attached_place(
    planner: RRTConnectPlanner,
    q_start: np.ndarray,
    q_goal: np.ndarray,
    moving_objects: List[int],
    num_steps: Optional[int] = None,
    debug_rrt_failures: bool = False,
) -> Optional[Tuple[List[np.ndarray], Dict[str, Any], int]]:
    """
    Plan place as two phases:

    1) RRTConnect moves the already-held object to the container placement pose
       while the gripper stays closed and the object follows rigidly.
    2) Deterministically open the gripper, leaving the object fixed in place.
    """
    q_start = q_start.copy()
    q_goal = q_goal.copy()

    # Reuse the same contact-aware held aperture as move_align, so symbolic
    # "closed" does not force the fingers through the object during placement.
    q_open_probe = q_start.copy()
    _set_gripper_value(q_open_probe, float(planner.qpos_limits_high[IDX_GRIPPER]))
    q_closed_probe = q_start.copy()
    _set_gripper_value(q_closed_probe, q_start[IDX_GRIPPER])
    _, q_attach, contact_found = build_contact_aware_close_phase(
        planner.env,
        q_open_probe,
        q_closed_probe,
        moving_objects,
        num_steps=2,
    )
    if contact_found:
        _set_gripper_value(q_start, q_attach[IDX_GRIPPER])
        print(
            "  ✓ Place held grasp aperture: "
            f"{q_attach[IDX_GRIPPER]:+.4f} (contact-aware)"
        )
    else:
        print("  ⚠ Place held grasp contact not found; using sampled gripper value")

    q_place_goal = q_goal.copy()
    _set_gripper_value(q_place_goal, q_start[IDX_GRIPPER])

    q_start_plan, q_place_plan = freeze_moving_objects_for_planning(
        planner.env,
        q_start,
        q_place_goal,
        moving_objects,
    )
    _set_gripper_value(q_start_plan, q_start[IDX_GRIPPER])
    _set_gripper_value(q_place_plan, q_start[IDX_GRIPPER])

    place_raw = planner.plan(q_start_plan, q_place_plan)
    if place_raw is None:
        if debug_rrt_failures:
            planner.print_failure_diagnostics(
                q_start_plan,
                q_place_plan,
                label="place attached-motion failure diagnostics",
            )
        return None

    if num_steps is None:
        place_steps = None
        open_steps = 2
    else:
        open_steps = max(5, num_steps // 6)
        place_steps = num_steps - open_steps + 1

    place_phase = (
        planner.resample_trajectory(place_raw, place_steps)
        if place_steps is not None
        else place_raw
    )
    for q in place_phase:
        _set_gripper_value(q, q_start[IDX_GRIPPER])

    place_phase = apply_attached_object_motion(
        planner.env,
        place_phase,
        q_start,
        moving_objects,
        attach_step=0,
    )

    release_step = len(place_phase) - 1
    q_release = place_phase[-1].copy()
    q_open = q_release.copy()
    _set_gripper_value(q_open, q_goal[IDX_GRIPPER])

    open_phase = planner.resample_trajectory([q_release, q_open], open_steps)
    trajectory = concatenate_phases([place_phase, open_phase])

    metadata = {
        "enabled": True,
        "mode": "attached_place_then_open",
        "attach_step": 0,
        "release_step": release_step,
        "open_start_step": release_step,
        "hold_step": release_step,
        "hold_after_attach_steps": 0,
        "attach_fraction": 0.0,
        "place_raw_waypoints": len(place_raw),
        "open_steps": len(open_phase),
        "contact_aware_close": True,
        "contact_found": bool(contact_found),
        "attach_gripper": float(q_start[IDX_GRIPPER]),
        "open_gripper": float(q_goal[IDX_GRIPPER]),
    }
    raw_num_waypoints = len(place_raw) + 1
    return trajectory, metadata, raw_num_waypoints


def plan_place_sequence(
    planner: RRTConnectPlanner,
    q_start: np.ndarray,
    q_goal: np.ndarray,
    moving_objects: List[int],
    num_steps: Optional[int] = None,
    debug_rrt_failures: bool = False,
) -> Optional[Tuple[List[np.ndarray], Dict[str, Any], int]]:
    """
    Plan the full place sequence:

    1) RRT move-align: carry the object to the container XY while staying high.
    2) RRT descend/place: lower until the object reaches the sampled goal pose.
    3) Deterministically open the gripper while leaving the object in place.
    """
    q_start = q_start.copy()
    q_goal = q_goal.copy()

    q_open_probe = q_start.copy()
    _set_gripper_value(q_open_probe, float(planner.qpos_limits_high[IDX_GRIPPER]))
    q_closed_probe = q_start.copy()
    _set_gripper_value(q_closed_probe, q_start[IDX_GRIPPER])
    _, q_attach, contact_found = build_contact_aware_close_phase(
        planner.env,
        q_open_probe,
        q_closed_probe,
        moving_objects,
        num_steps=2,
    )
    if contact_found:
        _set_gripper_value(q_start, q_attach[IDX_GRIPPER])
        print(
            "  ✓ Place-sequence held grasp aperture: "
            f"{q_attach[IDX_GRIPPER]:+.4f} (contact-aware)"
        )
    else:
        print("  ⚠ Place-sequence held grasp contact not found; using sampled gripper value")

    q_align_goal = q_goal.copy()
    _set_gripper_value(q_align_goal, q_start[IDX_GRIPPER])
    q_align_goal[IDX_LIFT] = q_start[IDX_LIFT]
    for obj_id in moving_objects:
        obj_slice = object_qpos_slice(obj_id, planner.env)
        q_align_goal[obj_slice] = q_start[obj_slice]

    q_place_goal = q_goal.copy()
    _set_gripper_value(q_place_goal, q_start[IDX_GRIPPER])

    q_start_plan, q_align_plan = freeze_moving_objects_for_planning(
        planner.env,
        q_start,
        q_align_goal,
        moving_objects,
    )
    _set_gripper_value(q_start_plan, q_start[IDX_GRIPPER])
    _set_gripper_value(q_align_plan, q_start[IDX_GRIPPER])

    print("    Phase 1: RRT move_align to container XY")
    align_raw = planner.plan(q_start_plan, q_align_plan)
    if align_raw is None:
        if debug_rrt_failures:
            planner.print_failure_diagnostics(
                q_start_plan,
                q_align_plan,
                label="place_sequence move_align phase failure diagnostics",
            )
        return None

    q_align_reached = align_raw[-1].copy()
    q_place_start, q_place_plan = freeze_moving_objects_for_planning(
        planner.env,
        q_align_reached,
        q_place_goal,
        moving_objects,
    )
    _set_gripper_value(q_place_start, q_start[IDX_GRIPPER])
    _set_gripper_value(q_place_plan, q_start[IDX_GRIPPER])

    print("    Phase 2: RRT lower object to place goal")
    place_raw = planner.plan(q_place_start, q_place_plan)
    if place_raw is None:
        if debug_rrt_failures:
            planner.print_failure_diagnostics(
                q_place_start,
                q_place_plan,
                label="place_sequence place phase failure diagnostics",
            )
        return None

    if num_steps is None:
        align_steps = None
        place_steps = None
        open_steps = 2
    else:
        open_steps = max(5, num_steps // 6)
        motion_steps = num_steps - open_steps + 1
        phase_steps = distribute_phase_steps(motion_steps, phase_count=2)
        align_steps, place_steps = phase_steps

    align_phase = (
        planner.resample_trajectory(align_raw, align_steps)
        if align_steps is not None
        else align_raw
    )
    place_phase = (
        planner.resample_trajectory(place_raw, place_steps)
        if place_steps is not None
        else place_raw
    )

    motion_phase = concatenate_phases([align_phase, place_phase])
    for q in motion_phase:
        _set_gripper_value(q, q_start[IDX_GRIPPER])

    motion_phase = apply_attached_object_motion(
        planner.env,
        motion_phase,
        q_start,
        moving_objects,
        attach_step=0,
    )

    release_step = len(motion_phase) - 1
    q_release = motion_phase[-1].copy()
    q_open = q_release.copy()
    _set_gripper_value(q_open, q_goal[IDX_GRIPPER])
    open_phase = planner.resample_trajectory([q_release, q_open], open_steps)
    trajectory = concatenate_phases([motion_phase, open_phase])

    metadata = {
        "enabled": True,
        "mode": "attached_place_sequence",
        "attach_step": 0,
        "align_end_step": len(align_phase) - 1,
        "release_step": release_step,
        "open_start_step": release_step,
        "hold_step": release_step,
        "hold_after_attach_steps": 0,
        "attach_fraction": 0.0,
        "align_raw_waypoints": len(align_raw),
        "place_raw_waypoints": len(place_raw),
        "open_steps": len(open_phase),
        "contact_aware_close": True,
        "contact_found": bool(contact_found),
        "attach_gripper": float(q_start[IDX_GRIPPER]),
        "open_gripper": float(q_goal[IDX_GRIPPER]),
    }
    raw_num_waypoints = len(align_raw) + len(place_raw) - 1 + 1
    return trajectory, metadata, raw_num_waypoints


def plan_cluttered_pick(
    planner: RRTConnectPlanner,
    q_start: np.ndarray,
    q_goal: np.ndarray,
    moving_objects: List[int],
    num_steps: Optional[int] = None,
    debug_rrt_failures: bool = False,
    approach_mode: str = "staged_xy_then_z",
) -> Optional[Tuple[List[np.ndarray], Dict[str, Any], int]]:
    """
    Plan cluttered_pick as a composed skill:
    1) move to a high pre-hover pose aligned in x/y;
    2) descend vertically to the pre-grasp z;
    3) contact-aware close and rigid attached lift from pre-grasp to goal.

    Set approach_mode="direct" to recover the old one-shot RRT approach.
    """
    if not moving_objects:
        return None
    if approach_mode not in {"direct", "staged_xy_then_z"}:
        raise ValueError(
            f"Unsupported cluttered_pick approach_mode={approach_mode!r}; "
            "expected 'direct' or 'staged_xy_then_z'."
        )

    target_obj_id = moving_objects[0]
    obj_slice = object_qpos_slice(target_obj_id, planner.env)
    obj_pos = q_start[obj_slice.start : obj_slice.start + 3]
    pregrasp_ee = np.array([
        obj_pos[0],
        obj_pos[1] + min(0.015, ALIGNMENT_FRONT_MARGIN * 0.75),
        obj_pos[2] + ALIGNMENT_Z_OFFSET,
    ])

    print(
        f"  ℹ Cluttered pick pre-grasp target for object{target_obj_id}: "
        f"({pregrasp_ee[0]:+.4f}, {pregrasp_ee[1]:+.4f}, {pregrasp_ee[2]:+.4f})"
    )
    q_pregrasp = ik_solve(planner.env, pregrasp_ee, initial_qpos=q_start)
    if q_pregrasp is None:
        print("  ⚠ IK failed for cluttered_pick pre-grasp")
        return None
    _set_gripper_value(q_pregrasp, q_start[IDX_GRIPPER])

    hover_clearance = 0.08
    q_xy_hover = q_pregrasp.copy()
    q_xy_hover[IDX_LIFT] = min(
        float(planner.qpos_limits_high[IDX_LIFT]),
        max(float(q_start[IDX_LIFT]), float(q_pregrasp[IDX_LIFT]) + hover_clearance),
    )
    _set_gripper_value(q_xy_hover, q_start[IDX_GRIPPER])

    if debug_rrt_failures:
        planner.allowed_object_contact_ids = set()
        planner.print_failure_diagnostics(
            q_start,
            q_xy_hover if approach_mode == "staged_xy_then_z" else q_pregrasp,
            label="Cluttered approach pre-check",
        )

    # Approach should avoid all objects, including the target. Contact is only
    # allowed after the gripper reaches the pre-grasp pose and starts closing.
    planner.allowed_object_contact_ids = set()
    if approach_mode == "direct":
        approach_raw = planner.plan(q_start, q_pregrasp)
        if approach_raw is None:
            if debug_rrt_failures:
                planner.print_failure_diagnostics(
                    q_start,
                    q_pregrasp,
                    label="Cluttered direct approach failure diagnostics",
                )
            print("  ⚠ Cluttered pick direct approach RRT failed")
            return None

        if num_steps is None:
            approach_phase = approach_raw
            pick_steps = None
        else:
            phase_steps = distribute_phase_steps(num_steps, phase_count=3)
            approach_phase = planner.resample_trajectory(approach_raw, phase_steps[0])
            pick_steps = phase_steps[1] + phase_steps[2] - 1
        approach_raw_waypoints = len(approach_raw)
        approach_metadata = {
            "approach_mode": "direct",
            "approach_raw_waypoints": len(approach_raw),
            "approach_steps": len(approach_phase),
        }
    else:
        print(
            "  ℹ Cluttered pick staged approach: high x/y hover, then vertical z descent"
        )
        xy_raw = planner.plan(q_start, q_xy_hover)
        if xy_raw is None:
            if debug_rrt_failures:
                planner.print_failure_diagnostics(
                    q_start,
                    q_xy_hover,
                    label="Cluttered staged XY approach failure diagnostics",
                )
            print("  ⚠ Cluttered pick staged XY approach RRT failed")
            return None

        z_raw = planner.plan(q_xy_hover, q_pregrasp)
        if z_raw is None:
            if debug_rrt_failures:
                planner.print_failure_diagnostics(
                    q_xy_hover,
                    q_pregrasp,
                    label="Cluttered staged Z descent failure diagnostics",
                )
            print("  ⚠ Cluttered pick staged Z descent RRT failed")
            return None

        if num_steps is None:
            xy_phase = xy_raw
            z_phase = z_raw
            pick_steps = None
        else:
            phase_steps = distribute_phase_steps(num_steps, phase_count=4)
            xy_phase = planner.resample_trajectory(xy_raw, phase_steps[0])
            z_phase = planner.resample_trajectory(z_raw, phase_steps[1])
            pick_steps = phase_steps[2] + phase_steps[3] - 1
        approach_phase = concatenate_phases([xy_phase, z_phase])
        approach_raw_waypoints = len(xy_raw) + len(z_raw) - 1
        approach_metadata = {
            "approach_mode": "staged_xy_then_z",
            "approach_stage_count": 2,
            "approach_stage_1": "high_xy_move",
            "approach_stage_2": "vertical_z_descent",
            "xy_hover_qpos": q_xy_hover.tolist(),
            "xy_hover_lift": float(q_xy_hover[IDX_LIFT]),
            "pregrasp_lift": float(q_pregrasp[IDX_LIFT]),
            "xy_raw_waypoints": len(xy_raw),
            "z_raw_waypoints": len(z_raw),
            "approach_raw_waypoints": approach_raw_waypoints,
            "xy_steps": len(xy_phase),
            "z_descent_steps": len(z_phase),
            "approach_steps": len(approach_phase),
        }

    planner.allowed_object_contact_ids = set(moving_objects)
    pick_result = plan_hybrid_attached_pick(
        planner,
        q_pregrasp,
        q_goal,
        moving_objects,
        num_steps=pick_steps,
    )
    if pick_result is None:
        if debug_rrt_failures:
            planner.print_failure_diagnostics(
                q_pregrasp,
                q_goal,
                label="Cluttered close/lift failure diagnostics",
            )
        print("  ⚠ Cluttered pick close/lift plan failed")
        return None

    pick_phase, metadata, pick_raw_waypoints = pick_result
    trajectory = concatenate_phases([approach_phase, pick_phase])

    approach_offset = len(approach_phase) - 1
    metadata = dict(metadata)
    metadata.update({
        "mode": (
            "cluttered_pick_direct_close_then_rigid_attached_lift"
            if approach_mode == "direct"
            else "cluttered_pick_staged_xy_then_z_close_then_rigid_attached_lift"
        ),
        "pregrasp_ee": pregrasp_ee.tolist(),
        "pregrasp_object_id": int(target_obj_id),
    })
    metadata.update(approach_metadata)
    metadata["attach_step"] += approach_offset
    metadata["hold_step"] += approach_offset
    metadata["attach_fraction"] = metadata["attach_step"] / max(len(trajectory) - 1, 1)

    raw_num_waypoints = approach_raw_waypoints + pick_raw_waypoints - 1
    return trajectory, metadata, raw_num_waypoints


def load_sampled_pairs(input_file: Path) -> dict:
    """Load sampled state pairs from JSON."""
    with open(input_file, 'r') as f:
        data = json.load(f)
    return data


def qpos_to_state_observation(env, qpos: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """
    Convert a full MuJoCo qpos waypoint into StretchPickEnv's 145-D state observation.

    Returns:
        raw_obs: Unnormalized physical state, shape (145,)
        norm_obs: Normalized state in [-1, 1] where applicable, shape (145,)
    """
    import mujoco

    env.set_state(np.asarray(qpos, dtype=np.float64), np.zeros(env.model.nv))
    mujoco.mj_forward(env.model, env.data)

    raw_obs = env._get_obs_internal().astype(np.float32)
    norm_obs = env._normalize_obs(raw_obs).astype(np.float32)
    return raw_obs, norm_obs


def trajectory_to_state_observations(env, trajectory: List[np.ndarray]) -> Tuple[List[np.ndarray], List[np.ndarray]]:
    """Convert every qpos waypoint in a trajectory to 145-D state observations."""
    raw_observations = []
    normalized_observations = []

    for qpos in trajectory:
        raw_obs, norm_obs = qpos_to_state_observation(env, qpos)
        raw_observations.append(raw_obs)
        normalized_observations.append(norm_obs)

    return raw_observations, normalized_observations


def parse_descriptor_count_specs(specs: Optional[List[str]]) -> Dict[str, int]:
    """Parse CLI quota specs like normal_align=2800."""
    quotas = {}
    for spec in specs or []:
        if "=" not in spec:
            raise ValueError(
                f"Invalid --target-descriptor-count {spec!r}; expected name=count."
            )
        name, count_text = spec.split("=", 1)
        name = name.strip()
        if not name:
            raise ValueError(f"Invalid --target-descriptor-count {spec!r}; empty descriptor name.")
        try:
            count = int(count_text)
        except ValueError as exc:
            raise ValueError(
                f"Invalid --target-descriptor-count {spec!r}; count must be an integer."
            ) from exc
        if count < 0:
            raise ValueError(
                f"Invalid --target-descriptor-count {spec!r}; count must be non-negative."
            )
        quotas[name] = count
    return quotas


def parse_descriptor_num_steps_specs(specs: Optional[List[str]]) -> Dict[str, int]:
    """Parse CLI step overrides like align_z_descent=37."""
    overrides = {}
    for spec in specs or []:
        if "=" not in spec:
            raise ValueError(
                f"Invalid --descriptor-num-steps {spec!r}; expected name=count."
            )
        name, count_text = spec.split("=", 1)
        name = name.strip()
        if not name:
            raise ValueError(f"Invalid --descriptor-num-steps {spec!r}; empty descriptor name.")
        try:
            count = int(count_text)
        except ValueError as exc:
            raise ValueError(
                f"Invalid --descriptor-num-steps {spec!r}; count must be an integer."
            ) from exc
        if count < 2:
            raise ValueError(
                f"Invalid --descriptor-num-steps {spec!r}; count must be at least 2."
            )
        overrides[name] = count
    return overrides


def parse_descriptor_active_steps_specs(specs: Optional[List[str]]) -> Dict[str, int]:
    """Parse CLI active-step overrides like align_z_descent=37."""
    overrides = {}
    for spec in specs or []:
        if "=" not in spec:
            raise ValueError(
                f"Invalid --descriptor-active-steps {spec!r}; expected name=count."
            )
        name, count_text = spec.split("=", 1)
        name = name.strip()
        if not name:
            raise ValueError(f"Invalid --descriptor-active-steps {spec!r}; empty descriptor name.")
        try:
            count = int(count_text)
        except ValueError as exc:
            raise ValueError(
                f"Invalid --descriptor-active-steps {spec!r}; count must be an integer."
            ) from exc
        if count < 1:
            raise ValueError(
                f"Invalid --descriptor-active-steps {spec!r}; count must be at least 1."
            )
        overrides[name] = count
    return overrides


def parse_descriptor_controller_mode_specs(specs: Optional[List[str]]) -> Dict[str, str]:
    """Parse CLI controller specs like align_z_descent=proportional."""
    modes = {}
    valid_modes = {"proportional", "proportional_until_aligned", "none"}
    for spec in specs or []:
        if "=" not in spec:
            raise ValueError(
                f"Invalid --descriptor-controller-mode {spec!r}; expected name=mode."
            )
        name, mode = spec.split("=", 1)
        name = name.strip()
        mode = mode.strip()
        if not name:
            raise ValueError(f"Invalid --descriptor-controller-mode {spec!r}; empty descriptor name.")
        if mode not in valid_modes:
            raise ValueError(
                f"Invalid --descriptor-controller-mode {spec!r}; "
                f"mode must be one of {sorted(valid_modes)}."
            )
        modes[name] = mode
    return modes


def descriptor_quotas_satisfied(counts: Dict[str, int], quotas: Dict[str, int]) -> bool:
    """Return True once every requested descriptor quota has been reached."""
    return bool(quotas) and all(counts.get(name, 0) >= target for name, target in quotas.items())


def plan_trajectories(
    env,
    sampled_data: dict,
    planner: RRTConnectPlanner,
    num_steps: Optional[int] = None,
    target_trajectories: Optional[int] = None,
    target_descriptor_counts: Optional[Dict[str, int]] = None,
    descriptor_num_steps: Optional[Dict[str, int]] = None,
    descriptor_active_steps: Optional[Dict[str, int]] = None,
    descriptor_controller_modes: Optional[Dict[str, str]] = None,
    controller_lift_gain: float = 6.0,
    controller_base_gain: float = 6.0,
    controller_arm_gain: float = 6.0,
    controller_goal_tolerance: float = 5e-3,
    cluttered_pick_approach_mode: str = "staged_xy_then_z",
    debug_rrt_failures: bool = False,
) -> List[Dict[str, Any]]:
    """
    Plan trajectories for all sampled pairs.
    
    Args:
        env: StretchPickEnv
        sampled_data: Loaded JSON data with samples
        planner: RRTConnectPlanner instance
        num_steps: If provided, resample each successful trajectory to this length
    
    Returns:
        List of trajectory records
    """
    trajectories = []
    samples = sampled_data.get('samples', [])
    action_name = sampled_data.get("action", "")
    num_objects = sampled_data.get("num_objects", 1)
    target_descriptor_counts = target_descriptor_counts or {}
    descriptor_num_steps = descriptor_num_steps or {}
    descriptor_active_steps = descriptor_active_steps or {}
    descriptor_controller_modes = descriptor_controller_modes or {}
    descriptor_success_counts = {name: 0 for name in target_descriptor_counts}
    planning_stats = {
        "sampled_pairs": len(samples),
        "planned_trajectories": 0,
        "initial_ik_failures": 0,
        "goal_ik_failures": 0,
        "rrt_failures": 0,
        "fallback_trajectories": 0,
        "final_alignment_failures": 0,
        "skipped_pairs": 0,
        "quota_skipped_pairs": 0,
        "descriptor_success_counts": descriptor_success_counts,
        "target_descriptor_counts": target_descriptor_counts,
        "descriptor_num_steps": descriptor_num_steps,
        "descriptor_active_steps": descriptor_active_steps,
        "descriptor_controller_modes": descriptor_controller_modes,
        "controller_lift_gain": float(controller_lift_gain),
        "controller_base_gain": float(controller_base_gain),
        "controller_arm_gain": float(controller_arm_gain),
        "controller_goal_tolerance": float(controller_goal_tolerance),
        "cluttered_pick_approach_mode": cluttered_pick_approach_mode,
    }
    
    if target_descriptor_counts:
        print(
            f"\nPlanning trajectories for {len(samples)} pair(s) until descriptor quotas are met:"
        )
        for descriptor_type, target_count in sorted(target_descriptor_counts.items()):
            print(f"  - {descriptor_type}: {target_count}")
    elif target_trajectories is not None:
        print(
            f"\nPlanning trajectories for {len(samples)} pair(s) "
            f"until {target_trajectories} successful trajectory/trajectories..."
        )
    else:
        print(f"\nPlanning trajectories for {len(samples)} pair(s)...")
    
    for i, sample in enumerate(samples):
        if target_descriptor_counts and descriptor_quotas_satisfied(
            descriptor_success_counts,
            target_descriptor_counts,
        ):
            print("\nReached all descriptor quotas; stopping early.")
            break

        if (
            not target_descriptor_counts
            and target_trajectories is not None
            and len(trajectories) >= target_trajectories
        ):
            print(
                f"\nReached target of {target_trajectories} successful trajectories; "
                "stopping early."
            )
            break

        descriptor_type = sample.get("descriptor_type", "unknown")
        if target_descriptor_counts:
            if descriptor_type not in target_descriptor_counts:
                print(
                    f"\n[Sample {i+1}/{len(samples)}] "
                    f"Skipping descriptor_type={descriptor_type!r}; no quota requested."
                )
                planning_stats["quota_skipped_pairs"] += 1
                continue
            if descriptor_success_counts.get(descriptor_type, 0) >= target_descriptor_counts[descriptor_type]:
                print(
                    f"\n[Sample {i+1}/{len(samples)}] "
                    f"Skipping descriptor_type={descriptor_type!r}; quota already met."
                )
                planning_stats["quota_skipped_pairs"] += 1
                continue

        print(f"\n[Sample {i+1}/{len(samples)}]")
        print(f"  Descriptor type: {descriptor_type}")
        effective_num_steps = descriptor_num_steps.get(descriptor_type, num_steps)
        effective_active_steps = descriptor_active_steps.get(descriptor_type)
        effective_controller_mode = descriptor_controller_modes.get(descriptor_type, "none")
        if effective_num_steps != num_steps:
            print(
                f"  Descriptor step override: {descriptor_type} "
                f"uses {effective_num_steps} steps instead of {num_steps}"
            )
        if effective_active_steps is not None:
            if effective_num_steps is None:
                raise ValueError(
                    f"Descriptor {descriptor_type!r} requested active steps but has no total num_steps."
                )
            if effective_active_steps >= effective_num_steps:
                raise ValueError(
                    f"Descriptor {descriptor_type!r} active steps ({effective_active_steps}) "
                    f"must be smaller than total steps ({effective_num_steps})."
                )
            print(
                f"  Descriptor active-step override: {descriptor_type} "
                f"moves for {effective_active_steps} actions, then holds"
            )
        if effective_controller_mode != "none":
            print(
                f"  Descriptor controller override: {descriptor_type} "
                f"uses {effective_controller_mode} controller "
                f"(base_gain={controller_base_gain}, lift_gain={controller_lift_gain}, "
                f"arm_gain={controller_arm_gain})"
            )
        
        initial_state = sample['initial_state']
        goal_state = sample['goal_state']
        
        # Solve IK in the sampled initial scene.
        sampled_initial_qpos = apply_sampled_state_to_mujoco(env, initial_state)
        initial_ee = np.array(initial_state['ee_pos'])
        q_start = ik_solve(env, initial_ee, initial_qpos=sampled_initial_qpos)
        
        if q_start is None:
            print(f"  ✗ IK failed for initial state")
            planning_stats["initial_ik_failures"] += 1
            planning_stats["skipped_pairs"] += 1
            continue
        
        print(f"  ✓ IK solved for initial ee_pos: {initial_ee}")
        print_robot_pose_after_ik("Start", env, q_start, target_ee=initial_ee)
        
        # Solve IK in the sampled goal scene, using the initial robot qpos as a warm start.
        sampled_goal_qpos = apply_sampled_state_to_mujoco(env, goal_state, base_qpos=q_start)
        goal_ee = np.array(goal_state['ee_pos'])
        q_goal = ik_solve(env, goal_ee, initial_qpos=sampled_goal_qpos)
        
        if q_goal is None:
            print(f"  ✗ IK failed for goal state")
            planning_stats["goal_ik_failures"] += 1
            planning_stats["skipped_pairs"] += 1
            continue
        
        print(f"  ✓ IK solved for goal ee_pos: {goal_ee}")
        print_robot_pose_after_ik("Goal", env, q_goal, target_ee=goal_ee)
        
        moving_objects = detect_moving_objects(env, q_start, q_goal, num_objects=num_objects)
        if moving_objects:
            print(f"  ℹ Moving object qpos detected: {moving_objects}")
        planner.allowed_object_contact_ids = set(moving_objects)

        attachment_phase = None
        raw_num_waypoints = None

        if moving_objects:
            if action_name == "cluttered_pick":
                print("  ℹ Trying cluttered align-then-pick plan")
                hybrid_result = plan_cluttered_pick(
                    planner,
                    q_start,
                    q_goal,
                    moving_objects,
                    num_steps=effective_num_steps,
                    debug_rrt_failures=debug_rrt_failures,
                    approach_mode=cluttered_pick_approach_mode,
                )
            elif action_name == "move_align":
                print("  ℹ Trying attached move-align RRT plan")
                hybrid_result = plan_attached_move_align(
                    planner,
                    q_start,
                    q_goal,
                    moving_objects,
                    num_steps=effective_num_steps,
                    debug_rrt_failures=debug_rrt_failures,
                )
            elif action_name == "place":
                print("  ℹ Trying attached place-then-open RRT plan")
                hybrid_result = plan_attached_place(
                    planner,
                    q_start,
                    q_goal,
                    moving_objects,
                    num_steps=effective_num_steps,
                    debug_rrt_failures=debug_rrt_failures,
                )
            elif action_name == "place_sequence":
                print("  ℹ Trying attached place-sequence RRT plan")
                hybrid_result = plan_place_sequence(
                    planner,
                    q_start,
                    q_goal,
                    moving_objects,
                    num_steps=effective_num_steps,
                    debug_rrt_failures=debug_rrt_failures,
                )
            else:
                print("  ℹ Trying hybrid close-then-lift RRT plan")
                hybrid_result = plan_hybrid_attached_pick(
                    planner,
                    q_start,
                    q_goal,
                    moving_objects,
                    num_steps=effective_num_steps,
                )
            planner.allowed_object_contact_ids = set()

            if hybrid_result is not None:
                trajectory, attachment_phase, raw_num_waypoints = hybrid_result
                used_interpolation_fallback = False
                print(
                    f"  ✓ Hybrid plan succeeded; "
                    f"attachment at step {attachment_phase['attach_step']}"
                )
            else:
                planning_stats["rrt_failures"] += 1
                if debug_rrt_failures and action_name != "cluttered_pick":
                    planner.print_failure_diagnostics(q_start, q_goal)
                failed_label = (
                    "cluttered pick"
                    if action_name == "cluttered_pick"
                    else "move_align"
                    if action_name == "move_align"
                    else "place"
                    if action_name == "place"
                    else "place_sequence"
                    if action_name == "place_sequence"
                    else "pick"
                )
                print(
                    f"  ⚠ Hybrid {failed_label} plan failed; "
                    "skipping sample"
                )
                planning_stats["skipped_pairs"] += 1
                continue
        else:
            if action_name == "align":
                if descriptor_type in ("align_z_descent", "align_xy"):
                    if effective_controller_mode in ("proportional", "proportional_until_aligned"):
                        stop_on_alignment = effective_controller_mode == "proportional_until_aligned"
                        alignment_check = "xy" if descriptor_type == "align_xy" else "full"
                        print(
                            f"  ℹ Using proportional-controller {descriptor_type} plan"
                            + (" until aligned" if stop_on_alignment else "")
                        )
                        staged_result = plan_controller_align_descent(
                            planner,
                            q_start,
                            q_goal,
                            num_steps=effective_num_steps,
                            active_steps=effective_active_steps,
                            lift_gain=controller_lift_gain,
                            base_gain=controller_base_gain,
                            arm_gain=controller_arm_gain,
                            goal_tolerance=controller_goal_tolerance,
                            stop_on_alignment=stop_on_alignment,
                            alignment_check=alignment_check,
                        )
                        failure_label = f"Controller {descriptor_type}"
                    else:
                        print(f"  ℹ Using direct {descriptor_type} plan")
                        staged_result = plan_direct_align_descent(
                            planner,
                            q_start,
                            q_goal,
                            num_steps=effective_num_steps,
                            active_steps=effective_active_steps,
                        )
                        failure_label = f"Direct {descriptor_type}"
                else:
                    if effective_controller_mode in ("proportional", "proportional_until_aligned"):
                        stop_on_alignment = effective_controller_mode == "proportional_until_aligned"
                        staged_result = plan_staged_align_controller_descent(
                            planner,
                            q_start,
                            q_goal,
                            num_steps=effective_num_steps,
                            debug_rrt_failures=debug_rrt_failures,
                            lift_gain=controller_lift_gain,
                            base_gain=controller_base_gain,
                            arm_gain=controller_arm_gain,
                            goal_tolerance=controller_goal_tolerance,
                            stop_on_alignment=stop_on_alignment,
                            alignment_check="full",
                        )
                        failure_label = "Staged align controller descent"
                    else:
                        staged_result = plan_staged_align_rrt(
                            planner,
                            q_start,
                            q_goal,
                            num_steps=effective_num_steps,
                            debug_rrt_failures=debug_rrt_failures,
                        )
                        failure_label = "Staged align RRT"
                planner.allowed_object_contact_ids = set()

                if staged_result is None:
                    planning_stats["rrt_failures"] += 1
                    print(
                        f"  ⚠ {failure_label} failed; "
                        "skipping sample"
                    )
                    planning_stats["skipped_pairs"] += 1
                    continue

                trajectory, staged_phase, raw_num_waypoints = staged_result
                raw_trajectory = trajectory
                already_resampled = effective_num_steps is not None
                used_interpolation_fallback = False
                print(
                    f"  ✓ {staged_phase['mode']} succeeded: "
                    f"{raw_num_waypoints} raw waypoints → {len(trajectory)} fixed steps"
                )
            else:
                q_start_plan, q_goal_plan = freeze_moving_objects_for_planning(
                    env,
                    q_start,
                    q_goal,
                    moving_objects,
                )

                raw_trajectory = planner.plan(q_start_plan, q_goal_plan)
                planner.allowed_object_contact_ids = set()

                if raw_trajectory is None:
                    planning_stats["rrt_failures"] += 1
                    if debug_rrt_failures:
                        planner.print_failure_diagnostics(q_start_plan, q_goal_plan)
                    print(
                        "  ⚠ RRT motion planning failed; "
                        "skipping sample"
                    )
                    planning_stats["skipped_pairs"] += 1
                    continue
                else:
                    already_resampled = False
                    used_interpolation_fallback = False

            if raw_num_waypoints is None:
                raw_num_waypoints = len(raw_trajectory)
            trajectory = raw_trajectory
            if effective_num_steps is not None and not already_resampled:
                trajectory = planner.resample_trajectory(raw_trajectory, effective_num_steps)
                print(
                    f"  ✓ Resampled trajectory: {len(raw_trajectory)} raw waypoints "
                    f"→ {len(trajectory)} fixed steps"
                )
            elif already_resampled:
                if action_name == "align":
                    print(
                        f"  ✓ Align planner allocated {effective_num_steps} fixed steps"
                    )
                else:
                    print(
                        f"  ✓ Staged fallback allocated {effective_num_steps} fixed steps "
                        "across 3 sequential phases"
                    )

            trajectory = interpolate_moving_objects(
                env,
                trajectory,
                q_start,
                q_goal,
                moving_objects,
            )

        if moving_objects:
            if attachment_phase is not None:
                print(
                    f"  ✓ Applied rigid object attachment "
                    f"at step {attachment_phase['attach_step']}"
                )
            else:
                print(f"  ✓ Restored object motion for objects: {moving_objects}")
        
        raw_state_observations, state_observations = trajectory_to_state_observations(env, trajectory)

        final_alignment = None
        if sampled_data.get("action") == "align":
            if descriptor_type == "align_xy":
                aligned, dx, dy, dz = xy_alignment_info(env, trajectory[-1], obj_id=0)
                final_check_name = "xy alignment"
            else:
                aligned, dx, dy, dz = final_alignment_info(env, trajectory[-1], obj_id=0)
                final_check_name = "alignment"
            final_alignment = {
                "aligned": bool(aligned),
                "check": final_check_name,
                "dx": dx,
                "dy": dy,
                "dz": dz,
            }
            if aligned:
                print(
                    f"  ✓ Final {final_check_name} check: "
                    f"dx={dx:+.4f}, dy={dy:+.4f}, dz={dz:+.4f}"
                )
            else:
                planning_stats["final_alignment_failures"] += 1
                print(
                    f"  ⚠ Final {final_check_name} check failed: "
                    f"dx={dx:+.4f}, dy={dy:+.4f}, dz={dz:+.4f}"
                )
                print("  ⚠ Skipping align sample because final predicate check failed")
                planning_stats["skipped_pairs"] += 1
                continue

        print(
            f"  ✓ Trajectory planned: {len(trajectory)} waypoints "
            f"with {len(state_observations[0])}-D state observations"
        )
        trajectories.append({
            "waypoints": trajectory,
            "state_observations": state_observations,
            "raw_state_observations": raw_state_observations,
            "raw_num_waypoints": raw_num_waypoints,
            "resampled_num_steps": effective_num_steps,
            "descriptor_type": descriptor_type,
            "moving_objects": moving_objects,
            "used_interpolation_fallback": used_interpolation_fallback,
            "attachment_phase": attachment_phase,
            "final_alignment": final_alignment,
        })
        planning_stats["planned_trajectories"] += 1
        descriptor_success_counts[descriptor_type] = descriptor_success_counts.get(descriptor_type, 0) + 1
    
    planning_stats["descriptor_success_counts"] = descriptor_success_counts
    sampled_data["planning_stats"] = planning_stats
    return trajectories


def is_sequence_sampled_data(sampled_data: dict) -> bool:
    """Return True for chained sequence JSON from generate_dataset_pipeline.py."""
    return "sequences" in sampled_data and "sequence_actions" in sampled_data


def action_name_from_text(action_text: str) -> str:
    """Extract an action name from text like '(place_sequence object0 container0)'."""
    stripped = action_text.strip()
    if stripped.startswith("("):
        stripped = stripped[1:]
    return stripped.split()[0].rstrip(")") if stripped else "unknown"


def sequence_primitive_planning_config(
    primitive_action: str, primitive: Dict[str, Any]
) -> Tuple[Dict[str, Any], Optional[Dict[str, str]]]:
    """Return sequence-only planning overrides for a grounded primitive.

    Every symbolic align action must execute a complete safe-height XY phase
    followed by proportional Z descent.  The grounded object arguments remain
    in the copied primitive and are resolved by the existing IK path.
    """
    primitive_sample = dict(primitive)
    if primitive_action == "align":
        primitive_sample["descriptor_type"] = "normal_align"
        return primitive_sample, {"normal_align": "proportional"}
    return primitive_sample, None


def plan_sequence_trajectories(
    env,
    sampled_data: dict,
    planner: RRTConnectPlanner,
    num_steps: Optional[int] = None,
    target_trajectories: Optional[int] = None,
    controller_lift_gain: float = 6.0,
    controller_base_gain: float = 6.0,
    controller_arm_gain: float = 6.0,
    controller_goal_tolerance: float = 5e-3,
    cluttered_pick_approach_mode: str = "staged_xy_then_z",
    debug_rrt_failures: bool = False,
) -> List[Dict[str, Any]]:
    """
    Plan long trajectories from chained primitive samples.

    Each primitive is planned with the existing single-primitive planner, then
    all primitive waypoint lists are concatenated into one sequence trajectory.
    This keeps the sequence path generic for any primitive action already
    supported by plan_trajectories().
    """
    sequences = sampled_data.get("sequences", [])
    num_objects = sampled_data.get("num_objects", 1)
    trajectories = []
    planning_stats = {
        "sampled_sequences": len(sequences),
        "planned_trajectories": 0,
        "failed_sequences": 0,
        "failed_primitives": 0,
        "sequence_actions": sampled_data.get("sequence_actions", []),
        "controller_lift_gain": float(controller_lift_gain),
        "controller_base_gain": float(controller_base_gain),
        "controller_arm_gain": float(controller_arm_gain),
        "controller_goal_tolerance": float(controller_goal_tolerance),
        "cluttered_pick_approach_mode": cluttered_pick_approach_mode,
    }

    print(f"\nPlanning {len(sequences)} chained sequence(s)...")

    for seq_idx, sequence_record in enumerate(sequences):
        if target_trajectories is not None and len(trajectories) >= target_trajectories:
            print(
                f"\nReached target of {target_trajectories} successful sequence "
                "trajectory/trajectories; stopping early."
            )
            break

        primitives = sequence_record.get("primitive_samples", [])
        print(
            f"\n[Sequence {seq_idx + 1}/{len(sequences)}] "
            f"{len(primitives)} primitive(s)"
        )

        all_waypoints = []
        all_state_observations = []
        all_raw_state_observations = []
        primitive_records = []
        sequence_failed = False

        for primitive_idx, primitive in enumerate(primitives):
            action_text = primitive.get("action_text") or primitive.get("grounded_action", "")
            primitive_action = primitive.get("action") or action_name_from_text(action_text)
            primitive_steps = int(primitive.get("num_steps") or num_steps or 75)
            print(
                f"\n  [Primitive {primitive_idx + 1}/{len(primitives)}] "
                f"{action_text} ({primitive_steps} transitions)"
            )

            primitive_sample, primitive_controller_modes = (
                sequence_primitive_planning_config(primitive_action, primitive)
            )
            primitive_data = {
                "action": primitive_action,
                "num_samples": 1,
                "num_objects": num_objects,
                "samples": [primitive_sample],
            }
            primitive_trajectories = plan_trajectories(
                env,
                primitive_data,
                planner,
                # Primitive planners parameterize waypoint count. A trajectory
                # with N action transitions therefore needs N + 1 waypoints.
                num_steps=primitive_steps + 1,
                target_trajectories=1,
                target_descriptor_counts=None,
                descriptor_num_steps=None,
                descriptor_active_steps=None,
                descriptor_controller_modes=primitive_controller_modes,
                controller_lift_gain=controller_lift_gain,
                controller_base_gain=controller_base_gain,
                controller_arm_gain=controller_arm_gain,
                controller_goal_tolerance=controller_goal_tolerance,
                cluttered_pick_approach_mode=cluttered_pick_approach_mode,
                debug_rrt_failures=debug_rrt_failures,
            )

            if not primitive_trajectories:
                print(
                    f"  ✗ Sequence {seq_idx} failed at primitive {primitive_idx}: "
                    f"{action_text}"
                )
                planning_stats["failed_primitives"] += 1
                sequence_failed = True
                break

            primitive_record = primitive_trajectories[0]
            boundary_qpos_distance = None
            transition_start = max(len(all_waypoints) - 1, 0)
            if all_waypoints:
                next_start_waypoint = primitive_record["waypoints"][0]
                next_start_obs = primitive_record["state_observations"][0]
                next_start_raw_obs = primitive_record["raw_state_observations"][0]
                boundary_qpos_distance = float(
                    np.linalg.norm(
                        np.asarray(all_waypoints[-1])
                        - np.asarray(next_start_waypoint)
                    )
                )
                print(
                    f"  Sequence boundary qpos distance: "
                    f"{boundary_qpos_distance:.6f}"
                )
                all_waypoints[-1] = np.asarray(next_start_waypoint).copy()
                all_state_observations[-1] = np.asarray(next_start_obs).copy()
                all_raw_state_observations[-1] = np.asarray(next_start_raw_obs).copy()
                print("  ✓ Snapped previous primitive endpoint to next primitive start")

            append_start = 1 if all_waypoints else 0
            all_waypoints.extend(primitive_record["waypoints"][append_start:])
            all_state_observations.extend(
                primitive_record["state_observations"][append_start:]
            )
            all_raw_state_observations.extend(
                primitive_record["raw_state_observations"][append_start:]
            )
            transition_end = transition_start + len(primitive_record["waypoints"]) - 1
            primitive_records.append({
                "primitive_index": primitive_idx,
                "action_text": action_text,
                "action": primitive_action,
                "num_waypoints": len(primitive_record["waypoints"]),
                "raw_num_waypoints": primitive_record.get("raw_num_waypoints"),
                "descriptor_type": primitive_record.get("descriptor_type"),
                "moving_objects": primitive_record.get("moving_objects", []),
                "attachment_phase": primitive_record.get("attachment_phase"),
                "boundary_qpos_distance": boundary_qpos_distance,
                "transition_start": transition_start,
                "transition_end": transition_end,
            })

        if sequence_failed:
            planning_stats["failed_sequences"] += 1
            continue

        moving_objects = sorted({
            obj
            for primitive_record in primitive_records
            for obj in primitive_record.get("moving_objects", [])
        })
        trajectories.append({
            "waypoints": all_waypoints,
            "state_observations": all_state_observations,
            "raw_state_observations": all_raw_state_observations,
            "raw_num_waypoints": sum(
                record.get("raw_num_waypoints") or 0
                for record in primitive_records
            ),
            "resampled_num_steps": len(all_waypoints),
            "descriptor_type": sampled_data.get("mode", "sequence"),
            "moving_objects": moving_objects,
            "used_interpolation_fallback": False,
            "attachment_phase": None,
            "final_alignment": None,
            "sequence_index": sequence_record.get("sequence_index", seq_idx),
            "sequence_actions": sampled_data.get("sequence_actions", []),
            "sequence_primitive_records": primitive_records,
        })
        planning_stats["planned_trajectories"] += 1
        print(
            f"  ✓ Sequence planned: {len(all_waypoints)} total waypoints "
            f"from {len(primitives)} primitive(s)"
        )

    sampled_data["planning_stats"] = planning_stats
    return trajectories


def save_trajectories(
    trajectories: List[Dict[str, Any]],
    action_name: str,
    output_dir: Path = None,
    num_steps: Optional[int] = None,
    output_file: Optional[Path] = None,
) -> Path:
    """
    Save trajectories to JSON.
    
    Args:
        trajectories: List of trajectory records
        action_name: Action name (e.g., "align")
        output_dir: Output directory
        num_steps: Fixed trajectory length if resampling was enabled
    
    Returns:
        Path to saved file
    """
    if output_file is not None:
        output_dir = output_file.parent
    elif output_dir is None:
        output_dir = repo_root / "json_trajectories"
    
    output_dir.mkdir(parents=True, exist_ok=True)
    
    data = {
        "action": action_name,
        "num_trajectories": len(trajectories),
        "fixed_num_steps": num_steps,
        "descriptor_counts": {},
        "trajectories": []
    }
    
    for traj_record in trajectories:
        descriptor_type = traj_record.get("descriptor_type", "unknown")
        data["descriptor_counts"][descriptor_type] = (
            data["descriptor_counts"].get(descriptor_type, 0) + 1
        )
        traj = traj_record["waypoints"]
        waypoints = [np.array(q).tolist() for q in traj]
        state_observations = [
            np.array(obs, dtype=np.float32).tolist()
            for obs in traj_record["state_observations"]
        ]
        raw_state_observations = [
            np.array(obs, dtype=np.float32).tolist()
            for obs in traj_record["raw_state_observations"]
        ]
        data["trajectories"].append({
            "waypoints": waypoints,
            "state_observations": state_observations,
            "raw_state_observations": raw_state_observations,
            "state_observation_dim": len(state_observations[0]) if state_observations else 0,
            "state_observation_normalized": True,
            "num_waypoints": len(waypoints),
            "raw_num_waypoints": traj_record.get("raw_num_waypoints"),
            "resampled_num_steps": traj_record.get("resampled_num_steps"),
            "descriptor_type": descriptor_type,
            "moving_objects": traj_record.get("moving_objects", []),
            "used_interpolation_fallback": traj_record.get("used_interpolation_fallback", False),
            "attachment_phase": traj_record.get("attachment_phase"),
            "final_alignment": traj_record.get("final_alignment"),
            "sequence_index": traj_record.get("sequence_index"),
            "sequence_actions": traj_record.get("sequence_actions"),
            "sequence_primitive_records": traj_record.get("sequence_primitive_records"),
        })
    
    if output_file is None:
        output_file = output_dir / f"trajectories_{action_name}_{len(trajectories)}trajs.json"
    with open(output_file, 'w') as f:
        json.dump(data, f, indent=2)
    
    print(f"\n✓ Saved {len(trajectories)} trajectories to {output_file}")
    return output_file


def main(
    input_file: Path = None,
    scene_xml: str = "simple_scene.xml",
    num_steps: Optional[int] = None,
    target_trajectories: Optional[int] = None,
    target_descriptor_counts: Optional[Dict[str, int]] = None,
    descriptor_num_steps: Optional[Dict[str, int]] = None,
    descriptor_active_steps: Optional[Dict[str, int]] = None,
    descriptor_controller_modes: Optional[Dict[str, str]] = None,
    controller_lift_gain: float = 6.0,
    controller_base_gain: float = 6.0,
    controller_arm_gain: float = 6.0,
    controller_goal_tolerance: float = 5e-3,
    cluttered_pick_approach_mode: str = "staged_xy_then_z",
    rrt_timeout: float = 30.0,
    output_file: Optional[Path] = None,
    debug_rrt_failures: bool = False,
):
    """
    Main pipeline: load poses → IK → RRTConnect → save trajectories.
    """
    print("=" * 70)
    print("Motion Planning Pipeline: Poses → IK → RRTConnect → Trajectories")
    print("=" * 70)

    # Resolve and load the sampled descriptor before creating the environment.
    # The descriptor tells us how many objects should be active in observations
    # and planning; cluttered stages need this to include object1/object2.
    if input_file is None:
        json_dir = repo_root / "json_samples"
        json_files = list(json_dir.glob("sampled_states_*.json"))

        if not json_files:
            print(f"ERROR: No sampled_states JSON files found in {json_dir}")
            return

        input_file = sorted(json_files)[-1]

    if not input_file.exists():
        print(f"ERROR: File not found: {input_file}")
        return

    sampled_data = load_sampled_pairs(input_file)
    sequence_mode = is_sequence_sampled_data(sampled_data)
    action_name = (
        sampled_data.get("mode", "sequence")
        if sequence_mode
        else sampled_data.get('action', 'unknown')
    )
    num_samples = (
        len(sampled_data.get("sequences", []))
        if sequence_mode
        else len(sampled_data.get('samples', []))
    )
    num_objects = int(sampled_data.get("num_objects", 1))
    
    # =========================================================================
    # Step 1: Setup environment
    # =========================================================================
    print(f"\n[Step 1] Setup Environment")
    print("─" * 70)
    
    env = StretchPickEnv(num_objects=num_objects, scene_xml=scene_xml)
    print(f"✓ StretchPickEnv initialized")
    print(f"✓ scene_xml={scene_xml}")
    
    planner = RRTConnectPlanner(
        env, 
        max_iterations=5000,
        step_size=0.1,
        goal_sample_rate=0.1,
        timeout=rrt_timeout,
    )
    print(f"✓ RRTConnect planner initialized (timeout={rrt_timeout:.1f}s per call)")
    
    # =========================================================================
    # Step 2: Load sampled poses
    # =========================================================================
    print(f"\n[Step 2] Load Sampled Poses")
    print("─" * 70)
    
    print(f"Input file: {input_file}")
    if sequence_mode:
        print(f"✓ Loaded {num_samples} sampled sequence(s) for mode: {action_name}")
        print(f"✓ Sequence actions: {sampled_data.get('sequence_actions', [])}")
    else:
        print(f"✓ Loaded {num_samples} sampled pair(s) for action: {action_name}")
    print(f"✓ JSON requests num_objects={num_objects}")
    
    # =========================================================================
    # Step 3: Solve IK and plan trajectories
    # =========================================================================
    print(f"\n[Step 3] Solve IK and Plan Trajectories")
    print("─" * 70)
    
    if sequence_mode:
        if target_descriptor_counts:
            raise ValueError(
                "--target-descriptor-count is not supported for sequence JSON yet. "
                "Use --target-trajectories for full sequence count."
            )
        trajectories = plan_sequence_trajectories(
            env,
            sampled_data,
            planner,
            num_steps=num_steps,
            target_trajectories=target_trajectories,
            controller_lift_gain=controller_lift_gain,
            controller_base_gain=controller_base_gain,
            controller_arm_gain=controller_arm_gain,
            controller_goal_tolerance=controller_goal_tolerance,
            cluttered_pick_approach_mode=cluttered_pick_approach_mode,
            debug_rrt_failures=debug_rrt_failures,
        )
    else:
        trajectories = plan_trajectories(
            env,
            sampled_data,
            planner,
            num_steps=num_steps,
            target_trajectories=target_trajectories,
            target_descriptor_counts=target_descriptor_counts,
            descriptor_num_steps=descriptor_num_steps,
            descriptor_active_steps=descriptor_active_steps,
            descriptor_controller_modes=descriptor_controller_modes,
            controller_lift_gain=controller_lift_gain,
            controller_base_gain=controller_base_gain,
            controller_arm_gain=controller_arm_gain,
            controller_goal_tolerance=controller_goal_tolerance,
            cluttered_pick_approach_mode=cluttered_pick_approach_mode,
            debug_rrt_failures=debug_rrt_failures,
        )
    
    # =========================================================================
    # Step 4: Save trajectories
    # =========================================================================
    print(f"\n[Step 4] Save Trajectories")
    print("─" * 70)
    
    output_file = save_trajectories(
        trajectories,
        action_name,
        num_steps=num_steps,
        output_file=output_file,
    )
    
    # =========================================================================
    # Step 5: Summary
    # =========================================================================
    print(f"\n[Step 5] Summary")
    print("─" * 70)
    planning_stats = sampled_data.get("planning_stats", {})
    rrt_failures = planning_stats.get("rrt_failures", 0)
    fallback_trajectories = planning_stats.get("fallback_trajectories", 0)
    final_alignment_failures = planning_stats.get("final_alignment_failures", 0)
    initial_ik_failures = planning_stats.get("initial_ik_failures", 0)
    goal_ik_failures = planning_stats.get("goal_ik_failures", 0)
    skipped_pairs = planning_stats.get("skipped_pairs", 0)
    quota_skipped_pairs = planning_stats.get("quota_skipped_pairs", 0)
    descriptor_success_counts = planning_stats.get("descriptor_success_counts", {})
    target_descriptor_counts = planning_stats.get("target_descriptor_counts", {})
    descriptor_num_steps = planning_stats.get("descriptor_num_steps", {})
    descriptor_active_steps = planning_stats.get("descriptor_active_steps", {})
    descriptor_controller_modes = planning_stats.get("descriptor_controller_modes", {})
    rrt_failure_rate = (rrt_failures / num_samples * 100.0) if num_samples else 0.0
    print(f"""
Successfully planned trajectories:
  - Action: {action_name}
  - Sampled pairs: {num_samples}
  - Planned trajectories: {len(trajectories)}
  - Target trajectories: {target_trajectories if target_trajectories is not None else "disabled"}
  - Target descriptor counts: {target_descriptor_counts if target_descriptor_counts else "disabled"}
  - Planned descriptor counts: {descriptor_success_counts if descriptor_success_counts else "n/a"}
  - Fixed steps: {num_steps if num_steps is not None else "disabled"}
  - Descriptor step overrides: {descriptor_num_steps if descriptor_num_steps else "disabled"}
  - Descriptor active-step overrides: {descriptor_active_steps if descriptor_active_steps else "disabled"}
  - Descriptor controller modes: {descriptor_controller_modes if descriptor_controller_modes else "disabled"}
  - Controller gains: base={planning_stats.get("controller_base_gain", "n/a")}, lift={planning_stats.get("controller_lift_gain", "n/a")}, arm={planning_stats.get("controller_arm_gain", "n/a")}
  - Cluttered pick approach mode: {planning_stats.get("cluttered_pick_approach_mode", "n/a")}
  - Output file: {output_file}

Planning failure statistics:
  - Initial IK failures: {initial_ik_failures}/{num_samples}
  - Goal IK failures: {goal_ik_failures}/{num_samples}
  - RRT failures: {rrt_failures}/{num_samples} ({rrt_failure_rate:.2f}%)
  - Fallback trajectories used: {fallback_trajectories}/{num_samples}
  - Final alignment failures: {final_alignment_failures}/{num_samples}
  - Skipped pairs: {skipped_pairs}/{num_samples}
  - Quota-skipped pairs: {quota_skipped_pairs}/{num_samples}
    """)


if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser(description="Plan trajectories from sampled poses")
    parser.add_argument("--input", type=str, default=None,
                       help="Input JSON file with sampled poses (auto-finds latest if not specified)")
    parser.add_argument("--output", type=str, default=None,
                       help="Output trajectory JSON path. Defaults to json_trajectories/trajectories_<action>_<N>trajs.json")
    parser.add_argument("--scene-xml", type=str, default="simple_scene.xml",
                       help="MuJoCo scene XML under stretch_env/assets, or an absolute/relative XML path.")
    parser.add_argument("--num-steps", type=int, default=None,
                       help="Resample each planned trajectory to this fixed number of waypoints")
    parser.add_argument("--target-trajectories", type=int, default=None,
                       help="Stop after this many successful trajectories have been saved")
    parser.add_argument("--target-descriptor-count", action="append", default=[],
                       help="Descriptor quota like normal_align=2800. Can be passed multiple times. If provided, quotas replace --target-trajectories stopping behavior.")
    parser.add_argument("--descriptor-num-steps", action="append", default=[],
                       help="Descriptor-specific trajectory length like align_z_descent=37. Can be passed multiple times.")
    parser.add_argument("--descriptor-active-steps", action="append", default=[],
                       help="Descriptor-specific active moving actions before holding goal, like align_z_descent=37. Requires --num-steps or --descriptor-num-steps.")
    parser.add_argument("--descriptor-controller-mode", action="append", default=[],
                       help="Descriptor-specific controller mode like align_z_descent=proportional. Default is no controller override.")
    parser.add_argument("--controller-lift-gain", type=float, default=6.0,
                       help="Proportional lift gain for controller-mode descriptors.")
    parser.add_argument("--controller-base-gain", type=float, default=6.0,
                       help="Proportional base gain for controller-mode descriptors.")
    parser.add_argument("--controller-arm-gain", type=float, default=6.0,
                       help="Proportional arm-extension gain for controller-mode descriptors.")
    parser.add_argument(
        "--controller-goal-tolerance",
        type=float,
        default=5e-3,
        help=(
            "Maximum remaining controller-coordinate error before stopping. "
            "Use a value smaller than the task success tolerance to avoid "
            "boundary-hugging demonstrations."
        ),
    )
    parser.add_argument("--cluttered-pick-approach-mode", type=str,
                       choices=["staged_xy_then_z", "direct"],
                       default="staged_xy_then_z",
                       help="Approach style for cluttered_pick. staged_xy_then_z does high x/y alignment, then vertical z descent before close/lift. direct recovers the old one-shot RRT approach.")
    parser.add_argument(
        "--rrt-timeout",
        type=float,
        default=30.0,
        help="Maximum wall-clock seconds for each RRT planning call.",
    )
    parser.add_argument("--debug-rrt-failures", action="store_true",
                       help="Print collision diagnostics whenever RRT fails")
    
    args = parser.parse_args()
    
    input_file = Path(args.input) if args.input else None
    target_descriptor_counts = parse_descriptor_count_specs(args.target_descriptor_count)
    descriptor_num_steps = parse_descriptor_num_steps_specs(args.descriptor_num_steps)
    descriptor_active_steps = parse_descriptor_active_steps_specs(args.descriptor_active_steps)
    descriptor_controller_modes = parse_descriptor_controller_mode_specs(args.descriptor_controller_mode)
    main(
        input_file,
        scene_xml=args.scene_xml,
        num_steps=args.num_steps,
        target_trajectories=args.target_trajectories,
        target_descriptor_counts=target_descriptor_counts,
        descriptor_num_steps=descriptor_num_steps,
        descriptor_active_steps=descriptor_active_steps,
        descriptor_controller_modes=descriptor_controller_modes,
        controller_lift_gain=args.controller_lift_gain,
        controller_base_gain=args.controller_base_gain,
        controller_arm_gain=args.controller_arm_gain,
        controller_goal_tolerance=args.controller_goal_tolerance,
        cluttered_pick_approach_mode=args.cluttered_pick_approach_mode,
        rrt_timeout=args.rrt_timeout,
        output_file=Path(args.output) if args.output else None,
        debug_rrt_failures=args.debug_rrt_failures,
    )
