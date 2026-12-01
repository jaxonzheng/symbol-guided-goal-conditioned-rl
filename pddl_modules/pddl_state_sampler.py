#!/usr/bin/env python3
"""
Sample continuous MuJoCo states that satisfy symbolic PDDL configurations.

Maps from discrete symbolic predicates to concrete continuous states in MuJoCo.

Example:
    symbolic_config: PDDLState(on_table={0}, aligned={}, holding={}, handempty=True)
    ↓
    continuous_state: {
        'object0_pos': (0.1, -0.55, 0.74),  # Uniformly sampled within table bounds
        'ee_pos': (0.5, -0.5, 0.8),         # Gripper far from object (not aligned)
        'gripper_open': True
    }
"""

import numpy as np
from typing import Dict, Tuple
from pddl_modules.pddl_state_manager import PDDLState
from pddl_modules.pddl_predicates import (
    ALIGNMENT_FRONT_MARGIN,
    ALIGNMENT_X_TOLERANCE,
    ALIGNMENT_Z_OFFSET,
    ALIGNMENT_Z_TOLERANCE,
)


class PDDLStateSampler:
    """Sample continuous states fitting symbolic PDDL configurations."""
    
    def __init__(self, 
                 table_x_min=-0.3, table_x_max=0.3,
                 table_y_min=-0.65, table_y_max=-0.45,
                 table_z_min=0.72, table_z_threshold=0.73,
                 align_distance_threshold=0.05,
                 object_half_height=0.04,
                 on_table_z_jitter=0.0,
                 min_object_xy_distance=0.12,
                 max_position_resample_attempts=100,
                 holding_z_height=0.9,
                 holding_z_jitter=0.01,
                 aligned_goal_z_jitter=ALIGNMENT_Z_TOLERANCE):
        """
        Initialize sampler with table bounds and predicates thresholds.
        
        Args:
            table_x_min, table_x_max: Table X bounds
            table_y_min, table_y_max: Table Y bounds
            table_z_min: Minimum Z for objects (table surface)
            table_z_threshold: Z threshold for on-table predicate
            align_distance_threshold: Distance threshold for alignment
            object_half_height: Half-height of the object geometry for table placement
            on_table_z_jitter: Small upward jitter above the table-resting object center
            min_object_xy_distance: Minimum center-to-center XY distance between table objects
            max_position_resample_attempts: Attempts before accepting the best sampled position
            holding_z_height: Nominal object height for holding goals
            holding_z_jitter: Random variation around holding_z_height
            aligned_goal_z_jitter: Goal-height variation around the nominal
                alignment offset. Must not exceed the alignment tolerance.
        """
        self.table_x_min = table_x_min
        self.table_x_max = table_x_max
        self.table_y_min = table_y_min
        self.table_y_max = table_y_max
        self.table_z_min = table_z_min
        self.table_z_threshold = table_z_threshold
        self.align_distance_threshold = align_distance_threshold
        self.object_half_height = object_half_height
        self.on_table_z_jitter = on_table_z_jitter
        self.min_object_xy_distance = min_object_xy_distance
        self.max_position_resample_attempts = max_position_resample_attempts
        self.holding_z_height = holding_z_height
        self.holding_z_jitter = holding_z_jitter
        if not 0.0 <= aligned_goal_z_jitter <= ALIGNMENT_Z_TOLERANCE:
            raise ValueError(
                "aligned_goal_z_jitter must be between 0 and "
                f"{ALIGNMENT_Z_TOLERANCE} meters"
            )
        self.aligned_goal_z_jitter = aligned_goal_z_jitter
    
    def sample_state(self, pddl_config: PDDLState, num_objects: int = 1) -> Dict:
        """
        Sample ONE continuous state satisfying the symbolic config.
        
        Args:
            pddl_config: PDDLState with on_table, aligned, holding, handempty
            num_objects: Total number of objects in scene
        
        Returns:
            dict with continuous state:
            {
                'object0_pos': (x, y, z),
                'object0_quat': [1, 0, 0, 0],
                'object1_pos': (x, y, z),
                'object1_quat': [1, 0, 0, 0],
                ...
                'ee_pos': (x, y, z),
                'gripper_state': 'open' or 'closed'
            }
        """
        continuous_state = {}
        sampled_table_positions = []
        
        # Sample object positions and quaternions
        for obj_id in range(num_objects):
            if obj_id in pddl_config.on_table:
                # Object on table: z >= threshold, within x,y bounds
                pos = self._sample_spaced_on_table_position(sampled_table_positions)
                sampled_table_positions.append(pos)
            elif obj_id in pddl_config.holding:
                # Object being held: above table, in gripper workspace
                pos = self._sample_holding_position()
            else:
                # Object elsewhere (pushed off table, in a bin, etc.)
                pos = self._sample_off_table_position()
            
            continuous_state[f'object{obj_id}_pos'] = pos
            continuous_state[f'object{obj_id}_quat'] = [1, 0, 0, 0]  # Identity quaternion
        
        # Sample end-effector position based on the strongest goal predicate.
        # holding implies the gripper and object should be close together, even
        # if the PDDL effect removes the symbolic aligned predicate.
        if pddl_config.holding:
            held_obj_id = next(iter(pddl_config.holding))
            obj_pos = continuous_state[f'object{held_obj_id}_pos']
            ee_pos = self._sample_holding_ee_position(obj_pos)
        elif pddl_config.aligned:
            # Gripper should be close to aligned objects
            aligned_obj_id = next(iter(pddl_config.aligned))
            obj_pos = continuous_state[f'object{aligned_obj_id}_pos']
            ee_pos = self._sample_aligned_ee_position(obj_pos)
        else:
            # Gripper far from objects
            ee_pos = self._sample_nonaligned_ee_position()
        
        continuous_state['ee_pos'] = ee_pos
        continuous_state['gripper_state'] = 'closed' if pddl_config.holding else 'open'
        
        return continuous_state
    
    def _sample_on_table_position(self) -> Tuple[float, float, float]:
        """Sample object position on table."""
        x = np.random.uniform(self.table_x_min, self.table_x_max)
        y = np.random.uniform(self.table_y_min, self.table_y_max)
        # MuJoCo body pos is the object center. For object0, the table top is
        # z=0.72 and the box half-height is 0.04, so a valid resting center is
        # around z=0.76. Sampling from the predicate threshold (0.73) can sink
        # the object into the table and make align goals collide.
        resting_center_z = self.table_z_min + self.object_half_height
        z = resting_center_z + np.random.uniform(0.0, self.on_table_z_jitter)
        return (x, y, z)

    def _sample_spaced_on_table_position(self, existing_positions) -> Tuple[float, float, float]:
        """Sample an on-table object pose with minimum XY spacing from existing objects."""
        best_pos = None
        best_min_dist = -np.inf

        for _ in range(self.max_position_resample_attempts):
            pos = self._sample_on_table_position()
            if not existing_positions:
                return pos

            min_dist = min(
                np.linalg.norm(np.asarray(pos[:2]) - np.asarray(existing[:2]))
                for existing in existing_positions
            )
            if min_dist >= self.min_object_xy_distance:
                return pos
            if min_dist > best_min_dist:
                best_pos = pos
                best_min_dist = min_dist

        # With dense scenes we prefer returning the best attempt over failing
        # the whole batch, but callers can inspect pairwise distances if needed.
        return best_pos
    
    def _sample_holding_position(self, base_xy: Tuple[float, float] = None) -> Tuple[float, float, float]:
        """Sample object position when being held (above table)."""
        if base_xy is None:
            x = np.random.uniform(self.table_x_min, self.table_x_max)
            y = np.random.uniform(self.table_y_min, self.table_y_max)
        else:
            x, y = base_xy
        z = np.random.uniform(
            self.holding_z_height - self.holding_z_jitter,
            self.holding_z_height + self.holding_z_jitter,
        )
        return (x, y, z)

    def _sample_holding_ee_position(self, obj_pos: Tuple) -> Tuple[float, float, float]:
        """
        Sample gripper position for a held object.

        This is a continuous descriptor for the symbolic predicate (holding ?o):
        the object should be close to the gripper and the gripper should be
        closed. The exact contact geometry is handled later by MuJoCo/control.
        """
        ee_x = obj_pos[0] + np.random.uniform(-0.005, 0.005)
        ee_y = obj_pos[1] + np.random.uniform(-0.005, 0.005)
        # ee_z = obj_pos[2] + np.random.uniform(-0.005, 0.005)
        ee_z = obj_pos[2]
        return (ee_x, ee_y, ee_z)
    
    def _sample_off_table_position(self) -> Tuple[float, float, float]:
        """Sample object position off table."""
        x = np.random.uniform(self.table_x_min - 0.2, self.table_x_max + 0.2)
        y = np.random.uniform(self.table_y_min - 0.2, self.table_y_max + 0.2)
        z = np.random.uniform(0.0, self.table_z_min - 0.01)  # Below table
        return (x, y, z)
    
    def _sample_aligned_ee_position(self, obj_pos: Tuple) -> Tuple[float, float, float]:
        """
        Sample gripper position close to object (aligned).
        Respects alignment constraints from pddl_predicates.py:
        - X: |ee_x - obj_x| <= ALIGNMENT_X_TOLERANCE (3cm)
        - Y: 0 < ee_y - obj_y <= ALIGNMENT_FRONT_MARGIN (in front, within 3cm)
        """
        x_tol = ALIGNMENT_X_TOLERANCE
        front_margin = ALIGNMENT_FRONT_MARGIN
        z_offset = ALIGNMENT_Z_OFFSET
        z_tol = ALIGNMENT_Z_TOLERANCE
        
        # Sample X within tolerance: [obj_x - x_tol, obj_x + x_tol]
        ee_x = np.random.uniform(obj_pos[0] - x_tol, obj_pos[0] + x_tol)
        
        # Sample Y in front: [obj_y + epsilon, obj_y + front_margin]
        # Use small epsilon to ensure strictly positive distance
        eps = 0.001
        ee_y = np.random.uniform(obj_pos[1] + eps, obj_pos[1] + front_margin)
        
        # Z: align at a safe gripper clearance above the object center.
        ee_z = (
            obj_pos[2]
            + z_offset
            + np.random.uniform(-self.aligned_goal_z_jitter,
                                self.aligned_goal_z_jitter)
        )
        
        return (ee_x, ee_y, ee_z)
    
    def _sample_nonaligned_ee_position(self) -> Tuple[float, float, float]:
        """
        Sample gripper position far from objects (non-aligned).
        
        Samples a position that is:
        1. Within robot reachable workspace (not unrealistic)
        2. Clearly NOT in the aligned region (far from table front area)
        """
        # X: within table bounds (robot can reach here)
        x = np.random.uniform(self.table_x_min, self.table_x_max)
        
        # Match StretchPickEnv.reset_model() with arm_ext in [0.0, 0.30].
        # Measured ee_site_y: arm_ext=0.0 -> -0.4148318,
        # arm_ext=0.3 -> -0.7148318.
        # arm_ext=0.4 -> -0.8148318.
        # arm_ext=0.520  -> ee_y = -0.9348318
        y = np.random.uniform(-0.7148318, -0.4148318)
        
        # Z: fixed-height ablation. Keep the initial gripper height matched to
        # StretchPickEnv.reset_model() instead of sampling a broad range.
        z = 0.864519479
        
        return (x, y, z)


def sample_goal_state_from_initial(
    sampler: PDDLStateSampler,
    initial_state: Dict,
    initial_config: PDDLState,
    goal_config: PDDLState,
    num_objects: int = 1,
) -> Dict:
    """
    Sample a goal continuous state using an already-sampled initial scene.

    This is useful when the symbolic target is chosen from the sampled clutter
    scene itself, for example selecting the object with the highest Y position.
    Object poses that are unchanged by the symbolic transition are preserved.
    """
    goal_state = {}

    for obj_id in range(num_objects):
        obj_key_pos = f'object{obj_id}_pos'
        obj_key_quat = f'object{obj_id}_quat'

        obj_state_changed = (
            (obj_id in initial_config.on_table) != (obj_id in goal_config.on_table) or
            (obj_id in initial_config.holding) != (obj_id in goal_config.holding)
        )

        if obj_state_changed:
            if obj_id in goal_config.on_table:
                pos = sampler._sample_on_table_position()
            elif obj_id in goal_config.holding:
                if obj_id in initial_config.on_table:
                    init_pos = initial_state[obj_key_pos]
                    pos = sampler._sample_holding_position(base_xy=init_pos[:2])
                else:
                    pos = sampler._sample_holding_position()
            else:
                pos = sampler._sample_off_table_position()
            goal_state[obj_key_pos] = pos
            goal_state[obj_key_quat] = [1, 0, 0, 0]
        else:
            goal_state[obj_key_pos] = initial_state[obj_key_pos]
            goal_state[obj_key_quat] = initial_state[obj_key_quat]

    if goal_config.holding:
        held_obj_id = next(iter(goal_config.holding))
        obj_pos = goal_state[f'object{held_obj_id}_pos']
        ee_pos = sampler._sample_holding_ee_position(obj_pos)
    elif goal_config.aligned:
        aligned_obj_id = next(iter(goal_config.aligned))
        obj_pos = goal_state[f'object{aligned_obj_id}_pos']
        ee_pos = sampler._sample_aligned_ee_position(obj_pos)
    else:
        ee_pos = sampler._sample_nonaligned_ee_position()

    goal_state['ee_pos'] = ee_pos
    goal_state['gripper_state'] = 'closed' if goal_config.holding else 'open'

    return goal_state


def sample_state_pair(initial_config: PDDLState, 
                     goal_config: PDDLState,
                     table_bounds: Dict = None,
                     num_objects: int = 1) -> Tuple[Dict, Dict]:
    """
    Sample ONE continuous state pair (initial, goal) fitting symbolic configs.
    
    IMPORTANT: Object positions that don't change between configs are REUSED.
    Only gripper positions vary based on aligned/not-aligned constraints.
    
    Args:
        initial_config: PDDLState (preconditions)
        goal_config: PDDLState (effects)
        table_bounds: Dict with table bounds and thresholds
        num_objects: Number of objects in scene
    
    Returns:
        (initial_continuous_state, goal_continuous_state)
    
    Example:
        initial = PDDLState(on_table={0}, aligned={}, ...)
        goal = PDDLState(on_table={0}, aligned={0}, ...)  # Same object, only alignment changes
        bounds = {...}
        
        init_state, goal_state = sample_state_pair(initial, goal, bounds, num_objects=1)
        # object0_pos will be SAME in both states
        # Only ee_pos differs (not aligned vs aligned)
    """
    if table_bounds is None:
        table_bounds = {
            'table_x_min': -0.3, 'table_x_max': 0.3,
            'table_y_min': -0.65, 'table_y_max': -0.45,
            'table_z_threshold': 0.73,
            'align_distance_threshold': 0.05,
            'holding_z_height': 0.9,
            'holding_z_jitter': 0.005,
        }
    
    sampler = PDDLStateSampler(**table_bounds)
    
    # Sample initial state
    initial_state = sampler.sample_state(initial_config, num_objects)
    
    goal_state = sample_goal_state_from_initial(
        sampler,
        initial_state,
        initial_config,
        goal_config,
        num_objects=num_objects,
    )
    
    return initial_state, goal_state
