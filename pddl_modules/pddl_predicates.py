"""
PDDL Predicate Rules - Coordinate to Discrete Mapping

Defines the mathematical rules that map continuous MuJoCo state to discrete PDDL predicates.
These rules are REUSABLE and should be used consistently across:
- State extraction (MuJoCo → PDDL)
- Symbolic actoin → continuous control validation 

Architecture:
    This module defines the INVARIANT rules that connect continuous and discrete state.
    All modules that need to validate or apply PDDL predicates should import from here.

Example Usage:
    # Extract: MuJoCo state → PDDL predicates
    if check_on_table(x, y, z, table_bounds, z_threshold):
        state.on_table.add(obj_id)
    
    # Execute: Apply effect via MuJoCo control
    while not check_alignment(ee_pos, obj_pos, threshold):
        move_gripper_toward(obj_pos)
"""

import numpy as np

# ============================================================================
# ALIGNMENT PREDICATE CONSTRAINTS
# ============================================================================
# These constants define what "aligned" means in the continuous domain.
# Used by:
#   - check_alignment() to validate alignment predicate
#   - pddl_state_sampler.py to sample aligned positions
# ============================================================================

ALIGNMENT_X_TOLERANCE = 0.03      # 3cm horizontal tolerance (left-right)
ALIGNMENT_FRONT_MARGIN = 0.02     # 2cm margin in front (gripper ahead of object)
ALIGNMENT_Z_OFFSET = 0.01         # 1cm above object center for gripper/table clearance
ALIGNMENT_Z_TOLERANCE = 0.005

def check_on_table(
    x: float, y: float, z: float,
    table_x_min: float, table_x_max: float,
    table_y_min: float, table_y_max: float,
    table_z_threshold: float
) -> bool:
    """
    Check if object is on the table (predicate rule).
    
    COORDINATE → PREDICATE MAPPING:
    ──────────────────────────────
    Continuous state (x, y, z) → Discrete predicate (on-table true/false)
    
    Rule: Object is on-table IF:
    - x within table X bounds [x_min, x_max]
    - y within table Y bounds [y_min, y_max]
    - z above table Z threshold (z >= z_threshold)
    
    This rule is INVARIANT and reusable for:
    1. Extracting current state from MuJoCo (pddl_extraction.py)
    2. Validating preconditions before action execution
    3. Verifying effects after action execution
    
    Args:
        x, y, z: Object position in world frame
        table_x_min, table_x_max: Table X bounds
        table_y_min, table_y_max: Table Y bounds
        table_z_threshold: Minimum Z height to be considered on table
    
    Returns:
        True if object is within table bounds and above Z threshold
    
    Example:
        # Object at table center, on surface
        result = check_on_table(
            x=0.0, y=-0.55, z=0.74,
            table_x_min=-0.3, table_x_max=0.3,
            table_y_min=-0.65, table_y_max=-0.45,
            table_z_threshold=0.73
        )
        # → True (object is on table)
    """
    within_x = table_x_min <= x <= table_x_max
    within_y = table_y_min <= y <= table_y_max
    within_z = z >= table_z_threshold
    
    return within_x and within_y and within_z


def check_alignment(
    ee_pos: np.ndarray, 
    obj_pos: np.ndarray, 
    x_tol: float = None,
    front_margin: float = None,
    z_offset: float = None,
    z_tol: float = None
) -> bool:
    """
    Check if object is aligned with end-effector (predicate rule).
    
    COORDINATE → PREDICATE MAPPING:
    ──────────────────────────────
    Continuous state (dx, dy) → Discrete predicate (aligned true/false)
    
    Rule (matches stretch_pick_env.py reward): Object is aligned IF:
    - X alignment: abs(ee_x - obj_x) <= x_tol (default 3cm horizontal tolerance)
    - Y alignment: 0 < (ee_y - obj_y) <= front_margin (gripper in front of object, default 2cm)
    - Z alignment: ee_z is near obj_z + z_offset for gripper/table clearance
    
    This rule is INVARIANT and reusable for:
    1. Extracting current state from MuJoCo (pddl_extraction.py)
    2. Validating preconditions before pick action
    3. Verifying alignment effect during gripper movement
    
    Args:
        ee_pos: End-effector position [x, y, z]
        obj_pos: Object position [x, y, z]
        x_tol: X-axis tolerance in meters (default from ALIGNMENT_X_TOLERANCE constant)
        front_margin: Maximum distance in front in Y-axis (default from ALIGNMENT_FRONT_MARGIN)
                      Positive means gripper is in front of object (ee_y > obj_y)
        z_offset: Desired EE height above object center (default from ALIGNMENT_Z_OFFSET)
        z_tol: Z-axis tolerance in meters (default from ALIGNMENT_Z_TOLERANCE constant)

    Returns:
        True if gripper is horizontally aligned and in front of object
    
    Example:
        ee = np.array([0.0, -0.40, 1.0])
        obj = np.array([0.0, -0.55, 0.75])
        
        # dx = 0.0 (aligned in X), dy = 0.03 (3cm in front, at margin)
        result = check_alignment(ee, obj)  # Uses module constants
        # → True (aligned)
        
        ee = np.array([0.05, -0.40, 1.0])  # 5cm offset in X (exceeds tolerance)
        result = check_alignment(ee, obj)
        # → False (not aligned in X)
    """
    # Use module constants if not specified
    if x_tol is None:
        x_tol = ALIGNMENT_X_TOLERANCE
    if front_margin is None:
        front_margin = ALIGNMENT_FRONT_MARGIN
    if z_offset is None:
        z_offset = ALIGNMENT_Z_OFFSET
    if z_tol is None:
        z_tol = ALIGNMENT_Z_TOLERANCE

    dx = ee_pos[0] - obj_pos[0]  # X difference (left-right)
    dy = ee_pos[1] - obj_pos[1]  # Y difference (front-back, positive = in front)
    
    x_aligned = abs(dx) <= x_tol
    in_front = (dy >= 0.0) and (dy <= front_margin)
    z_aligned = abs((ee_pos[2] - obj_pos[2]) - z_offset) <= z_tol

    return x_aligned and in_front and z_aligned


def check_holding(
    model,
    data,
    obj_id: int,
    finger_geom_ids: list = None
) -> bool:
    """
    Check if object is being held by gripper (predicate rule).
    
    CONTACT → PREDICATE MAPPING:
    ──────────────────────────────
    Continuous state (contacts) → Discrete predicate (holding true/false)
    
    Rule: Object is holding (grasped) IF:
    - left_finger geom is in contact with object geom AND
    - right_finger geom is in contact with object geom
    
    This rule is INVARIANT and reusable for:
    1. Extracting current state from MuJoCo (pddl_extraction.py)
    2. Validating preconditions for place action
    3. Verifying holding effect during gripper close
    
    Args:
        model: MjModel instance (MuJoCo model)
        data: MjData instance (MuJoCo simulator state)
        obj_id: Object ID to check
        finger_geom_ids: List of [left_finger_geom_id, right_finger_geom_id]
                        If None or invalid, returns False
    
    Returns:
        True if object is in contact with both gripper fingers
    
    Example:
        # Check if object 0 is being held
        is_grasped = check_holding(
            env.model, env.data, 
            obj_id=0,
            finger_geom_ids=[left_geom_id, right_geom_id]
        )
        # → True if both fingers contacting object0
        # → False otherwise
    """
    import mujoco
    
    if not finger_geom_ids or len(finger_geom_ids) < 2:
        return False
    
    try:
        obj_geom_name = f"object{obj_id}_geom"
        obj_geom_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, obj_geom_name)
        
        if obj_geom_id < 0:
            return False
        
        left_geom_id, right_geom_id = finger_geom_ids
        left_touch = False
        right_touch = False
        
        # Check contacts - look for object geom in contact list
        for i in range(data.ncon):
            contact = data.contact[i]
            geom1, geom2 = contact.geom1, contact.geom2
            
            # Check if this contact involves the object
            if geom1 == obj_geom_id or geom2 == obj_geom_id:
                # Determine which finger is in contact
                other_geom = geom2 if geom1 == obj_geom_id else geom1
                
                if other_geom == left_geom_id:
                    left_touch = True
                elif other_geom == right_geom_id:
                    right_touch = True
        
        # Grasped if both fingers touch the object
        return left_touch and right_touch
    
    except Exception:
        return False
