#!/usr/bin/env python3
"""
Training Pipeline: symbolic action -> preconditions/effects -> sample continuous state pair

Usage:
    python pddl_scripts/training_descriptor_sampler.py
    python pddl_scripts/training_descriptor_sampler.py --action "(pick object0)"
"""

import sys
import json
from pathlib import Path
import copy
import numpy as np
import re

repo_root = Path(__file__).parent.parent
sys.path.insert(0, str(repo_root))

from pddl_modules import (
    PDDLSymbolicActionBridge, 
    parse_ground_action, 
    PDDLStateManager,
    PDDLState,
    PDDLStateSampler,
    sample_goal_state_from_initial,
    sample_state_pair
)
from pddl_modules.pddl_predicates import (
    ALIGNMENT_FRONT_MARGIN,
    ALIGNMENT_X_TOLERANCE,
    ALIGNMENT_Z_OFFSET,
    ALIGNMENT_Z_TOLERANCE,
    check_alignment,
    check_on_table,
    check_holding,
)

TABLE_ACTUAL_X_MIN = -0.4
TABLE_ACTUAL_X_MAX = 0.4
TABLE_ACTUAL_Y_MIN = -0.70
TABLE_ACTUAL_Y_MAX = -0.40

# Safe object-center bounds. These are narrower than the physical tabletop
# because object positions refer to centers; spawning at the physical edge can
# put part of the object off the table.
TABLE_OBJECT_X_MIN = -0.24
TABLE_OBJECT_X_MAX = 0.24
TABLE_OBJECT_Y_MIN = -0.62
TABLE_OBJECT_Y_MAX = -0.48

CONTAINER_INNER_HALF_X = 0.15
CONTAINER_INNER_HALF_Y = 0.11
CONTAINER_WALL_HALF_THICKNESS = 0.006
CONTAINER_BASE_HALF_Z = 0.006
CONTAINER_OBJECT_WALL_CLEARANCE = 0.02
PLACE_OBJECT_WALL_CLEARANCE = 0.05
PLACE_OBJECT_CENTER_Z_OFFSET = 0.052


def make_json_serializable(val):
    """Convert numpy/scalar containers into plain JSON-compatible values."""
    if isinstance(val, np.ndarray):
        return [make_json_serializable(v) for v in val.tolist()]
    if isinstance(val, np.generic):
        return val.item()
    if isinstance(val, (list, tuple)):
        return [make_json_serializable(v) for v in val]
    if isinstance(val, dict):
        return {k: make_json_serializable(v) for k, v in val.items()}
    if isinstance(val, set):
        return sorted(make_json_serializable(v) for v in val)
    return val


def object_name_to_id(name: str) -> int:
    """Convert PDDL object names like object2 into integer IDs."""
    match = re.fullmatch(r"object(\d+)", name.lower())
    if match is None:
        raise ValueError(f"Expected object name like object0, got {name!r}")
    return int(match.group(1))


def infer_num_objects_from_action(action_text: str) -> int:
    """Infer the minimum object count needed by a grounded action."""
    action = parse_ground_action(action_text)
    object_ids = [object_name_to_id(arg) for arg in action.args if arg.lower().startswith("object")]
    return max(object_ids) + 1 if object_ids else 1


def _extract_typed_names(objects_expr, type_name: str) -> list:
    """Extract names of a given type from a typed PDDL :objects list."""
    if not isinstance(objects_expr, list):
        return []

    names = []
    pending = []
    i = 0
    while i < len(objects_expr):
        token = objects_expr[i]
        if token == "-":
            if i + 1 < len(objects_expr) and objects_expr[i + 1] == type_name:
                names.extend(pending)
            pending = []
            i += 2
            continue
        if isinstance(token, str):
            pending.append(token)
        i += 1
    return names


def _extract_typed_objects(objects_expr) -> list:
    """Extract object names from a typed PDDL :objects list."""
    return [
        name for name in _extract_typed_names(objects_expr, "object")
        if re.fullmatch(r"object\d+", name)
    ]


def _extract_typed_containers(objects_expr) -> list:
    """Extract container names from a typed PDDL :objects list."""
    return [
        name for name in _extract_typed_names(objects_expr, "container")
        if re.fullmatch(r"container\d+", name)
    ]


def _extract_problem_init_literals(init_expr):
    """Extract literals from a PDDL problem :init section."""
    if not isinstance(init_expr, list):
        return []
    literals = []
    for part in init_expr:
        if isinstance(part, list):
            literals.extend(PDDLSymbolicActionBridge._extract_literals(part))
    return literals


def load_problem_initial_state(problem_file: Path, bridge: PDDLSymbolicActionBridge):
    """
    Load object declarations and symbolic initial state from a PDDL problem file.

    This lets cluttered stages preserve all clutter objects in the sampled scene,
    instead of using only the selected action's target-object preconditions.
    """
    parsed = PDDLSymbolicActionBridge._parse_pddl_sexpr(problem_file.read_text())

    objects_expr = None
    init_expr = None
    if isinstance(parsed, list):
        for section in parsed:
            if not isinstance(section, list) or not section:
                continue
            key = section[0]
            if key == ":objects":
                objects_expr = section[1:]
            elif key == ":init":
                init_expr = section[1:]

    object_names = _extract_typed_objects(objects_expr)
    container_names = _extract_typed_containers(objects_expr)
    init_literals = _extract_problem_init_literals(init_expr)
    initial_state = bridge.extract_state_spec_from_literals(init_literals)
    if initial_state.holding:
        initial_state.handempty = False
    return object_names, container_names, initial_state


def is_auto_target_action(action) -> bool:
    """Return True when an action asks the sampler to choose the object target."""
    return any(arg.lower() == "auto" for arg in action.args)


def replace_auto_target(action, target_obj_id: int):
    """Build a concrete grounded action by replacing the auto argument."""
    grounded_args = tuple(
        f"object{target_obj_id}" if arg.lower() == "auto" else arg
        for arg in action.args
    )
    return parse_ground_action(f"({action.name} {' '.join(grounded_args)})")


def container_name_to_id(name: str) -> int:
    """Convert PDDL container names like container0 into integer IDs."""
    match = re.fullmatch(r"container(\d+)", name.lower())
    if match is None:
        raise ValueError(f"Expected container name like container0, got {name!r}")
    return int(match.group(1))


def choose_target_object(initial_state: dict, candidate_obj_ids, target_policy: str) -> int:
    """Choose an object target from a sampled scene."""
    candidates = sorted(candidate_obj_ids)
    if not candidates:
        raise ValueError("Cannot choose an automatic target without candidate objects.")

    if target_policy == "random":
        return int(np.random.choice(candidates))

    if target_policy == "highest-y":
        return max(candidates, key=lambda obj_id: initial_state[f"object{obj_id}_pos"][1])

    raise ValueError(f"Unsupported automatic target policy: {target_policy}")


def ground_goal_config_for_action(
    bridge: PDDLSymbolicActionBridge,
    initial_config: PDDLState,
    action,
) -> PDDLState:
    """Ground an action's effects and apply them to an initial symbolic state."""
    schema = bridge._get_schema(action)
    grounded_effects = bridge._ground_literals(schema.effects, schema.parameters, action.args)
    return bridge.apply_effects_to_state(initial_config, grounded_effects)


def sample_container_position(sampler: PDDLStateSampler):
    """Sample a container pose on the table for descriptor generation."""
    # Keep the full larger tray on the physical table. These constants match
    # container0 in simple_scene.xml and the table geom size/position.
    container_half_x = CONTAINER_INNER_HALF_X + CONTAINER_WALL_HALF_THICKNESS
    container_half_y = CONTAINER_INNER_HALF_Y + CONTAINER_WALL_HALF_THICKNESS

    x_min = TABLE_ACTUAL_X_MIN + container_half_x
    x_max = TABLE_ACTUAL_X_MAX - container_half_x
    y_min = TABLE_ACTUAL_Y_MIN + container_half_y
    y_max = TABLE_ACTUAL_Y_MAX - container_half_y

    if x_min > x_max or y_min > y_max:
        raise ValueError(
            "Container is too large for the configured table sampling bounds: "
            f"x=[{x_min:.3f}, {x_max:.3f}], y=[{y_min:.3f}, {y_max:.3f}]"
        )

    x = np.random.uniform(x_min, x_max)
    y = np.random.uniform(y_min, y_max)
    z = sampler.table_z_min + CONTAINER_BASE_HALF_Z
    return (x, y, z)


def sample_container_interior_object_xy(
    container_pos,
    object_half_x: float = 0.02,
    object_half_y: float = 0.04,
    wall_clearance: float = CONTAINER_OBJECT_WALL_CLEARANCE,
):
    """
    Sample a safe object center inside container0's interior footprint.

    The sampled point is random, but leaves enough margin so the whole object
    stays inside the tray instead of hanging over a wall.
    """
    safe_half_x = (
        CONTAINER_INNER_HALF_X
        - object_half_x
        - wall_clearance
    )
    safe_half_y = (
        CONTAINER_INNER_HALF_Y
        - object_half_y
        - wall_clearance
    )
    if safe_half_x <= 0.0 or safe_half_y <= 0.0:
        raise ValueError(
            "Object is too large for the container interior margins: "
            f"safe_half_x={safe_half_x:.3f}, safe_half_y={safe_half_y:.3f}"
        )

    x = container_pos[0] + np.random.uniform(-safe_half_x, safe_half_x)
    y = container_pos[1] + np.random.uniform(-safe_half_y, safe_half_y)
    return x, y


def sample_container_interior_object_xy_avoiding(
    container_pos,
    occupied_positions,
    min_xy_distance: float = 0.11,
    max_attempts: int = 500,
    wall_clearance: float = PLACE_OBJECT_WALL_CLEARANCE,
):
    """Sample a container placement that avoids already placed objects."""
    best_xy = None
    best_min_dist = -np.inf
    occupied_xy = [np.asarray(pos[:2], dtype=float) for pos in occupied_positions]

    for _ in range(max_attempts):
        xy = sample_container_interior_object_xy(
            container_pos,
            wall_clearance=wall_clearance,
        )
        if not occupied_xy:
            return xy
        min_dist = min(
            np.linalg.norm(np.asarray(xy, dtype=float) - existing_xy)
            for existing_xy in occupied_xy
        )
        if min_dist >= min_xy_distance:
            return xy
        if min_dist > best_min_dist:
            best_xy = xy
            best_min_dist = min_dist

    # Return the least-bad candidate rather than failing the whole sequence;
    # the planner diagnostics will still reveal if the container is too crowded.
    return best_xy


def placed_objects_in_container(state: dict, container_pos, exclude_obj_id: int = None):
    """Find objects already sitting near the target container placement height."""
    occupied = []
    target_z = container_pos[2] + PLACE_OBJECT_CENTER_Z_OFFSET
    safe_half_x = CONTAINER_INNER_HALF_X - 0.02
    safe_half_y = CONTAINER_INNER_HALF_Y - 0.04

    for key, pos in state.items():
        match = re.fullmatch(r"object(\d+)_pos", key)
        if match is None:
            continue
        obj_id = int(match.group(1))
        if exclude_obj_id is not None and obj_id == exclude_obj_id:
            continue
        rel_x = pos[0] - container_pos[0]
        rel_y = pos[1] - container_pos[1]
        inside_xy = abs(rel_x) <= safe_half_x and abs(rel_y) <= safe_half_y
        near_place_z = abs(pos[2] - target_z) <= 0.04
        if inside_xy and near_place_z:
            occupied.append(pos)
    return occupied


def sample_place_ee_position(obj_pos, vertical_offset: float = 0.01):
    """Sample a near-centered gripper pose for a held object during place."""
    return (
        obj_pos[0] + np.random.uniform(-0.005, 0.005),
        obj_pos[1] + np.random.uniform(-0.005, 0.005),
        obj_pos[2] + vertical_offset,
    )


def object_center_clear_of_container(
    obj_pos,
    container_pos,
    clearance: float = 0.04,
) -> bool:
    """Return True when a table object center is outside the tray footprint."""
    excluded_half_x = (
        CONTAINER_INNER_HALF_X
        + CONTAINER_WALL_HALF_THICKNESS
        + clearance
    )
    excluded_half_y = (
        CONTAINER_INNER_HALF_Y
        + CONTAINER_WALL_HALF_THICKNESS
        + clearance
    )
    dx = abs(obj_pos[0] - container_pos[0])
    dy = abs(obj_pos[1] - container_pos[1])
    return dx > excluded_half_x or dy > excluded_half_y


def sample_sequence_initial_state(
    sampler: PDDLStateSampler,
    initial_config: PDDLState,
    num_objects: int,
    container_names,
    max_attempts: int = 50000,
):
    """
    Sample an initial sequence scene with table objects clear of containers.

    The normal sampler spaces objects from each other, but it does not know
    about trays. Sequence tasks need this extra check because objects should
    begin on the table, not already intersecting the target container.
    """
    for _ in range(max_attempts):
        container_poses = {}
        for container_name in container_names:
            container_id = container_name_to_id(container_name)
            container_poses[container_id] = sample_container_position(sampler)

        state = sampler.sample_state(initial_config, num_objects)
        for container_id, container_pos in container_poses.items():
            state[f"container{container_id}_pos"] = container_pos
            state[f"container{container_id}_quat"] = [1, 0, 0, 0]

        clear = True
        for obj_id in sorted(initial_config.on_table):
            obj_pos = state[f"object{obj_id}_pos"]
            for container_pos in container_poses.values():
                if not object_center_clear_of_container(obj_pos, container_pos):
                    clear = False
                    break
            if not clear:
                break
        if clear:
            return state

    raise RuntimeError(
        "Could not sample a sequence initial state with all on-table objects "
        "clear of the container footprint. Try fewer objects or wider table bounds."
    )


def sample_move_align_pair(
    sampler: PDDLStateSampler,
    initial_config: PDDLState,
    goal_config: PDDLState,
    action,
    container_names,
    num_objects: int,
):
    """
    Sample a move_align descriptor.

    Initial: object is already held from cluttered_pick.
    Goal: held object/EE move above the target container while staying grasped.
    """
    if len(action.args) < 2:
        raise ValueError("move_align expects arguments: (move_align objectN containerM)")

    obj_id = object_name_to_id(action.args[0])
    container_name = action.args[1]
    if container_name not in container_names:
        raise ValueError(
            f"Container {container_name!r} is not declared in the problem file: {container_names}"
        )
    container_id = container_name_to_id(container_name)

    initial_state = sampler.sample_state(initial_config, num_objects)
    container_pos = sample_container_position(sampler)
    container_key = f"container{container_id}_pos"
    initial_state[container_key] = container_pos
    initial_state[f"container{container_id}_quat"] = [1, 0, 0, 0]

    goal_state = sample_goal_state_from_initial(
        sampler,
        initial_state,
        initial_config,
        goal_config,
        num_objects=num_objects,
    )

    goal_x, goal_y = sample_container_interior_object_xy(container_pos)
    goal_object_pos = (
        goal_x,
        goal_y,
        sampler.holding_z_height + np.random.uniform(-sampler.holding_z_jitter, sampler.holding_z_jitter),
    )
    goal_state[f"object{obj_id}_pos"] = goal_object_pos
    goal_state[f"object{obj_id}_quat"] = initial_state[f"object{obj_id}_quat"]
    goal_state["ee_pos"] = sampler._sample_holding_ee_position(goal_object_pos)
    goal_state["gripper_state"] = "closed"
    goal_state[container_key] = container_pos
    goal_state[f"container{container_id}_quat"] = [1, 0, 0, 0]

    metadata = {
        "grounded_action": str(action),
        "target_object": f"object{obj_id}",
        "target_object_id": obj_id,
        "target_container": container_name,
        "target_container_id": container_id,
        "target_policy": "fixed",
    }
    return initial_state, goal_state, metadata, goal_config


def sample_place_pair(
    sampler: PDDLStateSampler,
    initial_config: PDDLState,
    goal_config: PDDLState,
    action,
    container_names,
    num_objects: int,
):
    """
    Sample a place descriptor.

    Initial: object is held and already aligned above a safe point inside the
    container. Goal: object is in the container and the gripper is open.
    """
    if len(action.args) < 2:
        raise ValueError("place expects arguments: (place objectN containerM)")

    obj_id = object_name_to_id(action.args[0])
    container_name = action.args[1]
    if container_name not in container_names:
        raise ValueError(
            f"Container {container_name!r} is not declared in the problem file: {container_names}"
        )
    container_id = container_name_to_id(container_name)
    container_key = f"container{container_id}_pos"

    container_pos = sample_container_position(sampler)
    place_x, place_y = sample_container_interior_object_xy(
        container_pos,
        wall_clearance=PLACE_OBJECT_WALL_CLEARANCE,
    )

    initial_state = sampler.sample_state(initial_config, num_objects)
    held_object_pos = (
        place_x,
        place_y,
        sampler.holding_z_height
        + np.random.uniform(-sampler.holding_z_jitter, sampler.holding_z_jitter),
    )
    initial_state[f"object{obj_id}_pos"] = held_object_pos
    initial_state[f"object{obj_id}_quat"] = initial_state.get(f"object{obj_id}_quat", [1, 0, 0, 0])
    initial_state["ee_pos"] = sample_place_ee_position(held_object_pos)
    initial_state["gripper_state"] = "closed"
    initial_state[container_key] = container_pos
    initial_state[f"container{container_id}_quat"] = [1, 0, 0, 0]

    goal_state = sample_goal_state_from_initial(
        sampler,
        initial_state,
        initial_config,
        goal_config,
        num_objects=num_objects,
    )

    # Place the object's center safely inside the tray, below the rim but above
    # the base, and open the gripper slightly above it.
    goal_object_pos = (
        place_x,
        place_y,
        container_pos[2] + PLACE_OBJECT_CENTER_Z_OFFSET,
    )
    goal_state[f"object{obj_id}_pos"] = goal_object_pos
    goal_state[f"object{obj_id}_quat"] = initial_state[f"object{obj_id}_quat"]
    goal_state["ee_pos"] = sample_place_ee_position(goal_object_pos)
    goal_state["gripper_state"] = "open"
    goal_state[container_key] = container_pos
    goal_state[f"container{container_id}_quat"] = [1, 0, 0, 0]

    metadata = {
        "grounded_action": str(action),
        "target_object": f"object{obj_id}",
        "target_object_id": obj_id,
        "target_container": container_name,
        "target_container_id": container_id,
        "target_policy": "fixed",
        "place_xy": [place_x, place_y],
    }
    return initial_state, goal_state, metadata, goal_config


def sample_place_sequence_pair(
    sampler: PDDLStateSampler,
    initial_config: PDDLState,
    goal_config: PDDLState,
    action,
    container_names,
    num_objects: int,
):
    """
    Sample the full place sequence descriptor.

    Initial: object is held but not necessarily aligned with the container.
    Goal: object is safely in the container and the gripper is open.

    This corresponds to the symbolic sequence:
        (move_align ?o ?c) -> (place ?o ?c)
    """
    if len(action.args) < 2:
        raise ValueError("place_sequence expects arguments: (place_sequence objectN containerM)")

    obj_id = object_name_to_id(action.args[0])
    container_name = action.args[1]
    if container_name not in container_names:
        raise ValueError(
            f"Container {container_name!r} is not declared in the problem file: {container_names}"
        )

    container_id = container_name_to_id(container_name)
    container_key = f"container{container_id}_pos"

    container_pos = sample_container_position(sampler)
    place_x, place_y = sample_container_interior_object_xy(
        container_pos,
        wall_clearance=PLACE_OBJECT_WALL_CLEARANCE,
    )

    initial_state = sampler.sample_state(initial_config, num_objects)
    initial_state[container_key] = container_pos
    initial_state[f"container{container_id}_quat"] = [1, 0, 0, 0]

    goal_state = sample_goal_state_from_initial(
        sampler,
        initial_state,
        initial_config,
        goal_config,
        num_objects=num_objects,
    )

    goal_object_pos = (
        place_x,
        place_y,
        container_pos[2] + PLACE_OBJECT_CENTER_Z_OFFSET,
    )
    goal_state[f"object{obj_id}_pos"] = goal_object_pos
    goal_state[f"object{obj_id}_quat"] = initial_state[f"object{obj_id}_quat"]
    goal_state["ee_pos"] = sample_place_ee_position(goal_object_pos)
    goal_state["gripper_state"] = "open"
    goal_state[container_key] = container_pos
    goal_state[f"container{container_id}_quat"] = [1, 0, 0, 0]

    metadata = {
        "grounded_action": str(action),
        "sequence_actions": [
            f"(move_align object{obj_id} {container_name})",
            f"(place object{obj_id} {container_name})",
        ],
        "target_object": f"object{obj_id}",
        "target_object_id": obj_id,
        "target_container": container_name,
        "target_container_id": container_id,
        "target_policy": "fixed",
        "place_xy": [place_x, place_y],
    }
    return initial_state, goal_state, metadata, goal_config


def make_sequence_cluttered_pick_primitive(
    sampler: PDDLStateSampler,
    current_state: dict,
    action_text: str,
    sequence_index: int,
    primitive_index: int,
):
    """Create one chained pick primitive from the current continuous state."""
    action = parse_ground_action(action_text)
    if action.name not in {"pick", "cluttered_pick"} or len(action.args) < 1:
        raise ValueError(f"Expected '(pick objectN)', got {action_text!r}")

    obj_id = object_name_to_id(action.args[0])
    obj_key = f"object{obj_id}_pos"
    quat_key = f"object{obj_id}_quat"
    if obj_key not in current_state:
        raise ValueError(f"{obj_key} is missing from sequence state.")

    initial_state = copy.deepcopy(current_state)
    goal_state = copy.deepcopy(current_state)

    obj_pos = initial_state[obj_key]
    held_object_pos = (
        obj_pos[0],
        obj_pos[1],
        sampler.holding_z_height
        + np.random.uniform(-sampler.holding_z_jitter, sampler.holding_z_jitter),
    )
    goal_state[obj_key] = held_object_pos
    goal_state[quat_key] = initial_state.get(quat_key, [1, 0, 0, 0])
    goal_state["ee_pos"] = sampler._sample_holding_ee_position(held_object_pos)
    goal_state["gripper_state"] = "closed"

    metadata = {
        "grounded_action": str(action),
        "descriptor_type": (
            "sequence_cluttered_pick"
            if action.name == "cluttered_pick"
            else "sequence_pick"
        ),
        "sequence_index": sequence_index,
        "primitive_index": primitive_index,
        "target_object": f"object{obj_id}",
        "target_object_id": obj_id,
        "target_policy": "scripted_sequence",
    }
    return initial_state, goal_state, metadata


def make_sequence_align_primitive(
    sampler: PDDLStateSampler,
    current_state: dict,
    action_text: str,
    sequence_index: int,
    primitive_index: int,
):
    """Create a chained gripper-to-object alignment primitive."""
    action = parse_ground_action(action_text)
    if action.name != "align" or len(action.args) < 1:
        raise ValueError(f"Expected '(align objectN)', got {action_text!r}")

    obj_id = object_name_to_id(action.args[0])
    obj_key = f"object{obj_id}_pos"
    if obj_key not in current_state:
        raise ValueError(f"{obj_key} is missing from sequence state.")

    initial_state = copy.deepcopy(current_state)
    goal_state = copy.deepcopy(current_state)
    goal_state["ee_pos"] = sampler._sample_aligned_ee_position(
        initial_state[obj_key]
    )
    goal_state["gripper_state"] = initial_state.get("gripper_state", "open")

    metadata = {
        "grounded_action": str(action),
        "descriptor_type": "normal_align",
        "sequence_index": sequence_index,
        "primitive_index": primitive_index,
        "target_object": f"object{obj_id}",
        "target_object_id": obj_id,
        "target_policy": "scripted_sequence",
    }
    return initial_state, goal_state, metadata


def make_sequence_place_primitive(
    sampler: PDDLStateSampler,
    current_state: dict,
    action_text: str,
    sequence_index: int,
    primitive_index: int,
):
    """Create one chained place primitive from the current continuous state."""
    action = parse_ground_action(action_text)
    if action.name != "place_sequence" or len(action.args) < 2:
        raise ValueError(f"Expected '(place_sequence objectN containerM)', got {action_text!r}")

    obj_id = object_name_to_id(action.args[0])
    container_name = action.args[1]
    container_id = container_name_to_id(container_name)
    obj_key = f"object{obj_id}_pos"
    quat_key = f"object{obj_id}_quat"
    container_key = f"container{container_id}_pos"
    container_quat_key = f"container{container_id}_quat"
    if obj_key not in current_state:
        raise ValueError(f"{obj_key} is missing from sequence state.")
    if container_key not in current_state:
        raise ValueError(f"{container_key} is missing from sequence state.")

    initial_state = copy.deepcopy(current_state)
    goal_state = copy.deepcopy(current_state)

    container_pos = initial_state[container_key]
    occupied_positions = placed_objects_in_container(
        initial_state,
        container_pos,
        exclude_obj_id=obj_id,
    )
    place_x, place_y = sample_container_interior_object_xy_avoiding(
        container_pos,
        occupied_positions,
    )
    goal_object_pos = (
        place_x,
        place_y,
        container_pos[2] + PLACE_OBJECT_CENTER_Z_OFFSET,
    )
    goal_state[obj_key] = goal_object_pos
    goal_state[quat_key] = initial_state.get(quat_key, [1, 0, 0, 0])
    goal_state["ee_pos"] = sample_place_ee_position(goal_object_pos)
    goal_state["gripper_state"] = "open"
    goal_state[container_key] = container_pos
    goal_state[container_quat_key] = initial_state.get(container_quat_key, [1, 0, 0, 0])

    metadata = {
        "grounded_action": str(action),
        "descriptor_type": "sequence_place",
        "sequence_index": sequence_index,
        "primitive_index": primitive_index,
        "target_object": f"object{obj_id}",
        "target_object_id": obj_id,
        "target_container": container_name,
        "target_container_id": container_id,
        "target_policy": "scripted_sequence",
        "place_xy": [place_x, place_y],
    }
    return initial_state, goal_state, metadata


def make_sequence_move_align_primitive(
    sampler: PDDLStateSampler,
    current_state: dict,
    action_text: str,
    sequence_index: int,
    primitive_index: int,
):
    """Move an already-held object above a safe point in the container."""
    action = parse_ground_action(action_text)
    if action.name != "move_align" or len(action.args) < 2:
        raise ValueError(f"Expected '(move_align objectN containerM)', got {action_text!r}")

    obj_id = object_name_to_id(action.args[0])
    container_name = action.args[1]
    container_id = container_name_to_id(container_name)
    obj_key = f"object{obj_id}_pos"
    container_key = f"container{container_id}_pos"
    if obj_key not in current_state or container_key not in current_state:
        raise ValueError(f"Sequence state is missing {obj_key} or {container_key}.")

    initial_state = copy.deepcopy(current_state)
    goal_state = copy.deepcopy(current_state)
    container_pos = initial_state[container_key]
    occupied_positions = placed_objects_in_container(
        initial_state,
        container_pos,
        exclude_obj_id=obj_id,
    )
    goal_x, goal_y = sample_container_interior_object_xy_avoiding(
        container_pos,
        occupied_positions,
    )
    goal_object_pos = (
        goal_x,
        goal_y,
        sampler.holding_z_height
        + np.random.uniform(-sampler.holding_z_jitter, sampler.holding_z_jitter),
    )
    goal_state[obj_key] = goal_object_pos
    goal_state[f"object{obj_id}_quat"] = initial_state.get(
        f"object{obj_id}_quat", [1, 0, 0, 0]
    )
    goal_state["ee_pos"] = sampler._sample_holding_ee_position(goal_object_pos)
    goal_state["gripper_state"] = "closed"

    metadata = {
        "grounded_action": str(action),
        "descriptor_type": "sequence_move_align",
        "sequence_index": sequence_index,
        "primitive_index": primitive_index,
        "target_object": f"object{obj_id}",
        "target_object_id": obj_id,
        "target_container": container_name,
        "target_container_id": container_id,
        "target_policy": "scripted_sequence",
    }
    return initial_state, goal_state, metadata


def make_sequence_release_primitive(
    sampler: PDDLStateSampler,
    current_state: dict,
    action_text: str,
    sequence_index: int,
    primitive_index: int,
):
    """Lower an aligned held object into its container and open the gripper."""
    action = parse_ground_action(action_text)
    if action.name != "place" or len(action.args) < 2:
        raise ValueError(f"Expected '(place objectN containerM)', got {action_text!r}")

    obj_id = object_name_to_id(action.args[0])
    container_name = action.args[1]
    container_id = container_name_to_id(container_name)
    obj_key = f"object{obj_id}_pos"
    container_key = f"container{container_id}_pos"
    if obj_key not in current_state or container_key not in current_state:
        raise ValueError(f"Sequence state is missing {obj_key} or {container_key}.")

    initial_state = copy.deepcopy(current_state)
    goal_state = copy.deepcopy(current_state)
    container_pos = initial_state[container_key]
    current_object_pos = initial_state[obj_key]
    goal_object_pos = (
        current_object_pos[0],
        current_object_pos[1],
        container_pos[2] + PLACE_OBJECT_CENTER_Z_OFFSET,
    )
    goal_state[obj_key] = goal_object_pos
    goal_state[f"object{obj_id}_quat"] = initial_state.get(
        f"object{obj_id}_quat", [1, 0, 0, 0]
    )
    goal_state["ee_pos"] = sample_place_ee_position(goal_object_pos)
    goal_state["gripper_state"] = "open"

    metadata = {
        "grounded_action": str(action),
        "descriptor_type": "sequence_place",
        "sequence_index": sequence_index,
        "primitive_index": primitive_index,
        "target_object": f"object{obj_id}",
        "target_object_id": obj_id,
        "target_container": container_name,
        "target_container_id": container_id,
        "target_policy": "scripted_sequence",
    }
    return initial_state, goal_state, metadata


def build_pick_place_sequence_samples(
    sequence_actions,
    num_sequences: int,
    problem_file: str,
    domain_file: str = None,
    num_objects: int = None,
    primitive_steps: int = 75,
    primitive_action_steps: dict = None,
):
    """
    Sample chained continuous states for scripted pick -> place sequences.

    Unlike the normal one-action sampler, this samples one full scene and then
    mutates the continuous state after each primitive so boundaries stitch:
    primitive[i].goal_state is exactly primitive[i+1].initial_state.
    """
    if num_sequences <= 0:
        raise ValueError("num_sequences must be positive.")
    if not sequence_actions:
        raise ValueError("sequence_actions must not be empty.")

    problem_path = Path(problem_file)
    if not problem_path.is_absolute():
        problem_path = repo_root / problem_path
    if not problem_path.exists():
        raise FileNotFoundError(f"Problem file not found: {problem_path}")

    if domain_file is None:
        domain_path = repo_root / "pddl_file" / "sequence_pick_place_domain.pddl"
    else:
        domain_path = Path(domain_file)
        if not domain_path.is_absolute():
            domain_path = repo_root / domain_path
    if not domain_path.exists():
        raise FileNotFoundError(f"Domain file not found: {domain_path}")

    manager = PDDLStateManager(
        table_x_min=TABLE_OBJECT_X_MIN,
        table_x_max=TABLE_OBJECT_X_MAX,
        table_y_min=TABLE_OBJECT_Y_MIN,
        table_y_max=TABLE_OBJECT_Y_MAX,
        table_z_min=0.72,
        table_z_threshold=0.73,
        align_distance_threshold=0.05,
    )
    bridge = PDDLSymbolicActionBridge.from_domain_file(manager, domain_path)
    object_names, container_names, initial_config = load_problem_initial_state(problem_path, bridge)
    inferred_problem_objects = (
        max((object_name_to_id(name) for name in object_names), default=-1) + 1
    )
    resolved_num_objects = num_objects or max(inferred_problem_objects, 1)

    table_bounds = {
        "table_x_min": manager.table_x_min,
        "table_x_max": manager.table_x_max,
        "table_y_min": manager.table_y_min,
        "table_y_max": manager.table_y_max,
        "table_z_threshold": manager.table_z_threshold,
        "align_distance_threshold": manager.align_distance_threshold,
        "object_half_height": 0.04,
        "on_table_z_jitter": 0.0,
        "min_object_xy_distance": 0.16,
        "holding_z_height": 0.9,
        "holding_z_jitter": 0.01,
    }
    sampler = PDDLStateSampler(**table_bounds)
    action_steps = dict(primitive_action_steps or {})

    sequences = []
    for seq_idx in range(num_sequences):
        current_state = sample_sequence_initial_state(
            sampler,
            initial_config,
            resolved_num_objects,
            container_names,
        )

        primitive_samples = []
        for primitive_idx, action_text in enumerate(sequence_actions):
            action_name = parse_ground_action(action_text).name
            if action_name == "align":
                initial_state, goal_state, metadata = make_sequence_align_primitive(
                    sampler,
                    current_state,
                    action_text,
                    seq_idx,
                    primitive_idx,
                )
            elif action_name in {"pick", "cluttered_pick"}:
                initial_state, goal_state, metadata = make_sequence_cluttered_pick_primitive(
                    sampler,
                    current_state,
                    action_text,
                    seq_idx,
                    primitive_idx,
                )
            elif action_name == "move_align":
                initial_state, goal_state, metadata = make_sequence_move_align_primitive(
                    sampler,
                    current_state,
                    action_text,
                    seq_idx,
                    primitive_idx,
                )
            elif action_name == "place":
                initial_state, goal_state, metadata = make_sequence_release_primitive(
                    sampler,
                    current_state,
                    action_text,
                    seq_idx,
                    primitive_idx,
                )
            elif action_name == "place_sequence":
                initial_state, goal_state, metadata = make_sequence_place_primitive(
                    sampler,
                    current_state,
                    action_text,
                    seq_idx,
                    primitive_idx,
                )
            else:
                raise ValueError(
                    "Sequence sampling currently supports align, pick, move_align, "
                    f"place, and place_sequence primitives, got {action_text!r}."
                )

            primitive_samples.append({
                "primitive_index": primitive_idx,
                "action": action_name,
                "action_text": action_text,
                "num_steps": int(action_steps.get(action_name, primitive_steps)),
                "initial_state": initial_state,
                "goal_state": goal_state,
                **metadata,
            })
            current_state = copy.deepcopy(goal_state)

        sequences.append({
            "sequence_index": seq_idx,
            "num_primitives": len(primitive_samples),
            "num_steps": sum(sample["num_steps"] for sample in primitive_samples),
            "primitive_samples": primitive_samples,
        })

    return make_json_serializable({
        "mode": "sequence_pick_place",
        "problem_file": str(problem_path),
        "domain_file": str(domain_path),
        "num_sequences": num_sequences,
        "num_objects": resolved_num_objects,
        "primitive_steps": primitive_steps,
        "primitive_action_steps": action_steps,
        "sequence_actions": sequence_actions,
        "sequences": sequences,
    })


def sequence_boundaries_match(sequence_record: dict) -> bool:
    """Return True when every primitive goal exactly equals the next initial."""
    primitives = sequence_record.get("primitive_samples", [])
    return all(
        primitives[i]["goal_state"] == primitives[i + 1]["initial_state"]
        for i in range(len(primitives) - 1)
    )


def unpack_sample_pair(pair, default_goal_config):
    """Support plain pairs and metadata-rich records while keeping old code simple."""
    if len(pair) == 4:
        initial_state, goal_state, metadata, sample_goal_config = pair
    elif len(pair) == 3:
        initial_state, goal_state, metadata = pair
        sample_goal_config = default_goal_config
    else:
        initial_state, goal_state = pair
        metadata = {}
        sample_goal_config = default_goal_config
    return initial_state, goal_state, metadata, sample_goal_config


def make_align_z_descent_pair(initial_state, goal_state, metadata=None):
    """
    Convert a normal align descriptor into a focused z-descent descriptor.

    The object pose, goal pose, and initial gripper height stay from the normal
    sampled descriptor. Only the initial gripper x/y are replaced with the goal
    x/y, so this sample starts horizontally solved and still needs to descend.
    """
    focused_initial = dict(initial_state)
    normal_initial_ee_pos = tuple(initial_state["ee_pos"])
    goal_ee_pos = tuple(goal_state["ee_pos"])
    focused_initial["ee_pos"] = (
        goal_ee_pos[0],
        goal_ee_pos[1],
        normal_initial_ee_pos[2],
    )
    focused_initial["gripper_state"] = initial_state.get("gripper_state", "open")

    focused_metadata = dict(metadata or {})
    focused_metadata.update({
        "descriptor_type": "align_z_descent",
        "focused_sample_mode": "align_z_descent",
        "normal_initial_ee_pos": normal_initial_ee_pos,
    })
    return focused_initial, goal_state, focused_metadata


def make_align_xy_pair(initial_state, goal_state, metadata=None):
    """
    Convert a normal align descriptor into an x/y-only align primitive.

    The goal gripper x/y come from the full align goal, but the goal height
    stays at the sampled initial hover height. This creates a primitive that
    teaches horizontal alignment without also teaching the z descent.
    """
    xy_goal_state = dict(goal_state)
    normal_initial_ee_pos = tuple(initial_state["ee_pos"])
    full_goal_ee_pos = tuple(goal_state["ee_pos"])
    xy_goal_state["ee_pos"] = (
        full_goal_ee_pos[0],
        full_goal_ee_pos[1],
        normal_initial_ee_pos[2],
    )
    xy_goal_state["gripper_state"] = goal_state.get("gripper_state", "open")

    xy_metadata = dict(metadata or {})
    xy_metadata.update({
        "descriptor_type": "align_xy",
        "focused_sample_mode": "align_xy",
        "full_align_goal_ee_pos": full_goal_ee_pos,
    })
    return initial_state, xy_goal_state, xy_metadata


def choose_focused_sample_indices(num_samples: int, fraction: float):
    """Choose exactly round(num_samples * fraction) indices for focused samples."""
    if fraction <= 0.0:
        return set()
    num_focused = int(round(num_samples * fraction))
    num_focused = max(0, min(num_samples, num_focused))
    if num_focused == 0:
        return set()
    return set(np.random.choice(num_samples, size=num_focused, replace=False).tolist())


def parse_descriptor_mix_specs(specs):
    """Parse descriptor mix specs like align_xy=0.5."""
    mix = {}
    for spec in specs or []:
        if "=" not in spec:
            raise ValueError(f"Invalid --descriptor-mix {spec!r}; expected name=fraction.")
        name, value = spec.split("=", 1)
        name = name.strip()
        if not name:
            raise ValueError(f"Invalid --descriptor-mix {spec!r}; empty descriptor name.")
        try:
            fraction = float(value)
        except ValueError as exc:
            raise ValueError(f"Invalid --descriptor-mix {spec!r}; fraction must be a number.") from exc
        if fraction < 0.0:
            raise ValueError(f"Invalid --descriptor-mix {spec!r}; fraction must be non-negative.")
        mix[name] = fraction
    total = sum(mix.values())
    if mix and total <= 0.0:
        raise ValueError("--descriptor-mix fractions must sum to a positive value.")
    return mix


def build_descriptor_sequence(num_samples: int, descriptor_mix: dict):
    """Build an exact-length randomized descriptor list from fractional weights."""
    if not descriptor_mix:
        return None

    names = list(descriptor_mix)
    weights = np.asarray([descriptor_mix[name] for name in names], dtype=float)
    weights = weights / weights.sum()
    raw_counts = weights * num_samples
    counts = np.floor(raw_counts).astype(int)
    remainder = num_samples - int(counts.sum())
    if remainder > 0:
        fractional_order = np.argsort(raw_counts - counts)[::-1]
        for idx in fractional_order[:remainder]:
            counts[idx] += 1

    descriptors = []
    for name, count in zip(names, counts):
        descriptors.extend([name] * int(count))
    np.random.shuffle(descriptors)
    return descriptors


def print_continuous_state(state_dict: dict, label: str, indent: int = 2):
    """Pretty print a continuous state."""
    prefix = " " * indent
    print(f"{prefix}{label}:")
    
    # Group by type
    object_poses = {}  # object{i}_pos and object{i}_quat
    container_poses = {}
    ee_pose = {}
    other = {}
    
    for key, value in state_dict.items():
        if key.startswith('object') and '_pos' in key:
            obj_id = key.split('_')[0]
            if obj_id not in object_poses:
                object_poses[obj_id] = {}
            object_poses[obj_id]['pos'] = value
        elif key.startswith('object') and '_quat' in key:
            obj_id = key.split('_')[0]
            if obj_id not in object_poses:
                object_poses[obj_id] = {}
            object_poses[obj_id]['quat'] = value
        elif key.startswith('container') and '_pos' in key:
            container_id = key.split('_')[0]
            if container_id not in container_poses:
                container_poses[container_id] = {}
            container_poses[container_id]['pos'] = value
        elif key.startswith('container') and '_quat' in key:
            container_id = key.split('_')[0]
            if container_id not in container_poses:
                container_poses[container_id] = {}
            container_poses[container_id]['quat'] = value
        elif key == 'ee_pos':
            ee_pose['pos'] = value
        else:
            other[key] = value
    
    # Print object poses
    for obj_key in sorted(object_poses.keys()):
        pose = object_poses[obj_key]
        if 'pos' in pose:
            x, y, z = pose['pos']
            quat = pose.get('quat', [1, 0, 0, 0])
            print(f"{prefix}  {obj_key}_pos: (x={x:+.3f}, y={y:+.3f}, z={z:+.3f})")
            print(f"{prefix}  {obj_key}_quat: {quat}")

    for container_key in sorted(container_poses.keys()):
        pose = container_poses[container_key]
        if 'pos' in pose:
            x, y, z = pose['pos']
            quat = pose.get('quat', [1, 0, 0, 0])
            print(f"{prefix}  {container_key}_pos: (x={x:+.3f}, y={y:+.3f}, z={z:+.3f})")
            print(f"{prefix}  {container_key}_quat: {quat}")
    
    # Print EE pose
    if ee_pose:
        if 'pos' in ee_pose:
            x, y, z = ee_pose['pos']
            print(f"{prefix}  ee_pos: (x={x:+.3f}, y={y:+.3f}, z={z:+.3f})")
    
    # Print other state
    for key in sorted(other.keys()):
        print(f"{prefix}  {key}: {other[key]}")


def save_sampled_pairs(
    sampled_pairs,
    action_name: str,
    num_samples: int,
    num_objects: int,
    output_dir: Path = None,
):
    """
    Save sampled state pairs to JSON file for later use/reference.
    
    Args:
        sampled_pairs: List of (initial_state, goal_state) tuples
        action_name: Name of the action (e.g., "align")
        num_samples: Number of samples
        output_dir: Output directory (default: visualizations/)
    """
    if output_dir is None:
        output_dir = repo_root / "json_samples"
    
    output_dir.mkdir(exist_ok=True)
    
    # Convert to JSON-serializable format
    descriptor_counts = {}
    for pair in sampled_pairs:
        _, _, metadata, _ = unpack_sample_pair(pair, default_goal_config=None)
        descriptor_type = metadata.get("descriptor_type", "unknown")
        descriptor_counts[descriptor_type] = descriptor_counts.get(descriptor_type, 0) + 1

    data = {
        "action": action_name,
        "num_samples": num_samples,
        "num_objects": num_objects,
        "descriptor_counts": descriptor_counts,
        "samples": []
    }
    
    for i, pair in enumerate(sampled_pairs):
        initial_state, goal_state, metadata, _ = unpack_sample_pair(pair, default_goal_config=None)
        # Convert numpy arrays and other types to JSON-serializable formats
        def make_serializable(val):
            if isinstance(val, np.ndarray):
                return [make_serializable(v) for v in val.tolist()]
            elif isinstance(val, np.generic):
                return val.item()
            elif isinstance(val, (list, tuple)):
                return [make_serializable(v) for v in val]
            elif isinstance(val, dict):
                return {k: make_serializable(v) for k, v in val.items()}
            elif isinstance(val, set):
                return list(val)
            return val
        
        sample_data = {
            "initial_state": make_serializable(initial_state),
            "goal_state": make_serializable(goal_state)
        }
        sample_data.update(make_serializable(metadata))
        data["samples"].append(sample_data)
    
    output_file = output_dir / f"sampled_states_{action_name}_{num_samples}samples.json"
    with open(output_file, 'w') as f:
        json.dump(data, f, indent=2)
    
    print(f"✓ Saved sampled pairs to {output_file}")
    return output_file


def main(
    num_samples: int = 1,
    symbolic_action_text: str = "(align object0)",
    problem_file: str = None,
    domain_file: str = None,
    num_objects: int = None,
    target_policy: str = "fixed",
    focused_sample_mode: str = "none",
    focused_sample_fraction: float = 0.0,
    descriptor_mix: dict = None,
    paired_align_xy_z: bool = False,
    align_goal_z_jitter: float = ALIGNMENT_Z_TOLERANCE,
):
    """
    Main training pipeline: extract configs + sample continuous state pairs.
    
    Args:
        num_samples: Number of state pairs to sample (default: 1)
        symbolic_action_text: Symbolic action string (e.g., "(align object0)")
    
    Returns:
        Tuple of (initial_config, goal_config, sampled_pairs)
    """
    print("=" * 70)
    print(f"Training Data Generation Pipeline (N={num_samples} pair{'s' if num_samples != 1 else ''})")
    print("=" * 70)

    action = parse_ground_action(symbolic_action_text)
    if not 0.0 <= focused_sample_fraction <= 1.0:
        raise ValueError("--focused-sample-fraction must be in [0, 1].")
    if focused_sample_mode != "none" and focused_sample_fraction <= 0.0:
        print(
            "Focused sample mode was requested with zero fraction; "
            "falling back to normal sampling."
        )
        focused_sample_mode = "none"
    if focused_sample_mode == "align_z_descent" and action.name != "align":
        raise ValueError("--focused-sample-mode align_z_descent is only valid for align actions.")
    if paired_align_xy_z:
        if action.name != "align":
            raise ValueError("--paired-align-xy-z is only valid for align actions.")
        if num_samples % 2 != 0:
            raise ValueError("--paired-align-xy-z requires an even --num-samples.")
        if descriptor_mix:
            raise ValueError("--paired-align-xy-z cannot be combined with --descriptor-mix.")
        if focused_sample_mode != "none":
            raise ValueError("--paired-align-xy-z cannot be combined with --focused-sample-mode.")
    
    # =========================================================================
    # Step 1: Setup
    # =========================================================================
    print(f"\n[Step 1] Setup PDDL framework")
    print("─" * 70)
    
    if domain_file is None:
        default_domain_name = (
            "place_domain.pddl"
            if action.name in {"move_align", "place", "place_sequence"}
            else "pick_domain.pddl"
        )
        domain_path = repo_root / "pddl_file" / default_domain_name
    else:
        domain_path = Path(domain_file)
        if not domain_path.is_absolute():
            domain_path = repo_root / domain_path

    if not domain_path.exists():
        print(f"ERROR: Domain file not found: {domain_path}")
        return None
    
    manager = PDDLStateManager(
        table_x_min=TABLE_OBJECT_X_MIN, table_x_max=TABLE_OBJECT_X_MAX,
        table_y_min=TABLE_OBJECT_Y_MIN, table_y_max=TABLE_OBJECT_Y_MAX,
        table_z_min=0.72, table_z_threshold=0.73,
        align_distance_threshold=0.05
    )
    
    bridge = PDDLSymbolicActionBridge.from_domain_file(manager, domain_path)
    
    print(f"Domain file: {domain_path}")
    print(f"Available actions: {sorted(bridge.action_schemas.keys())}")
    
    # =========================================================================
    # Step 2: Extract symbolic action
    # =========================================================================
    print(f"\n[Step 2] Extract symbolic action and configurations")

    print("─" * 70)
    
    auto_target = is_auto_target_action(action)
    print(f"Action: {action}")
    if auto_target:
        print(f"Automatic target selection: {target_policy}")

    if problem_file is not None:
        problem_path = Path(problem_file)
        if not problem_path.is_absolute():
            problem_path = repo_root / problem_path
        if not problem_path.exists():
            print(f"ERROR: Problem file not found: {problem_path}")
            return None

        object_names, container_names, problem_initial_config = load_problem_initial_state(problem_path, bridge)
        inferred_problem_objects = (
            max((object_name_to_id(name) for name in object_names), default=-1) + 1
        )
        inferred_action_objects = infer_num_objects_from_action(symbolic_action_text)
        resolved_num_objects = num_objects or max(inferred_problem_objects, inferred_action_objects, 1)

        initial_config = problem_initial_config
        if auto_target:
            if target_policy == "fixed":
                print("ERROR: Use --target-policy random or highest-y with an auto target.")
                return None
            goal_config = None
        elif action.name == "place_sequence":
            if len(action.args) < 2:
                print("ERROR: place_sequence expects (place_sequence objectN containerM)")
                return None
            obj_id = object_name_to_id(action.args[0])
            initial_config.holding = {obj_id}
            initial_config.handempty = False
            initial_config.aligned = set()
            initial_config.on_table = set()
            goal_config = PDDLState(
                on_table=set(),
                aligned=set(),
                holding=set(),
                handempty=True,
            )
        else:
            goal_config = ground_goal_config_for_action(bridge, initial_config, action)

        print(f"Problem file: {problem_path}")
        print(f"Problem objects: {object_names}")
        if container_names:
            print(f"Problem containers: {container_names}")
    else:
        container_names = []
        if action.name == "place_sequence":
            print("ERROR: place_sequence needs --problem-file so the target container is known.")
            return None
        if auto_target:
            print("ERROR: Automatic target selection needs --problem-file so candidate objects are known.")
            return None

        resolved_num_objects = num_objects or infer_num_objects_from_action(symbolic_action_text)

        try:
            report = bridge.execute_action(
                action=action,
                env=None,
                execute_callback=lambda *args, **kwargs: None,
                num_objects=resolved_num_objects,
                verify_goal=False,
            )
        except RuntimeError as exc:
            print(f"Action processing failed: {exc}")
            return

        initial_config = report.initial_state_spec
        goal_config = report.goal_state_spec

    print(f"Number of objects sampled: {resolved_num_objects}")
    
    print(f"\nSymbolic Initial Config (Preconditions):")
    print(f"  on_table:  {initial_config.on_table}")
    print(f"  aligned:   {initial_config.aligned}")
    print(f"  holding:   {initial_config.holding}")
    print(f"  handempty: {initial_config.handempty}")
    
    print(f"\nSymbolic Goal Config (Effects):")
    if goal_config is None:
        print(f"  chosen per sample by target policy: {target_policy}")
    else:
        print(f"  on_table:  {goal_config.on_table}")
        print(f"  aligned:   {goal_config.aligned}")
        print(f"  holding:   {goal_config.holding}")
        print(f"  handempty: {goal_config.handempty}")
    
    # =========================================================================
    # Step 3: Sample continuous state pairs
    # =========================================================================
    print(f"\n[Step 3] Sample {num_samples} pair{'s' if num_samples != 1 else ''}")
    print("─" * 70)
    
    table_bounds = {
        'table_x_min': manager.table_x_min,
        'table_x_max': manager.table_x_max,
        'table_y_min': manager.table_y_min,
        'table_y_max': manager.table_y_max,
        'table_z_threshold': manager.table_z_threshold,
        'align_distance_threshold': manager.align_distance_threshold,
        'object_half_height': 0.04,
        'on_table_z_jitter': 0.0,
        'min_object_xy_distance': 0.12,
        'holding_z_height': 0.9,
        'holding_z_jitter': 0.01,
        'aligned_goal_z_jitter': align_goal_z_jitter,
    }
    
    sampled_pairs = []
    sampler = PDDLStateSampler(**table_bounds)
    descriptor_sequence = build_descriptor_sequence(num_samples, descriptor_mix or {})
    focused_indices = choose_focused_sample_indices(num_samples, focused_sample_fraction)
    sample_iterations = num_samples // 2 if paired_align_xy_z else num_samples
    if paired_align_xy_z:
        print(
            "Paired align x/y + z-descent mode: "
            f"{sample_iterations} base samples -> {num_samples} descriptors"
        )
    if descriptor_sequence is not None:
        descriptor_counts = {}
        for descriptor_type in descriptor_sequence:
            descriptor_counts[descriptor_type] = descriptor_counts.get(descriptor_type, 0) + 1
        print(f"Descriptor mix: {descriptor_counts}")
    if focused_sample_mode != "none":
        print(
            f"Focused sample mode: {focused_sample_mode} "
            f"({len(focused_indices)}/{num_samples} samples)"
        )
    for i in range(sample_iterations):
        print(f"\n  Sampling pair {i+1}/{sample_iterations}...")
        if action.name == "move_align":
            initial_state, goal_state, metadata, sample_goal_config = sample_move_align_pair(
                sampler,
                initial_config,
                goal_config,
                action,
                container_names,
                resolved_num_objects,
            )
            print(
                f"    move_align target: {metadata['target_object']} -> "
                f"{metadata['target_container']}"
            )
            sampled_pairs.append((initial_state, goal_state, metadata, sample_goal_config))
        elif action.name == "place":
            initial_state, goal_state, metadata, sample_goal_config = sample_place_pair(
                sampler,
                initial_config,
                goal_config,
                action,
                container_names,
                resolved_num_objects,
            )
            print(
                f"    place target: {metadata['target_object']} -> "
                f"{metadata['target_container']}"
            )
            sampled_pairs.append((initial_state, goal_state, metadata, sample_goal_config))
        elif action.name == "place_sequence":
            initial_state, goal_state, metadata, sample_goal_config = sample_place_sequence_pair(
                sampler,
                initial_config,
                goal_config,
                action,
                container_names,
                resolved_num_objects,
            )
            print(
                f"    place_sequence target: {metadata['target_object']} -> "
                f"{metadata['target_container']}"
            )
            sampled_pairs.append((initial_state, goal_state, metadata, sample_goal_config))
        elif auto_target:
            initial_state = sampler.sample_state(initial_config, resolved_num_objects)
            target_obj_id = choose_target_object(
                initial_state,
                initial_config.on_table,
                target_policy,
            )
            grounded_action = replace_auto_target(action, target_obj_id)
            sample_goal_config = ground_goal_config_for_action(
                bridge,
                initial_config,
                grounded_action,
            )
            goal_state = sample_goal_state_from_initial(
                sampler,
                initial_state,
                initial_config,
                sample_goal_config,
                num_objects=resolved_num_objects,
            )
            target_pos = initial_state[f"object{target_obj_id}_pos"]
            metadata = {
                "grounded_action": str(grounded_action),
                "target_object": f"object{target_obj_id}",
                "target_object_id": target_obj_id,
                "target_policy": target_policy,
                "target_initial_y": target_pos[1],
            }
            print(
                f"    selected target: object{target_obj_id} "
                f"(policy={target_policy}, y={target_pos[1]:+.3f})"
            )
            sampled_pairs.append((initial_state, goal_state, metadata, sample_goal_config))
        else:
            initial_state, goal_state = sample_state_pair(
                initial_config, goal_config, table_bounds, num_objects=resolved_num_objects
            )
            metadata = {
                "grounded_action": str(action),
                "target_policy": target_policy,
                "descriptor_type": "normal_align" if action.name == "align" else "normal",
            }
            if action.args and action.args[0].lower().startswith("object"):
                target_obj_id = object_name_to_id(action.args[0])
                metadata["target_object"] = f"object{target_obj_id}"
                metadata["target_object_id"] = target_obj_id
            if paired_align_xy_z:
                xy_initial, xy_goal, xy_metadata = make_align_xy_pair(
                    initial_state,
                    goal_state,
                    metadata,
                )
                z_initial, z_goal, z_metadata = make_align_z_descent_pair(
                    initial_state,
                    goal_state,
                    metadata,
                )
                z_metadata["paired_with_descriptor"] = "align_xy"
                xy_metadata["paired_with_descriptor"] = "align_z_descent"
                paired_id = f"align_xy_z_{i}"
                xy_metadata["paired_descriptor_id"] = paired_id
                z_metadata["paired_descriptor_id"] = paired_id
                sampled_pairs.append((xy_initial, xy_goal, xy_metadata, goal_config))
                sampled_pairs.append((z_initial, z_goal, z_metadata, goal_config))
                continue
            requested_descriptor = (
                descriptor_sequence[i]
                if descriptor_sequence is not None
                else (
                    focused_sample_mode
                    if focused_sample_mode != "none" and i in focused_indices
                    else metadata["descriptor_type"]
                )
            )
            if requested_descriptor == "align_z_descent":
                initial_state, goal_state, metadata = make_align_z_descent_pair(
                    initial_state,
                    goal_state,
                    metadata,
                )
            elif requested_descriptor == "align_xy":
                initial_state, goal_state, metadata = make_align_xy_pair(
                    initial_state,
                    goal_state,
                    metadata,
                )
            elif requested_descriptor != metadata["descriptor_type"]:
                raise ValueError(f"Unsupported descriptor type: {requested_descriptor!r}")
            sampled_pairs.append((initial_state, goal_state, metadata, goal_config))
    
    # =========================================================================
    # Step 4: Display results
    # =========================================================================
    print(f"\n[Step 4] Sampled Continuous States")
    print("─" * 70)
    
    for i, pair in enumerate(sampled_pairs):
        initial_state, goal_state, metadata, _ = unpack_sample_pair(pair, goal_config)
        print(f"\n  ──── Pair {i+1}/{num_samples} ────")
        if metadata:
            print(f"    Grounded action: {metadata['grounded_action']}")
            print(f"    Target policy: {metadata['target_policy']}")
        print_continuous_state(initial_state, "Initial:", indent=4)
        print_continuous_state(goal_state, "Goal:", indent=4)
    
    # =========================================================================
    # Step 5: Verify constraints
    # =========================================================================
    print(f"\n[Step 5] Verify Constraints")
    print("─" * 70)
    
    print(f"Table Bounds:")
    print(f"  X: [{manager.table_x_min}, {manager.table_x_max}]")
    print(f"  Y: [{manager.table_y_min}, {manager.table_y_max}]")
    print(f"  Z threshold: {manager.table_z_threshold}")
    print(
        "  Alignment rule: "
        f"|dx| <= {ALIGNMENT_X_TOLERANCE}, "
        f"0 < dy <= {ALIGNMENT_FRONT_MARGIN}, "
        f"|dz - {ALIGNMENT_Z_OFFSET}| <= {ALIGNMENT_Z_TOLERANCE}"
    )
    
    all_valid = True
    for i, pair in enumerate(sampled_pairs):
        initial_state, goal_state, metadata, sample_goal_config = unpack_sample_pair(pair, goal_config)
        print(f"\n  Pair {i+1}/{num_samples}:")
        if metadata:
            print(f"    Target: {metadata['target_object']} via {metadata['target_policy']}")
        
        # Check initial config constraints
        for obj_id in sorted(initial_config.on_table):
            obj_key = f"object{obj_id}_pos"
            x, y, z = initial_state[obj_key]
            # Use check_on_table from pddl_predicates.py
            on_table = check_on_table(
                x, y, z,
                manager.table_x_min, manager.table_x_max,
                manager.table_y_min, manager.table_y_max,
                manager.table_z_threshold
            )
            status = "✓" if on_table else "✗"
            print(f"    {status} Initial on_table object{obj_id}: ({x:.3f}, {y:.3f}, {z:.3f})")
            all_valid = all_valid and on_table
        
        # Check goal config constraints
        for obj_id in sorted(sample_goal_config.on_table):
            obj_key = f"object{obj_id}_pos"
            x, y, z = goal_state[obj_key]
            # Use check_on_table from pddl_predicates.py
            on_table = check_on_table(
                x, y, z,
                manager.table_x_min, manager.table_x_max,
                manager.table_y_min, manager.table_y_max,
                manager.table_z_threshold
            )
            status = "✓" if on_table else "✗"
            print(f"    {status} Goal on_table object{obj_id}: ({x:.3f}, {y:.3f}, {z:.3f})")
            all_valid = all_valid and on_table
        
        for obj_id in sorted(sample_goal_config.aligned):
            obj_pos = np.array(goal_state[f'object{obj_id}_pos'])
            if metadata.get("target_container"):
                container_pos = np.array(goal_state[f"{metadata['target_container']}_pos"])
                rel_xy = obj_pos[:2] - container_pos[:2]
                safe_half_x = (
                    CONTAINER_INNER_HALF_X
                    - 0.02
                    - CONTAINER_OBJECT_WALL_CLEARANCE
                )
                safe_half_y = (
                    CONTAINER_INNER_HALF_Y
                    - 0.04
                    - CONTAINER_OBJECT_WALL_CLEARANCE
                )
                container_aligned = (
                    abs(rel_xy[0]) <= safe_half_x
                    and abs(rel_xy[1]) <= safe_half_y
                )
                container_status = "✓" if container_aligned else "✗"
                print(
                    f"    {container_status} Goal object-container alignment "
                    f"{metadata['target_object']} -> {metadata['target_container']}: "
                    f"rel_xy=({rel_xy[0]:+.4f}, {rel_xy[1]:+.4f})m, "
                    f"safe_half=({safe_half_x:.4f}, {safe_half_y:.4f})m"
                )
                all_valid = all_valid and container_aligned
            else:
                ee_pos = np.array(goal_state['ee_pos'])
                # Use check_alignment from pddl_predicates.py
                aligned = check_alignment(ee_pos, obj_pos)
                dx = ee_pos[0] - obj_pos[0]
                dy = ee_pos[1] - obj_pos[1]
                dz = ee_pos[2] - obj_pos[2]
                distance = np.sqrt(dx**2 + dy**2)
                status = "✓" if aligned else "✗"
                print(
                    f"    {status} Goal aligned object{obj_id}: "
                    f"dx={dx:+.3f}m, dy={dy:+.3f}m, dz={dz:+.3f}m "
                    f"(dist_xy={distance:.4f}m)"
                )
                all_valid = all_valid and aligned

        for obj_id in sorted(sample_goal_config.holding):
            obj_pos = np.array(goal_state[f'object{obj_id}_pos'])
            ee_pos = np.array(goal_state['ee_pos'])
            dist = np.linalg.norm(ee_pos - obj_pos)
            close_to_ee = dist <= 0.02
            status = "✓" if close_to_ee else "✗"
            print(
                f"    {status} Goal holding descriptor object{obj_id}: "
                f"ee-object distance={dist:.4f}m"
            )
            all_valid = all_valid and close_to_ee

        grounded_action_text = metadata.get("grounded_action", "")
        if (
            grounded_action_text.startswith("(place ")
            or grounded_action_text.startswith("(place_sequence ")
        ):
            obj_key = f"{metadata['target_object']}_pos"
            container_key = f"{metadata['target_container']}_pos"
            obj_pos = np.array(goal_state[obj_key])
            container_pos = np.array(goal_state[container_key])
            rel_xy = obj_pos[:2] - container_pos[:2]
            safe_half_x = (
                CONTAINER_INNER_HALF_X
                - 0.02
                - PLACE_OBJECT_WALL_CLEARANCE
            )
            safe_half_y = (
                CONTAINER_INNER_HALF_Y
                - 0.04
                - PLACE_OBJECT_WALL_CLEARANCE
            )
            inside_xy = (
                abs(rel_xy[0]) <= safe_half_x
                and abs(rel_xy[1]) <= safe_half_y
            )
            inside_z = container_pos[2] < obj_pos[2] < container_pos[2] + 0.08
            placed = inside_xy and inside_z and goal_state.get("gripper_state") == "open"
            status = "✓" if placed else "✗"
            print(
                f"    {status} Goal placed in container "
                f"{metadata['target_object']} -> {metadata['target_container']}: "
                f"rel_xy=({rel_xy[0]:+.4f}, {rel_xy[1]:+.4f})m, "
                f"z={obj_pos[2]:.4f}, gripper={goal_state.get('gripper_state')}"
            )
            all_valid = all_valid and placed
    
    # =========================================================================
    # Step 6: Output for motion planner
    # =========================================================================
    print(f"\n[Step 6] Ready for Motion Planner")
    print("─" * 70)
    print(f"""
Generated {len(sampled_pairs)} pair{'s' if len(sampled_pairs) != 1 else ''}:

Status: {'✓ All constraints satisfied' if all_valid else '✗ Some constraints violated'}
    """)
    
    # =========================================================================
    # Step 7: Save to JSON
    # =========================================================================
    print(f"\n[Step 7] Save to JSON")
    print("─" * 70)
    action_name = parse_ground_action(symbolic_action_text).name
    save_sampled_pairs(sampled_pairs, action_name, len(sampled_pairs), resolved_num_objects)
    
    # Return data for programmatic use
    return (initial_config, goal_config, sampled_pairs)


if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser(description="Sample continuous state pairs from symbolic actions")
    parser.add_argument("--action", type=str, default="(align object0)",
                       help="Symbolic action to process (default: (align object0))")
    parser.add_argument("--num-samples", type=int, default=1,
                       help="Number of initial/goal state pairs to sample (default: 1)")
    parser.add_argument("--problem-file", type=str, default=None,
                       help="Optional PDDL problem file. If provided, uses its :init and objects.")
    parser.add_argument("--domain-file", type=str, default=None,
                       help="Optional PDDL domain file. Defaults to pick_domain, or place_domain for move_align/place.")
    parser.add_argument("--num-objects", type=int, default=None,
                       help="Override number of objects to sample.")
    parser.add_argument("--target-policy", type=str, default="fixed",
                       choices=["fixed", "random", "highest-y"],
                       help="Target selection policy. Use random or highest-y with actions like (cluttered_pick auto).")
    parser.add_argument("--focused-sample-mode", type=str, default="none",
                       choices=["none", "align_z_descent", "align_xy"],
                       help="Optionally replace a fraction of samples with a focused descriptor type.")
    parser.add_argument("--focused-sample-fraction", type=float, default=0.0,
                       help="Fraction of samples to draw from --focused-sample-mode. Example: 0.3 for 30%%.")
    parser.add_argument("--descriptor-mix", action="append", default=[],
                       help="Descriptor mix like align_xy=0.5. Can be passed multiple times and overrides --focused-sample-mode.")
    parser.add_argument("--paired-align-xy-z", action="store_true",
                       help="Emit paired align_xy and align_z_descent descriptors from each base align sample.")
    parser.add_argument(
        "--align-goal-z-jitter",
        type=float,
        default=ALIGNMENT_Z_TOLERANCE,
        help=(
            "Sample aligned goal heights within this distance of the nominal "
            "Z target. Must be no larger than the alignment tolerance."
        ),
    )
    
    args = parser.parse_args()
    
    result = main(
        num_samples=args.num_samples,
        symbolic_action_text=args.action,
        problem_file=args.problem_file,
        domain_file=args.domain_file,
        num_objects=args.num_objects,
        target_policy=args.target_policy,
        focused_sample_mode=args.focused_sample_mode,
        focused_sample_fraction=args.focused_sample_fraction,
        descriptor_mix=parse_descriptor_mix_specs(args.descriptor_mix),
        paired_align_xy_z=args.paired_align_xy_z,
        align_goal_z_jitter=args.align_goal_z_jitter,
    )
