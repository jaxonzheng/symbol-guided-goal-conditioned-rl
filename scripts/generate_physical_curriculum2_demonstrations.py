#!/usr/bin/env python3
"""Physically replay and validate historical Curriculum-2 demonstrations.

The historical planner JSON is read-only input. Each accepted output executes
pick and place continuously through MuJoCo, including contact-based attachment
and a real gripper-triggered release. Outputs are written as individual PKLs so
large JSON/visual datasets never need to be loaded into memory.
"""

import argparse
import contextlib
import json
import os
import pickle
from pathlib import Path

import mujoco
import numpy as np

from baselines.td3_bc.dataset import (
    _primitive_intervals,
    iter_json_trajectories,
    reconstruct_scrl_trajectory,
)
from baselines.td3_bc.state import StretchGeometricStateExtractor
from pddl_scripts.trajectory_json_to_pkl import find_first_pick_aligned_step
from scripts.stretch_env_factory import make_stretch_pick_env


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--source-json", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--problem-file", type=Path, required=True)
    parser.add_argument("--candidate-indices", default="")
    parser.add_argument("--start-index", type=int, default=0)
    parser.add_argument("--stop-index", type=int)
    parser.add_argument("--max-candidates", type=int)
    parser.add_argument("--target-successes", type=int)
    parser.add_argument("--close-action", type=float, default=-0.05)
    parser.add_argument("--open-action", type=float, default=1.0)
    parser.add_argument("--max-close-steps", type=int, default=40)
    parser.add_argument("--max-open-steps", type=int, default=40)
    parser.add_argument("--stage-hold-steps", type=int, default=35)
    return parser.parse_args()


def restore_initial_state(env, qpos):
    qpos = np.asarray(qpos, dtype=np.float64).copy()
    qvel = np.zeros(env.model.nv, dtype=np.float64)
    env._set_object_attachment_active(False)
    env._move_align_object_attached = False
    env._attached_obj_id = None
    env._pick_grasp_gripper_latched = False
    env.set_state(qpos, qvel)
    env.data.time = 0.0
    mujoco.mj_forward(env.model, env.data)
    env._ctrl_target[:] = StretchGeometricStateExtractor.robot_configuration(qpos)
    env.data.ctrl[:] = env._ctrl_target
    env.ee_quat_ref = env._site_quat("ee_site").copy()
    mujoco.mj_forward(env.model, env.data)


def diagnostics(env, info):
    left, right = env._finger_contact_sides(env.target_obj_id)
    attached = bool(
        env._move_align_object_attached
        and env._attached_obj_id == env.target_obj_id
    )
    evaluator = env.curriculum_predicate_evaluator
    return {
        "aligned": bool(info.get("diagnostic_gripper_aligned", False)),
        "left_finger_contact": bool(left),
        "right_finger_contact": bool(right),
        "both_fingers_contact": bool(left and right),
        "attached": attached,
        "holding": bool(evaluator.evaluate_positive("holding", ("object0",))),
        "handempty": bool(evaluator.evaluate_positive("handempty", ())),
        "object0_in_container0": bool(
            evaluator.evaluate_positive("in", ("object0", "container0"))
        ),
        "object1_on_table": bool(
            evaluator.evaluate_positive("on-table", ("object1",))
        ),
        "gripper_open": bool(env._curriculum_gripper_is_open()),
        "pddl_success": bool(info.get("curriculum_goal_success", False)),
    }


def snapshot(env, extractor, info=None):
    return {
        "qpos": env.data.qpos.copy(),
        "qvel": env.data.qvel.copy(),
        "ctrl": env.data.ctrl.copy(),
        "ctrl_target": env._ctrl_target.copy(),
        "geometric_state": extractor.from_env_state(env),
        "diagnostics": diagnostics(env, info or {}),
    }


def execute(env, extractor, action, phase, states, actions, phases, log):
    action = np.asarray(action, dtype=np.float32)
    with open(os.devnull, "w") as devnull, contextlib.redirect_stdout(devnull):
        _, _, _, _, info = env.step(action)
    actions.append(action.copy())
    phases.append(phase)
    state = snapshot(env, extractor, info)
    states.append(state)
    log.append(state["diagnostics"])
    return state["diagnostics"]


def sequence_boundaries(record, actions, env):
    intervals = _primitive_intervals(record)
    if len(intervals) != 2:
        raise ValueError(f"Expected two C2 primitives, found {len(intervals)}")
    pick_start, pick_end, pick_record = intervals[0]
    place_start, place_end, place_record = intervals[1]
    if str(pick_record.get("action", "")).lower() != "cluttered_pick":
        raise ValueError("First C2 primitive is not cluttered_pick")
    if str(place_record.get("action", "")).lower() != "place_sequence":
        raise ValueError("Second C2 primitive is not place_sequence")

    waypoints = [np.asarray(qpos, dtype=np.float64) for qpos in record["waypoints"]]
    close_start = find_first_pick_aligned_step(
        env, waypoints[pick_start:pick_end + 1], record.get("moving_objects", [0])
    )
    if close_start is None:
        raise ValueError("No globally aligned pick waypoint")
    close_start += pick_start

    moving_after_close = np.flatnonzero(
        (np.arange(len(actions)) > close_start)
        & (np.linalg.norm(actions[:, :3], axis=1) > 1e-6)
        & (np.arange(len(actions)) < pick_end)
    )
    if not len(moving_after_close):
        raise ValueError("No post-grasp lift motion")
    lift_start = int(moving_after_close[0])

    place_attachment = place_record.get("attachment_phase") or {}
    local_release = place_attachment.get("release_step")
    if local_release is None:
        raise ValueError("Place primitive has no release step")
    release_start = place_start + int(local_release)
    action_end = len(actions)
    if not (
        pick_start <= close_start < lift_start <= pick_end
        and pick_end == place_start
        and place_start < release_start < action_end <= place_end
    ):
        raise ValueError(
            "Invalid C2 boundaries: "
            f"close={close_start}, lift={lift_start}, pick_end={pick_end}, "
            f"place={place_start}, release={release_start}, actions={action_end}"
        )
    return close_start, lift_start, pick_end, place_start, release_start, action_end


def rollout_candidate(env, extractor, record, source_index, args):
    with open(os.devnull, "w") as devnull, contextlib.redirect_stdout(devnull):
        _, historical_actions = reconstruct_scrl_trajectory(
            record,
            extractor,
            extend_final_hold_to=110,
            curriculum_stage=2,
            scrl_env=env,
        )
    boundaries = sequence_boundaries(record, historical_actions, env)
    close_start, lift_start, pick_end, place_start, release_start, action_end = boundaries
    restore_initial_state(env, record["waypoints"][0])

    states = [snapshot(env, extractor)]
    actions, phases, log = [], [], []

    # Historical C2 supervision closed throughout cluttered_pick. Keep the
    # fingers open until the global alignment predicate first becomes true.
    for action in historical_actions[:close_start]:
        action = np.asarray(action, dtype=np.float32).copy()
        action[3] = 1.0
        execute(env, extractor, action, "pick_approach", states, actions, phases, log)

    close_slots = lift_start - close_start
    close_action = np.asarray([0.0, 0.0, 0.0, args.close_action], dtype=np.float32)
    contact_transition = None
    attachment_transition = None
    for _ in range(min(args.max_close_steps, close_slots)):
        result = execute(
            env, extractor, close_action, "physical_close",
            states, actions, phases, log,
        )
        if result["both_fingers_contact"] and contact_transition is None:
            contact_transition = len(actions)
        if result["attached"]:
            attachment_transition = len(actions)
            break
    if attachment_transition is None:
        return None, {
            "source_index": source_index,
            "reason": "no_contact_attachment_within_pick_slots",
        }

    for _ in range(close_slots - phases.count("physical_close")):
        execute(
            env, extractor, [0.0, 0.0, 0.0, -1.0], "pick_close_dwell",
            states, actions, phases, log,
        )

    for action in historical_actions[lift_start:pick_end]:
        action = np.asarray(action, dtype=np.float32).copy()
        action[3] = -1.0
        result = execute(
            env, extractor, action, "pick_lift", states, actions, phases, log
        )
        if not result["attached"]:
            return None, {"source_index": source_index, "reason": "dropped_during_pick_lift"}

    for _ in range(args.stage_hold_steps):
        result = execute(
            env, extractor, [0.0, 0.0, 0.0, -1.0], "pick_final_hold",
            states, actions, phases, log,
        )
        if not result["attached"]:
            return None, {"source_index": source_index, "reason": "dropped_during_pick_hold"}

    if pick_end != place_start:
        raise AssertionError("Pick/place boundary is not continuous")
    for action in historical_actions[place_start:release_start]:
        action = np.asarray(action, dtype=np.float32).copy()
        action[3] = -1.0
        result = execute(
            env, extractor, action, "place_transport", states, actions, phases, log
        )
        if not result["attached"]:
            return None, {"source_index": source_index, "reason": "dropped_during_transport"}

    pre_release = log[-1]
    status = env._object_container_status(env.target_obj_id, 0)
    if not (status["inside_xy"] and status["placed_height"]):
        return None, {
            "source_index": source_index,
            "reason": "not_place_ready",
            "pre_release": pre_release,
        }

    open_slots = action_end - release_start
    open_action = np.asarray([0.0, 0.0, 0.0, args.open_action], dtype=np.float32)
    release_transition = None
    for _ in range(min(args.max_open_steps, open_slots)):
        result = execute(
            env, extractor, open_action, "physical_release",
            states, actions, phases, log,
        )
        if result["handempty"] and result["gripper_open"]:
            release_transition = len(actions)
            break
    if release_transition is None:
        return None, {
            "source_index": source_index,
            "reason": "no_release_within_place_slots",
        }

    for _ in range(open_slots - phases.count("physical_release")):
        execute(
            env, extractor, [0.0, 0.0, 0.0, 1.0], "release_dwell",
            states, actions, phases, log,
        )
    for _ in range(args.stage_hold_steps):
        execute(
            env, extractor, [0.0, 0.0, 0.0, 1.0], "place_final_hold",
            states, actions, phases, log,
        )

    final = log[-1]
    required = (
        contact_transition is not None
        and attachment_transition is not None
        and release_transition is not None
        and final["handempty"]
        and final["gripper_open"]
        and final["object0_in_container0"]
        and final["object1_on_table"]
        and final["pddl_success"]
    )
    if not required:
        return None, {
            "source_index": source_index,
            "reason": "failed_final_postconditions",
            "final_diagnostics": final,
        }

    expected_transitions = len(historical_actions) + 2 * args.stage_hold_steps
    if len(actions) != expected_transitions:
        raise AssertionError(
            f"Expected {expected_transitions} transitions, generated {len(actions)}"
        )

    payload = {
        "format": "physical_curriculum2_contact_release_v1",
        "source_trajectory_index": source_index,
        "source_waypoint_count": len(record["waypoints"]),
        "historical_scrl_transition_count": len(historical_actions),
        "actions": np.asarray(actions, dtype=np.float32),
        "phases": phases,
        "qpos": np.asarray([state["qpos"] for state in states], dtype=np.float64),
        "qvel": np.asarray([state["qvel"] for state in states], dtype=np.float64),
        "ctrl": np.asarray([state["ctrl"] for state in states], dtype=np.float32),
        "ctrl_target": np.asarray(
            [state["ctrl_target"] for state in states], dtype=np.float32
        ),
        "geometric_states": np.asarray(
            [state["geometric_state"] for state in states], dtype=np.float32
        ),
        "diagnostics": [state["diagnostics"] for state in states],
        "contact_transition": contact_transition,
        "attachment_transition": attachment_transition,
        "release_transition": release_transition,
        "final_pddl_success": final["pddl_success"],
    }
    return payload, {
        "source_index": source_index,
        "reason": "accepted",
        "transitions": len(actions),
        "contact_transition": contact_transition,
        "attachment_transition": attachment_transition,
        "release_transition": release_transition,
        "phase_counts": {phase: phases.count(phase) for phase in sorted(set(phases))},
    }


def json_safe(value):
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    raise TypeError(f"Cannot serialize {type(value).__name__}")


def main():
    args = parse_args()
    if args.output_dir.exists() and any(args.output_dir.iterdir()):
        raise FileExistsError(
            f"Refusing to overwrite non-empty output directory: {args.output_dir}"
        )
    args.output_dir.mkdir(parents=True, exist_ok=True)
    trajectory_dir = args.output_dir / "trajectories"
    trajectory_dir.mkdir()
    requested = {
        int(value) for value in args.candidate_indices.split(",") if value.strip()
    }

    with open(os.devnull, "w") as devnull, contextlib.redirect_stdout(devnull):
        env = make_stretch_pick_env(
            num_objects=2,
            scene_xml="simple_scene_two_objects_container.xml",
            render_mode="rgb_array",
            task_stage="sequence_pick_place",
            curriculum_problem_file=str(args.problem_file),
            target_obj_id=0,
            force_pick_grasp_gripper=False,
            force_place_move_align_gripper=False,
            pick_grasp_reset_to_pregrasp=False,
            pick_grasp_attach_mode="contact",
            terminate_on_curriculum_success=False,
        )
    extractor = StretchGeometricStateExtractor.from_env(env, object_ids=(0, 1))
    reports = []
    accepted = 0
    examined = 0
    for source_index, record in enumerate(iter_json_trajectories(args.source_json)):
        if source_index < args.start_index:
            continue
        if args.stop_index is not None and source_index >= args.stop_index:
            break
        if requested and source_index not in requested:
            continue
        if args.max_candidates is not None and examined >= args.max_candidates:
            break
        examined += 1
        try:
            payload, report = rollout_candidate(env, extractor, record, source_index, args)
        except (AssertionError, ValueError) as exc:
            payload = None
            report = {
                "source_index": source_index,
                "reason": "invalid_source_or_boundaries",
                "error": str(exc),
            }
        reports.append(report)
        if payload is not None:
            path = trajectory_dir / f"trajectory_{accepted:06d}.pkl"
            with path.open("wb") as handle:
                pickle.dump(payload, handle, protocol=pickle.HIGHEST_PROTOCOL)
            report["output"] = str(path)
            accepted += 1
            print(
                f"accepted source={source_index} transitions={report['transitions']} "
                f"contact={report['contact_transition']} release={report['release_transition']}",
                flush=True,
            )
        else:
            print(f"rejected source={source_index}: {report['reason']}", flush=True)
        if args.target_successes is not None and accepted >= args.target_successes:
            break

    summary = {
        "format": "physical_curriculum2_contact_release_v1",
        "source_json": str(args.source_json.resolve()),
        "output_dir": str(args.output_dir.resolve()),
        "examined": examined,
        "accepted": accepted,
        "rejected": examined - accepted,
        "close_action": args.close_action,
        "open_action": args.open_action,
        "stage_hold_steps": args.stage_hold_steps,
        "source_index_range": [args.start_index, args.stop_index],
        "reports": reports,
    }
    (args.output_dir / "manifest.json").write_text(
        json.dumps(summary, indent=2, default=json_safe) + "\n"
    )
    print(json.dumps({key: summary[key] for key in (
        "examined", "accepted", "rejected", "output_dir"
    )}, indent=2))
    os._exit(0 if accepted else 2)


if __name__ == "__main__":
    main()
