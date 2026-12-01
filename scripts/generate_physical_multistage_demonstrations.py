#!/usr/bin/env python3
"""Physically replay and validate historical Curriculum-3/4 demonstrations.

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
    parser.add_argument("--curriculum-stage", type=int, choices=(3, 4), required=True)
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
    parser.add_argument(
        "--pick-realignment",
        choices=("none", "later", "all"),
        default="later",
        help=(
            "Track absolute historical robot waypoints during no picks, only "
            "the second/later picks, or all picks. This removes accumulated "
            "clipping error without adding transitions."
        ),
    )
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
    result = {
        "aligned": bool(info.get("diagnostic_gripper_aligned", False)),
        "left_finger_contact": bool(left),
        "right_finger_contact": bool(right),
        "both_fingers_contact": bool(left and right),
        "attached": attached,
        "handempty": bool(evaluator.evaluate_positive("handempty", ())),
        "gripper_open": bool(env._curriculum_gripper_is_open()),
        "pddl_success": bool(info.get("curriculum_goal_success", False)),
    }
    for obj_id in (0, 1):
        obj = f"object{obj_id}"
        object_height = float(env.get_body_com(obj)[2])
        result[f"object{obj_id}_height"] = object_height
        result[f"object{obj_id}_lifted"] = bool(
            object_height >= env.PICK_GRASP_HEIGHT_THRESHOLD
        )
        result[f"object{obj_id}_holding"] = bool(
            evaluator.evaluate_positive("holding", (obj,))
        )
        result[f"object{obj_id}_in_container0"] = bool(
            evaluator.evaluate_positive("in", (obj, "container0"))
        )
        result[f"object{obj_id}_on_table"] = bool(
            evaluator.evaluate_positive("on-table", (obj,))
        )
    result["object_lifted"] = result[f"object{env.target_obj_id}_lifted"]
    return result


def snapshot(env, extractor, info=None):
    return {
        "qpos": env.data.qpos.copy(),
        "qvel": env.data.qvel.copy(),
        "ctrl": env.data.ctrl.copy(),
        "ctrl_target": env._ctrl_target.copy(),
        "geometric_state": extractor.from_env_state(env),
        "diagnostics": diagnostics(env, info or {}),
    }


def grasp_geometry(env):
    ee_pos = env.data.site_xpos[env.model.site("ee_site").id].copy()
    object_pos = env.get_body_com(f"object{env.target_obj_id}").copy()
    return {
        "ee_position": ee_pos,
        "object_position": object_pos,
        "ee_minus_object": ee_pos - object_pos,
        "ctrl_target": env._ctrl_target.copy(),
        "robot_qpos": StretchGeometricStateExtractor.robot_configuration(
            env.data.qpos
        ),
    }


def action_toward_waypoint(env, waypoint, gripper_action):
    """Track an absolute historical robot target with a normalized delta action."""
    desired = StretchGeometricStateExtractor.robot_configuration(
        np.asarray(waypoint, dtype=np.float64)
    )
    action = np.clip(
        (desired - env._ctrl_target) / env._delta_scale,
        -1.0,
        1.0,
    ).astype(np.float32)
    action[3] = np.float32(gripper_action)
    return action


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


def primitive_specs(record, actions, env, curriculum_stage):
    intervals = _primitive_intervals(record)
    if len(intervals) != curriculum_stage:
        raise ValueError(
            f"Expected {curriculum_stage} primitives, found {len(intervals)}"
        )
    expected_names = [
        "cluttered_pick" if index % 2 == 0 else "place_sequence"
        for index in range(curriculum_stage)
    ]
    waypoints = [np.asarray(qpos, dtype=np.float64) for qpos in record["waypoints"]]
    specs = []
    for index, (start, end, primitive) in enumerate(intervals):
        name = str(primitive.get("action", "")).lower()
        if name != expected_names[index]:
            raise ValueError(
                f"Primitive {index} is {name!r}, expected {expected_names[index]!r}"
            )
        moving = [int(value) for value in primitive.get("moving_objects", [])]
        if len(moving) != 1 or moving[0] not in (0, 1):
            raise ValueError(f"Primitive {index} has invalid moving_objects={moving}")
        action_end = min(int(end), len(actions))
        if start >= action_end:
            raise ValueError(f"Primitive {index} has no consumed transitions")
        spec = {
            "index": index,
            "name": name,
            "object_id": moving[0],
            "start": int(start),
            "end": action_end,
        }
        if name == "cluttered_pick":
            close_start = find_first_pick_aligned_step(
                env, waypoints[start:end + 1], moving
            )
            if close_start is None:
                raise ValueError(f"Primitive {index} has no globally aligned waypoint")
            close_start += start
            candidate_indices = np.arange(len(actions))
            moving_after_close = np.flatnonzero(
                (candidate_indices > close_start)
                & (candidate_indices < action_end)
                & (np.linalg.norm(actions[:, :3], axis=1) > 1e-6)
            )
            if not len(moving_after_close):
                raise ValueError(f"Primitive {index} has no post-grasp lift motion")
            spec["close_start"] = int(close_start)
            spec["lift_start"] = int(moving_after_close[0])
        else:
            local_release = (primitive.get("attachment_phase") or {}).get("release_step")
            if local_release is None:
                raise ValueError(f"Primitive {index} has no release step")
            release_start = int(start) + int(local_release)
            if not start < release_start < action_end:
                raise ValueError(
                    f"Primitive {index} release={release_start} is outside "
                    f"consumed interval [{start}, {action_end})"
                )
            spec["release_start"] = release_start
        specs.append(spec)
    return specs


def rollout_candidate(env, extractor, record, source_index, args):
    with open(os.devnull, "w") as devnull, contextlib.redirect_stdout(devnull):
        _, historical_actions = reconstruct_scrl_trajectory(
            record,
            extractor,
            extend_final_hold_to=110,
            curriculum_stage=args.curriculum_stage,
            scrl_env=env,
        )
    specs = primitive_specs(
        record, historical_actions, env, args.curriculum_stage
    )
    restore_initial_state(env, record["waypoints"][0])

    states = [snapshot(env, extractor)]
    actions, phases, log = [], [], []
    events = []
    waypoints = [np.asarray(qpos, dtype=np.float64) for qpos in record["waypoints"]]
    for spec in specs:
        env.target_obj_id = spec["object_id"]
        prefix = f"stage{spec['index'] + 1}_object{spec['object_id']}"
        if spec["name"] == "cluttered_pick":
            realign = (
                args.pick_realignment == "all"
                or (args.pick_realignment == "later" and spec["index"] > 0)
            )
            for action_index in range(spec["start"], spec["close_start"]):
                if realign:
                    action = action_toward_waypoint(
                        env, waypoints[action_index + 1], gripper_action=1.0
                    )
                else:
                    action = np.asarray(
                        historical_actions[action_index], dtype=np.float32
                    ).copy()
                    action[3] = 1.0
                execute(
                    env, extractor, action, f"{prefix}_pick_approach",
                    states, actions, phases, log,
                )

            close_slots = spec["lift_start"] - spec["close_start"]
            close_action = np.asarray(
                [0.0, 0.0, 0.0, args.close_action], dtype=np.float32
            )
            close_steps = 0
            contact_transition = None
            attachment_transition = None
            for _ in range(min(args.max_close_steps, close_slots)):
                if realign:
                    close_action = action_toward_waypoint(
                        env,
                        waypoints[spec["close_start"]],
                        gripper_action=args.close_action,
                    )
                result = execute(
                    env, extractor, close_action, f"{prefix}_physical_close",
                    states, actions, phases, log,
                )
                close_steps += 1
                if result["both_fingers_contact"] and contact_transition is None:
                    contact_transition = len(actions)
                if result["attached"]:
                    attachment_transition = len(actions)
                    break
            if attachment_transition is None:
                return None, {
                    "source_index": source_index,
                    "reason": f"{prefix}_no_contact_attachment_within_pick_slots",
                    "grasp_geometry": grasp_geometry(env),
                    "close_slots": close_slots,
                }
            for _ in range(close_slots - close_steps):
                execute(
                    env, extractor, [0.0, 0.0, 0.0, -1.0],
                    f"{prefix}_pick_close_dwell", states, actions, phases, log,
                )
            for action in historical_actions[spec["lift_start"]:spec["end"]]:
                action = np.asarray(action, dtype=np.float32).copy()
                action[3] = -1.0
                result = execute(
                    env, extractor, action, f"{prefix}_pick_lift",
                    states, actions, phases, log,
                )
                if not result["attached"]:
                    return None, {
                        "source_index": source_index,
                        "reason": f"{prefix}_dropped_during_pick_lift",
                    }
            for _ in range(args.stage_hold_steps):
                result = execute(
                    env, extractor, [0.0, 0.0, 0.0, -1.0],
                    f"{prefix}_pick_final_hold", states, actions, phases, log,
                )
                if not result["attached"]:
                    return None, {
                        "source_index": source_index,
                        "reason": f"{prefix}_dropped_during_pick_hold",
                    }
            events.append({
                "stage": spec["index"] + 1,
                "action": spec["name"],
                "object_id": spec["object_id"],
                "contact_transition": contact_transition,
                "attachment_transition": attachment_transition,
            })
        else:
            for action in historical_actions[spec["start"]:spec["release_start"]]:
                action = np.asarray(action, dtype=np.float32).copy()
                action[3] = -1.0
                result = execute(
                    env, extractor, action, f"{prefix}_place_transport",
                    states, actions, phases, log,
                )
                if not result["attached"]:
                    return None, {
                        "source_index": source_index,
                        "reason": f"{prefix}_dropped_during_transport",
                    }
            status = env._object_container_status(spec["object_id"], 0)
            if not (status["inside_xy"] and status["placed_height"]):
                return None, {
                    "source_index": source_index,
                    "reason": f"{prefix}_not_place_ready",
                    "pre_release": log[-1],
                }
            open_slots = spec["end"] - spec["release_start"]
            open_action = np.asarray(
                [0.0, 0.0, 0.0, args.open_action], dtype=np.float32
            )
            open_steps = 0
            release_transition = None
            for _ in range(min(args.max_open_steps, open_slots)):
                result = execute(
                    env, extractor, open_action, f"{prefix}_physical_release",
                    states, actions, phases, log,
                )
                open_steps += 1
                if result["handempty"] and result["gripper_open"]:
                    release_transition = len(actions)
                    break
            if release_transition is None:
                return None, {
                    "source_index": source_index,
                    "reason": f"{prefix}_no_release_within_place_slots",
                }
            for _ in range(open_slots - open_steps):
                execute(
                    env, extractor, [0.0, 0.0, 0.0, 1.0],
                    f"{prefix}_release_dwell", states, actions, phases, log,
                )
            for _ in range(args.stage_hold_steps):
                execute(
                    env, extractor, [0.0, 0.0, 0.0, 1.0],
                    f"{prefix}_place_final_hold", states, actions, phases, log,
                )
            events.append({
                "stage": spec["index"] + 1,
                "action": spec["name"],
                "object_id": spec["object_id"],
                "release_transition": release_transition,
            })

    final = log[-1]
    if args.curriculum_stage == 3:
        required = (
            final["object0_in_container0"]
            and final["object1_holding"]
            and final["pddl_success"]
        )
    else:
        required = (
            final["object0_in_container0"]
            and final["object1_in_container0"]
            and final["handempty"]
            and final["gripper_open"]
            and final["pddl_success"]
        )
    if not required:
        return None, {
            "source_index": source_index,
            "reason": "failed_final_postconditions",
            "final_diagnostics": final,
        }

    expected_transitions = (
        len(historical_actions) + args.curriculum_stage * args.stage_hold_steps
    )
    if len(actions) != expected_transitions:
        raise AssertionError(
            f"Expected {expected_transitions} transitions, generated {len(actions)}"
        )

    payload = {
        "format": f"physical_curriculum{args.curriculum_stage}_contact_release_v1",
        "curriculum_stage": args.curriculum_stage,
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
        "stage_events": events,
        "pick_realignment": args.pick_realignment,
        "final_pddl_success": final["pddl_success"],
    }
    return payload, {
        "source_index": source_index,
        "reason": "accepted",
        "transitions": len(actions),
        "stage_events": events,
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
                f"events={len(report['stage_events'])}",
                flush=True,
            )
        else:
            print(f"rejected source={source_index}: {report['reason']}", flush=True)
        if args.target_successes is not None and accepted >= args.target_successes:
            break

    summary = {
        "format": f"physical_curriculum{args.curriculum_stage}_contact_release_v1",
        "curriculum_stage": args.curriculum_stage,
        "source_json": str(args.source_json.resolve()),
        "output_dir": str(args.output_dir.resolve()),
        "examined": examined,
        "accepted": accepted,
        "rejected": examined - accepted,
        "close_action": args.close_action,
        "open_action": args.open_action,
        "stage_hold_steps": args.stage_hold_steps,
        "pick_realignment": args.pick_realignment,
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
