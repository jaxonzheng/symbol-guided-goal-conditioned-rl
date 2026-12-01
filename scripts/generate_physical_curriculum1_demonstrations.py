#!/usr/bin/env python3
"""Regenerate C1 demonstrations through the live MuJoCo control path.

Historical planner JSON is read-only input. Accepted trajectories are written
to a separate directory only when two-finger contact, attachment, holding, and
the Curriculum-1 PDDL goal are observed during physical execution.
"""

import argparse
import contextlib
import json
import os
import pickle
from pathlib import Path

import mujoco
import numpy as np

from baselines.td3_bc.dataset import iter_json_trajectories, reconstruct_scrl_trajectory
from baselines.td3_bc.state import StretchGeometricStateExtractor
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
    parser.add_argument("--max-close-steps", type=int, default=40)
    parser.add_argument("--final-hold-steps", type=int, default=35)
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
    return {
        "aligned": bool(info.get("diagnostic_gripper_aligned", False)),
        "left_finger_contact": bool(left),
        "right_finger_contact": bool(right),
        "both_fingers_contact": bool(left and right),
        "attached": attached,
        "holding": bool(info.get("diagnostic_object_held", False)),
        "object_lifted": bool(info.get("diagnostic_object_lifted", False)),
        "pddl_success": bool(info.get("curriculum_goal_success", False)),
    }


def snapshot(env, extractor, info=None):
    info = info or {}
    return {
        "qpos": env.data.qpos.copy(),
        "qvel": env.data.qvel.copy(),
        "ctrl": env.data.ctrl.copy(),
        "ctrl_target": env._ctrl_target.copy(),
        "geometric_state": extractor.from_env_state(env),
        "diagnostics": diagnostics(env, info),
    }


def execute(env, extractor, action, phase, states, actions, phases, diagnostics_log):
    action = np.asarray(action, dtype=np.float32)
    with open(os.devnull, "w") as devnull, contextlib.redirect_stdout(devnull):
        _, _, _, _, info = env.step(action)
    actions.append(action.copy())
    phases.append(phase)
    state = snapshot(env, extractor, info)
    states.append(state)
    diagnostics_log.append(state["diagnostics"])
    return state["diagnostics"]


def phase_boundaries(actions):
    closing = np.flatnonzero(actions[:, 3] <= -0.5)
    if not len(closing):
        raise ValueError("Historical action sequence has no closing phase")
    close_start = int(closing[0])
    moving_after_close = np.flatnonzero(
        (np.arange(len(actions)) > close_start)
        & (np.linalg.norm(actions[:, :3], axis=1) > 1e-6)
    )
    if not len(moving_after_close):
        raise ValueError("Historical action sequence has no post-grasp lift")
    lift_start = int(moving_after_close[0])
    moving = np.flatnonzero(np.linalg.norm(actions[:, :3], axis=1) > 1e-6)
    motion_end = int(moving[-1]) + 1
    return close_start, lift_start, motion_end


def rollout_candidate(env, extractor, record, source_index, args):
    # C1 historically had no primitive interval metadata, so gripper closure was
    # scheduled by the global alignment trigger. New planner JSON includes an
    # interval around the entire cluttered-pick primitive; feeding that interval
    # to the historical converter would incorrectly close from transition zero.
    conversion_record = dict(record)
    conversion_record["sequence_primitive_records"] = [
        {
            key: value
            for key, value in primitive.items()
            if key not in {"transition_start", "transition_end"}
        }
        for primitive in record.get("sequence_primitive_records", [])
    ]
    has_explicit_transition_boundaries = any(
        "transition_end" in primitive
        for primitive in record.get("sequence_primitive_records", [])
    )
    with open(os.devnull, "w") as devnull, contextlib.redirect_stdout(devnull):
        _, historical_actions = reconstruct_scrl_trajectory(
            conversion_record,
            extractor,
            # Physical execution appends its own validated 35-step hold below.
            extend_final_hold_to=0,
            # Current planner JSON stores transitions explicitly; reproduce the
            # SCRL loader's one-transition truncation before adding that hold.
            drop_scrl_loader_last_transition=has_explicit_transition_boundaries,
            curriculum_stage=1,
            scrl_env=env,
        )
    close_start, lift_start, motion_end = phase_boundaries(historical_actions)
    restore_initial_state(env, record["waypoints"][0])

    states = [snapshot(env, extractor)]
    actions, phases, diagnostic_log = [], [], []
    for action in historical_actions[:close_start]:
        execute(env, extractor, action, "approach", states, actions, phases, diagnostic_log)

    close_action = np.asarray([0.0, 0.0, 0.0, args.close_action], dtype=np.float32)
    contact_step = None
    attachment_step = None
    for _ in range(args.max_close_steps):
        result = execute(
            env, extractor, close_action, "physical_close",
            states, actions, phases, diagnostic_log,
        )
        if result["both_fingers_contact"] and contact_step is None:
            contact_step = len(actions)
        if result["attached"]:
            attachment_step = len(actions)
            break
    if attachment_step is None:
        return None, {
            "source_index": source_index,
            "reason": "no_contact_attachment",
            "close_steps": sum(phase == "physical_close" for phase in phases),
        }

    # Preserve the historical lift onset when gradual closure finishes early.
    original_close_slots = lift_start - close_start
    close_steps = sum(phase == "physical_close" for phase in phases)
    for _ in range(max(0, original_close_slots - close_steps)):
        execute(
            env, extractor, [0.0, 0.0, 0.0, -1.0], "attached_dwell",
            states, actions, phases, diagnostic_log,
        )

    for action in historical_actions[lift_start:motion_end]:
        execute(env, extractor, action, "lift", states, actions, phases, diagnostic_log)
    for _ in range(args.final_hold_steps):
        execute(
            env, extractor, [0.0, 0.0, 0.0, -1.0], "final_hold",
            states, actions, phases, diagnostic_log,
        )

    final = diagnostic_log[-1]
    required = (
        any(item["both_fingers_contact"] for item in diagnostic_log)
        and any(item["attached"] for item in diagnostic_log)
        and any(item["holding"] for item in diagnostic_log)
        and final["pddl_success"]
    )
    if not required:
        return None, {
            "source_index": source_index,
            "reason": "failed_postconditions",
            "final_diagnostics": final,
        }

    payload = {
        "format": "physical_curriculum1_contact_v1",
        "source_trajectory_index": source_index,
        "source_waypoint_count": len(record["waypoints"]),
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
        "contact_transition": contact_step,
        "attachment_transition": attachment_step,
        "final_pddl_success": final["pddl_success"],
    }
    return payload, {
        "source_index": source_index,
        "reason": "accepted",
        "transitions": len(actions),
        "contact_transition": contact_step,
        "attachment_transition": attachment_step,
        "phase_counts": {
            phase: phases.count(phase) for phase in sorted(set(phases))
        },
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
            task_stage="pick_grasp",
            curriculum_problem_file=str(args.problem_file),
            target_obj_id=0,
            force_pick_grasp_gripper=False,
            force_place_move_align_gripper=True,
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
            payload, report = rollout_candidate(
                env, extractor, record, source_index, args
            )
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
                f"contact={report['contact_transition']}",
                flush=True,
            )
        else:
            print(f"rejected source={source_index}: {report['reason']}", flush=True)
        if args.target_successes is not None and accepted >= args.target_successes:
            break

    summary = {
        "format": "physical_curriculum1_contact_v1",
        "source_json": str(args.source_json.resolve()),
        "output_dir": str(args.output_dir.resolve()),
        "examined": examined,
        "accepted": accepted,
        "rejected": examined - accepted,
        "close_action": args.close_action,
        "max_close_steps": args.max_close_steps,
        "final_hold_steps": args.final_hold_steps,
        "source_index_range": [args.start_index, args.stop_index],
        "reports": reports,
    }
    (args.output_dir / "manifest.json").write_text(
        json.dumps(summary, indent=2, default=json_safe) + "\n"
    )
    print(json.dumps({key: summary[key] for key in (
        "examined", "accepted", "rejected", "output_dir"
    )}, indent=2))
    # MuJoCo renderer cleanup may block on some login nodes; all output is now flushed.
    os._exit(0 if accepted else 2)


if __name__ == "__main__":
    main()
