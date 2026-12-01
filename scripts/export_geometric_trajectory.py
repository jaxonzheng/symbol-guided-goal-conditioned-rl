#!/usr/bin/env python3
"""Export one planner trajectory as a small, inspectable geometric PKL."""

import argparse
import csv
import pickle
from pathlib import Path

import numpy as np

from baselines.td3_bc.dataset import iter_json_trajectories, reconstruct_scrl_trajectory
from baselines.td3_bc.state import StretchGeometricStateExtractor


STATE_FIELDS = (
    "base_x", "lift", "arm_extension", "gripper_aperture",
    "object0_attached", "object1_attached",
    "object0_x", "object0_y", "object0_z",
    "object0_qw", "object0_qx", "object0_qy", "object0_qz",
    "object1_x", "object1_y", "object1_z",
    "object1_qw", "object1_qx", "object1_qy", "object1_qz",
    "container_x", "container_y", "container_z",
    "container_qw", "container_qx", "container_qy", "container_qz",
)
ACTION_FIELDS = ("delta_base", "delta_lift", "delta_arm", "delta_gripper")


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--trajectory-index", type=int, default=0)
    parser.add_argument("--curriculum-stage", type=int, default=1)
    parser.add_argument("--pick-aligned-step", type=int, required=True)
    parser.add_argument("--place-ready-step", type=int)
    parser.add_argument("--output-dir", type=Path, required=True)
    return parser.parse_args()


def load_record(path, wanted_index):
    for index, record in enumerate(iter_json_trajectories(path)):
        if index == wanted_index:
            return record
    raise IndexError(f"Trajectory {wanted_index} is not present in {path}")


def vector(values):
    return "[" + ", ".join(f"{float(value): .5f}" for value in values) + "]"


def main():
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    record = load_record(args.dataset, args.trajectory_index)
    extractor = StretchGeometricStateExtractor((0, 1), (21, 28), 35)
    states, actions = reconstruct_scrl_trajectory(
        record,
        extractor,
        extend_final_hold_to=110,
        curriculum_stage=args.curriculum_stage,
        trigger_steps=(args.pick_aligned_step, args.place_ready_step),
    )

    stem = f"curriculum{args.curriculum_stage}_demo{args.trajectory_index:04d}_geometric"
    pkl_path = args.output_dir / f"{stem}.pkl"
    csv_path = args.output_dir / f"{stem}.csv"
    text_path = args.output_dir / f"{stem}_printout.txt"
    payload = {
        "format": "geometric_scrl_transition_trajectory_v1",
        "source_json": str(args.dataset.resolve()),
        "source_scrl_job": "4493149" if args.curriculum_stage == 1 else None,
        "curriculum_stage": args.curriculum_stage,
        "trajectory_index": args.trajectory_index,
        "state_field_names": STATE_FIELDS,
        "action_field_names": ACTION_FIELDS,
        "state_units": "SI (positions in metres; quaternion in wxyz order)",
        "action_semantics": "normalized delta in [-1, 1]",
        "delta_scale": np.asarray([0.017, 0.015, 0.015, 0.05], dtype=np.float32),
        "states": states,
        "actions": actions,
        "next_states": states[1:].copy(),
        "final_goal": states[-1].copy(),
        "original_waypoint_count": len(record["waypoints"]),
        "converted_state_count": len(states),
        "consumed_transition_count": len(actions),
        "trigger_steps": {
            "pick_aligned": args.pick_aligned_step,
            "place_ready": args.place_ready_step,
        },
    }
    with pkl_path.open("wb") as handle:
        pickle.dump(payload, handle, protocol=pickle.HIGHEST_PROTOCOL)

    columns = (
        ["time_index"]
        + [f"state.{name}" for name in STATE_FIELDS]
        + [f"action.{name}" for name in ACTION_FIELDS]
        + [f"next_state.{name}" for name in STATE_FIELDS]
    )
    with csv_path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=columns)
        writer.writeheader()
        for index, action in enumerate(actions):
            row = {"time_index": index}
            row.update({f"state.{name}": states[index, i] for i, name in enumerate(STATE_FIELDS)})
            row.update({f"action.{name}": action[i] for i, name in enumerate(ACTION_FIELDS)})
            row.update({f"next_state.{name}": states[index + 1, i] for i, name in enumerate(STATE_FIELDS)})
            writer.writerow(row)

    first_close = int(np.flatnonzero(actions[:, 3] < -0.5)[0])
    attached = np.flatnonzero(states[:, 4] >= 0.5)
    first_attached = int(attached[0]) if len(attached) else None
    stationary_holds = int(np.sum(
        (np.linalg.norm(actions[:, :3], axis=1) < 1e-7) & (actions[:, 3] < -0.5)
    ))
    lines = [
        "CURRICULUM GEOMETRIC DEMONSTRATION",
        "====================================",
        f"Source: {args.dataset.resolve()}",
        f"Trajectory index: {args.trajectory_index}",
        f"Original planner waypoints: {len(record['waypoints'])}",
        f"Geometric states: {len(states)} x {states.shape[1]}",
        f"Consumed transitions: {len(actions)}",
        f"First closing action: transition {first_close}",
        f"First object0 attachment flag: state {first_attached}",
        f"Stationary closing-hold transitions: {stationary_holds}",
        "",
        "STATE FIELDS",
    ]
    lines.extend(f"{index:2d}: {name}" for index, name in enumerate(STATE_FIELDS))
    lines.extend(["", "ALL TRANSITIONS", " t | robot [base lift arm grip] | attach [o0 o1] | action [db dl da dg] | next object0 [x y z]"])
    for index, action in enumerate(actions):
        lines.append(
            f"{index:3d} | {vector(states[index, :4])} | {vector(states[index, 4:6])} "
            f"| {vector(action)} | {vector(states[index + 1, 6:9])}"
        )
    text_path.write_text("\n".join(lines) + "\n")

    with pkl_path.open("rb") as handle:
        restored = pickle.load(handle)
    assert restored["states"].shape == (110, 27)
    assert restored["actions"].shape == (109, 4)
    assert np.array_equal(restored["states"][1:], restored["next_states"])
    print("\n".join(lines[:41]))
    print("\nFirst five transitions:")
    print("\n".join(lines[41:46]))
    print(f"\nPKL: {pkl_path}")
    print(f"CSV: {csv_path}")
    print(f"Full printout: {text_path}")


if __name__ == "__main__":
    main()
