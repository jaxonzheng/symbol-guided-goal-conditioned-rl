#!/usr/bin/env python3
"""Assemble validated physical demonstrations into an immutable dataset."""

import argparse
import hashlib
import json
import os
import pickle
from pathlib import Path

import numpy as np


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--source-root", type=Path, action="append", required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--target-count", type=int, required=True)
    parser.add_argument("--expected-transitions", type=int, required=True)
    parser.add_argument("--expected-format", required=True)
    parser.add_argument("--curriculum-stage", type=int, choices=(1, 2, 3, 4), required=True)
    parser.add_argument("--validate-only", action="store_true")
    return parser.parse_args()


def trajectory_paths(root):
    return sorted(root.glob("shard_*/trajectories/trajectory_*.pkl"))


def validate_payload(path, args):
    with path.open("rb") as handle:
        payload = pickle.load(handle)
    if payload.get("format") != args.expected_format:
        raise ValueError(f"{path}: unexpected format {payload.get('format')!r}")

    actions = np.asarray(payload.get("actions"))
    states = np.asarray(payload.get("geometric_states"))
    if actions.shape != (args.expected_transitions, 4):
        raise ValueError(f"{path}: actions have shape {actions.shape}")
    if states.shape != (args.expected_transitions + 1, 27):
        raise ValueError(f"{path}: geometric states have shape {states.shape}")
    if not np.isfinite(actions).all() or not np.isfinite(states).all():
        raise ValueError(f"{path}: actions or states contain non-finite values")

    diagnostics = payload.get("diagnostics", [])
    if len(diagnostics) != args.expected_transitions + 1:
        raise ValueError(f"{path}: diagnostics have length {len(diagnostics)}")
    final = diagnostics[-1]
    if args.curriculum_stage == 1:
        required = {
            "attached": True,
            "holding": True,
            "object_lifted": True,
            "pddl_success": True,
        }
    elif args.curriculum_stage == 2:
        required = {
            "handempty": True,
            "gripper_open": True,
            "object0_in_container0": True,
            "object1_on_table": True,
            "pddl_success": True,
        }
    elif args.curriculum_stage == 3:
        required = {
            "object0_in_container0": True,
            "object1_holding": True,
            "pddl_success": True,
        }
    else:
        required = {
            "handempty": True,
            "gripper_open": True,
            "object0_in_container0": True,
            "object1_in_container0": True,
            "pddl_success": True,
        }
    failures = [key for key, value in required.items() if final.get(key) is not value]
    if failures:
        raise ValueError(f"{path}: failed final diagnostics {failures}")
    if args.curriculum_stage <= 2:
        if payload.get("attachment_transition") is None:
            raise ValueError(f"{path}: missing attachment transition")
        if args.curriculum_stage == 2 and payload.get("release_transition") is None:
            raise ValueError(f"{path}: missing release transition")
    else:
        events = payload.get("stage_events", [])
        if len(events) != args.curriculum_stage:
            raise ValueError(f"{path}: expected {args.curriculum_stage} stage events")
        for event in events:
            if event.get("action") == "cluttered_pick":
                if event.get("attachment_transition") is None:
                    raise ValueError(f"{path}: pick event lacks attachment")
            elif event.get("action") == "place_sequence":
                if event.get("release_transition") is None:
                    raise ValueError(f"{path}: place event lacks release")
            else:
                raise ValueError(f"{path}: unknown stage event {event.get('action')!r}")
    if payload.get("final_pddl_success") is not True:
        raise ValueError(f"{path}: final_pddl_success is not true")

    digest = hashlib.sha256()
    digest.update(np.ascontiguousarray(states).tobytes())
    digest.update(np.ascontiguousarray(actions).tobytes())
    return payload, digest.hexdigest()


def main():
    args = parse_args()
    if args.target_count <= 0:
        raise ValueError("--target-count must be positive")
    if not args.validate_only and args.output_dir.exists():
        raise FileExistsError(f"Refusing to overwrite {args.output_dir}")

    candidates = []
    for source_root in args.source_root:
        if not source_root.is_dir():
            raise FileNotFoundError(f"Source root does not exist: {source_root}")
        paths = trajectory_paths(source_root)
        if not paths:
            raise FileNotFoundError(f"No physical trajectories under {source_root}")
        candidates.extend((source_root, path) for path in paths)

    selected = []
    seen = set()
    duplicate_count = 0
    rejected_count = 0
    rejection_examples = []
    for source_root, path in candidates:
        try:
            payload, digest = validate_payload(path, args)
        except ValueError as exc:
            rejected_count += 1
            if len(rejection_examples) < 20:
                rejection_examples.append(str(exc))
            continue
        if digest in seen:
            duplicate_count += 1
            continue
        seen.add(digest)
        selected.append((source_root, path, payload, digest))
        if len(selected) == args.target_count:
            break

    if len(selected) < args.target_count:
        raise RuntimeError(
            f"Only {len(selected)} unique valid trajectories are available; "
            f"need {args.target_count}. No final dataset was published."
        )

    summary = {
        "format": "assembled_physical_demonstrations_v1",
        "trajectory_format": args.expected_format,
        "target_count": args.target_count,
        "expected_transitions": args.expected_transitions,
        "curriculum_stage": args.curriculum_stage,
        "candidate_count": len(candidates),
        "rejected_candidate_count_before_target": rejected_count,
        "rejection_examples": rejection_examples,
        "duplicate_count_before_target": duplicate_count,
        "source_roots": [str(path.resolve()) for path in args.source_root],
        "trajectories": [],
    }
    if args.validate_only:
        print(json.dumps({
            "validated": len(selected),
            "candidate_count": len(candidates),
            "duplicates": duplicate_count,
            "rejected": rejected_count,
        }, indent=2))
        return

    staging = args.output_dir.with_name(
        f".{args.output_dir.name}.staging-{os.getpid()}"
    )
    staging.mkdir(parents=True)
    trajectory_dir = staging / "trajectories"
    trajectory_dir.mkdir()
    for index, (source_root, source, payload, digest) in enumerate(selected):
        destination = trajectory_dir / f"trajectory_{index:06d}.pkl"
        os.link(source, destination)
        summary["trajectories"].append({
            "index": index,
            "source_root": str(source_root.resolve()),
            "source_path": str(source.resolve()),
            "source_trajectory_index": payload.get("source_trajectory_index"),
            "sha256_state_action": digest,
        })
    (staging / "manifest.json").write_text(json.dumps(summary, indent=2) + "\n")
    staging.rename(args.output_dir)
    print(json.dumps({
        "output_dir": str(args.output_dir.resolve()),
        "trajectories": len(selected),
        "duplicates": duplicate_count,
        "rejected": rejected_count,
    }, indent=2))


if __name__ == "__main__":
    main()
