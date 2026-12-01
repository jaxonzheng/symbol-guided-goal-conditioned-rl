#!/usr/bin/env python3
"""
Run the full PDDL-to-PKL dataset pipeline.

This script intentionally wraps the existing three-stage pipeline instead of
merging the implementation into one large file:

1. training_descriptor_sampler.py   -> sampled start/goal JSON
2. trajectory_motion_planner.py     -> planned waypoint trajectory JSON
3. trajectory_json_to_pkl.py        -> SCRL-compatible demonstration PKL
"""

import argparse
import json
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple


REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

from pddl_modules import DEFAULT_LAMA_ALIAS, run_lama_planner


SUPPORTED_SEQUENCE_ACTIONS = {
    "align",
    "pick",
    "cluttered_pick",
    "move_align",
    "place",
    "place_sequence",
}


def parse_action_name(action_text: str) -> str:
    """Extract the action name from text like '(cluttered_pick object0)'."""
    match = re.match(r"\s*\(?\s*([^\s()]+)", action_text)
    if not match:
        raise ValueError(f"Could not parse action name from {action_text!r}")
    return match.group(1)


def run_checked(command: List[str], label: str) -> None:
    """Run a subprocess and stop the pipeline immediately if it fails."""
    print("\n" + "=" * 80, flush=True)
    print(f"[Pipeline] {label}", flush=True)
    print(" ".join(command), flush=True)
    print("=" * 80, flush=True)

    env = os.environ.copy()
    env["PYTHONUNBUFFERED"] = "1"
    env["PYTHONPATH"] = (
        str(REPO_ROOT)
        if not env.get("PYTHONPATH")
        else f"{REPO_ROOT}:{env['PYTHONPATH']}"
    )

    subprocess.run(command, cwd=REPO_ROOT, env=env, check=True)


def maybe_stop_after(args: argparse.Namespace, stage: str, message: str) -> bool:
    """Return True when the user asked the wrapper to stop after this stage."""
    if args.stop_after != stage:
        return False
    print("\n" + "=" * 80, flush=True)
    print(f"[Pipeline] Stopping after {stage}: {message}", flush=True)
    print("=" * 80, flush=True)
    return True


def add_optional(command: List[str], flag: str, value: Optional[object]) -> None:
    if value is not None:
        command.extend([flag, str(value)])


def add_repeated(command: List[str], flag: str, values: List[str]) -> None:
    for value in values:
        command.extend([flag, value])


def resolve_env_task_stage(task_stage: Optional[str], sequence_actions: List[str]) -> Optional[str]:
    """Map pipeline/curriculum labels to task stages supported by StretchPickEnv."""
    if task_stage is None:
        return None

    normalized = str(task_stage).strip()
    if normalized != "curriculum_training":
        return normalized

    action_names = [parse_action_name(action) for action in sequence_actions]
    if action_names and all(action == "align" for action in action_names):
        return "pick_align"
    if action_names and all(action == "cluttered_pick" for action in action_names):
        return "pick_grasp"
    if any(action == "place_sequence" for action in action_names):
        return "sequence_pick_place"
    return "sequence_pick_place"


def build_eval_goal_command(
    args: argparse.Namespace,
    *,
    source: str,
    input_json: Optional[Path],
    default_action: Optional[str],
    default_problem_file: Optional[Path],
    default_domain_file: Optional[Path],
) -> List[str]:
    """Build the optional eval-goal generation command."""
    eval_action = args.eval_action or default_action
    eval_problem_file = args.eval_problem_file or default_problem_file
    eval_domain_file = args.eval_domain_file or default_domain_file
    reset_object_z_policy = args.eval_reset_object_z_policy
    if (
        reset_object_z_policy == "auto"
        and getattr(args, "sequence_mode", "none") != "none"
        and getattr(args, "eval_task_stage", None) != "pick_align"
    ):
        reset_object_z_policy = "random-table-outside-container"

    command = [
        sys.executable,
        "scripts/generate_eval_goals.py",
        "--source",
        source,
        "--num-goals",
        str(args.eval_num_goals),
        "--save-path",
        str(args.eval_goals),
        "--image-size",
        str(args.imsize),
        "--camera-name",
        args.camera_name,
        "--scene-xml",
        args.scene_xml,
        "--image-mode",
        args.image_mode,
        "--observation-format",
        args.observation_format,
        "--pointcloud-num-points",
        str(args.pointcloud_num_points),
        "--object-pointcloud-sampling",
        args.object_pointcloud_sampling,
        "--pointcloud-source",
        args.pointcloud_source,
        "--radar-site",
        args.radar_site,
        "--radar-rows",
        str(args.radar_rows),
        "--radar-cols",
        str(args.radar_cols),
        "--radar-color-source",
        args.radar_color_source,
        "--depth-min",
        str(args.depth_min),
        "--depth-max",
        str(args.depth_max),
        "--target-policy",
        args.eval_target_policy or args.target_policy,
        "--sample-order",
        args.eval_sample_order,
        "--seed",
        str(args.eval_seed),
        "--goal-state-key",
        args.eval_goal_state_key,
        "--reset-object-z-policy",
        reset_object_z_policy,
        "--mujoco-gl",
        args.mujoco_gl,
    ]
    add_optional(command, "--pointcloud-num-slots", args.pointcloud_num_slots)
    if input_json is not None:
        command.extend(["--input-json", str(input_json)])
    if eval_action is not None:
        command.extend(["--action", eval_action])
    add_optional(command, "--problem-file", eval_problem_file)
    add_optional(command, "--domain-file", eval_domain_file)
    add_optional(command, "--num-objects", args.num_objects)
    add_optional(command, "--task-stage", args.eval_task_stage)
    add_optional(command, "--radar-fovy", args.radar_fovy)
    if args.pointcloud_no_rgb:
        command.append("--pointcloud-no-rgb")
    return command


def build_training_command(args: argparse.Namespace) -> List[str]:
    """Build the optional SCRL training command."""
    if args.output_pkl is None:
        raise ValueError("--run-training requires --output-pkl")
    if args.eval_goals is None:
        raise ValueError("--run-training requires --eval-goals")
    if args.train_base_log_dir is None:
        raise ValueError("--run-training requires --train-base-log-dir")

    command = [
        sys.executable,
        "experiments/train_eval_stable_contrastive_rl.py",
        "--data_dir",
        str(args.train_data_dir),
        "--base_log_dir",
        str(args.train_base_log_dir),
        "--demo_pkl",
        str(args.output_pkl),
        "--eval_goals",
        str(args.eval_goals),
    ]
    add_optional(command, "--name", args.train_name)
    if args.train_local:
        command.append("--local")
    else:
        command.append("--nolocal")
    if args.train_gpu:
        command.append("--gpu")
    else:
        command.append("--nogpu")

    train_bindings = list(args.train_arg_binding)
    if args.train_task_stage is not None:
        train_bindings.append(f"env_kwargs.task_stage={args.train_task_stage}")
    if args.scene_xml is not None:
        train_bindings.append(f"env_kwargs.scene_xml={args.scene_xml}")
    if args.train_pretrained_rl_path is not None:
        train_bindings.append(f"pretrained_rl_path={args.train_pretrained_rl_path}")
    if args.train_start_epoch is not None:
        train_bindings.append(f"algo_kwargs.start_epoch={args.train_start_epoch}")
    if args.train_num_epochs is not None:
        train_bindings.append(f"algo_kwargs.num_epochs={args.train_num_epochs}")
    if args.train_wandb_group is not None:
        train_bindings.append(f"logger_config.wandb_kwargs.group={args.train_wandb_group}")
    if args.train_wandb_name is not None:
        train_bindings.append(f"logger_config.wandb_kwargs.name={args.train_wandb_name}")

    for binding in train_bindings:
        command.extend(["--arg_binding", binding])
    return command


def default_sample_json(action_name: str, num_samples: int) -> Path:
    return REPO_ROOT / "json_samples" / f"sampled_states_{action_name}_{num_samples}samples.json"


def default_sequence_sample_json(sequence_mode: str, num_sequences: int) -> Path:
    return (
        REPO_ROOT
        / "json_samples"
        / "sequence_pick_place"
        / f"sampled_states_{sequence_mode}_{num_sequences}sequences.json"
    )


def default_sequence_eval_sample_json(sequence_mode: str, num_goals: int) -> Path:
    return (
        REPO_ROOT
        / "json_samples"
        / "sequence_pick_place"
        / f"eval_states_{sequence_mode}_{num_goals}goals.json"
    )


def sequence_final_goal_samples(sequence_data: Dict[str, Any]) -> Dict[str, Any]:
    """
    Convert chained sequence samples into ordinary sampled-state records.

    generate_eval_goals.py already knows how to render sampled-state JSON with
    a top-level "samples" list. For a sequence, the eval target is the final
    primitive's goal_state, while reset metadata comes from the first primitive.
    """
    records = []
    for sequence_record in sequence_data.get("sequences", []):
        primitives = sequence_record.get("primitive_samples", [])
        if not primitives:
            continue
        first = primitives[0]
        last = primitives[-1]
        sequence_actions = sequence_record.get(
            "sequence_actions",
            sequence_data.get("sequence_actions", []),
        )
        moved_object_ids = sorted({
            int(match.group(1))
            for action in sequence_actions
            for match in [re.search(r"\bobject(\d+)\b", action)]
            if match is not None
        })
        record = {
            "initial_state": first.get("initial_state"),
            "goal_state": last.get("goal_state"),
            "descriptor_type": "sequence_final_goal",
            "sequence_actions": sequence_actions,
            "moved_object_ids": moved_object_ids,
            "sequence_index": sequence_record.get("sequence_index"),
        }
        if "target_object_id" in last:
            record["target_object_id"] = last["target_object_id"]
        elif "target_object_id" in first:
            record["target_object_id"] = first["target_object_id"]
        records.append(record)

    return {
        "mode": "sequence_final_eval_goals",
        "num_samples": len(records),
        "num_objects": sequence_data.get("num_objects", 1),
        "sequence_actions": sequence_data.get("sequence_actions", []),
        "symbolic_planner": sequence_data.get("symbolic_planner", "scripted"),
        "lama_alias": sequence_data.get("lama_alias"),
        "samples": records,
    }


def write_sequence_eval_sample_json(
    *,
    args: argparse.Namespace,
    sequence: List[str],
    build_pick_place_sequence_samples,
    path: Path,
) -> Path:
    """Freshly sample final sequence states for eval-goal rendering."""
    path.parent.mkdir(parents=True, exist_ok=True)
    eval_sequence_data = build_pick_place_sequence_samples(
        sequence_actions=sequence,
        num_sequences=args.eval_num_goals,
        problem_file=str(args.eval_problem_file or args.problem_file),
        domain_file=(
            str(args.eval_domain_file or args.domain_file)
            if (args.eval_domain_file or args.domain_file) is not None
            else None
        ),
        num_objects=args.num_objects,
        primitive_steps=args.primitive_steps,
        primitive_action_steps=args.primitive_action_steps,
    )
    eval_sequence_data["symbolic_planner"] = args.symbolic_planner
    if args.symbolic_planner == "lama":
        eval_sequence_data["lama_alias"] = args.lama_alias
    eval_sample_data = sequence_final_goal_samples(eval_sequence_data)
    with open(path, "w") as f:
        json.dump(eval_sample_data, f, indent=2)
    print(
        f"[Pipeline] Wrote {eval_sample_data['num_samples']} fresh sequence "
        f"eval sampled goal state(s) to {path}",
        flush=True,
    )
    return path


def default_sequence_trajectory_json(sequence_mode: str, target_count: Optional[int], num_sequences: int) -> Path:
    count_label = target_count if target_count is not None else num_sequences
    return (
        REPO_ROOT
        / "json_trajectories"
        / "sequence_pick_place"
        / f"trajectories_{sequence_mode}_{count_label}sequences.json"
    )


def default_trajectory_json(action_name: str, target_count: Optional[int], num_samples: int) -> Path:
    count_label = target_count if target_count is not None else num_samples
    return (
        REPO_ROOT
        / "json_trajectories"
        / f"trajectories_{action_name}_{count_label}trajs.json"
    )


def _object_sort_key(name: str) -> Tuple[str, int, str]:
    match = re.match(r"([a-zA-Z_]+)(\d+)$", name)
    if match:
        return match.group(1), int(match.group(2)), name
    return name, -1, name


def parse_goal_placements(problem_file: Path) -> List[Tuple[str, str]]:
    """
    Extract goal predicates like (in object0 container0) from a PDDL problem.

    Objects that should end inside a container map to pick + place.
    """
    if problem_file is None:
        raise ValueError("--sequence-mode pick-place-goal requires --problem-file")
    if not problem_file.exists():
        raise FileNotFoundError(f"PDDL problem file does not exist: {problem_file}")

    text = problem_file.read_text()
    goal_start = text.lower().find("(:goal")
    goal_text = text[goal_start:] if goal_start >= 0 else text
    placements = re.findall(
        r"\(\s*in\s+(object\d+)\s+(container\d+)\s*\)",
        goal_text,
        flags=re.IGNORECASE,
    )
    unique = sorted(
        {(obj.lower(), container.lower()) for obj, container in placements},
        key=lambda item: (_object_sort_key(item[0]), _object_sort_key(item[1])),
    )
    return unique


def parse_goal_holdings(problem_file: Path) -> List[str]:
    """
    Extract goal predicates like (holding object0) from a PDDL problem.

    These map to a single pick primitive in the curriculum sequence.
    """
    if problem_file is None:
        raise ValueError("--sequence-mode pick-place-goal requires --problem-file")
    if not problem_file.exists():
        raise FileNotFoundError(f"PDDL problem file does not exist: {problem_file}")

    text = problem_file.read_text()
    goal_start = text.lower().find("(:goal")
    goal_text = text[goal_start:] if goal_start >= 0 else text
    holdings = re.findall(
        r"\(\s*holding\s+(object\d+)\s*\)",
        goal_text,
        flags=re.IGNORECASE,
    )
    return sorted({obj.lower() for obj in holdings}, key=_object_sort_key)


def scripted_pick_place_sequence(problem_file: Path) -> List[str]:
    holdings = parse_goal_holdings(problem_file)
    placements = parse_goal_placements(problem_file)

    if not holdings and not placements:
        raise ValueError(
            "No supported goal predicates were found in "
            f"{problem_file}. Supported curriculum goals are "
            "'(holding object0)' and '(in object0 container0)'."
        )

    sequence = []
    placed_objects = {obj for obj, _container in placements}
    for obj in holdings:
        if obj in placed_objects:
            raise ValueError(
                f"{problem_file} asks for both '(holding {obj})' and "
                f"'(in {obj} container...)'. Those final goals conflict."
            )
        sequence.append(f"(cluttered_pick {obj})")
    for obj, container in placements:
        sequence.append(f"(cluttered_pick {obj})")
        sequence.append(f"(place_sequence {obj} {container})")
    return sequence


def validate_sequence_actions(sequence: List[str], source: str) -> None:
    """Fail before sampling if a symbolic plan references an unavailable skill."""
    action_names = {parse_action_name(action) for action in sequence}
    unsupported = sorted(action_names - SUPPORTED_SEQUENCE_ACTIONS)
    if unsupported:
        raise ValueError(
            f"{source} produced unsupported sequence action(s): {unsupported}. "
            "The continuous sequence pipeline currently supports "
            f"{sorted(SUPPORTED_SEQUENCE_ACTIONS)}."
        )


def lama_pick_place_sequence(
    domain_file: Path,
    problem_file: Path,
    planner_cmd: Optional[str],
    alias: str,
    plan_file: Optional[Path],
    timeout: Optional[float],
) -> List[str]:
    """Run LAMA and return its grounded actions in pipeline string format."""
    if domain_file is None:
        raise ValueError("--symbolic-planner lama requires --domain-file")
    if problem_file is None:
        raise ValueError("--symbolic-planner lama requires --problem-file")

    result = run_lama_planner(
        domain_file=domain_file,
        problem_file=problem_file,
        planner_cmd=planner_cmd,
        alias=alias,
        plan_file=plan_file,
        timeout=timeout,
    )
    sequence = [str(action) for action in result.actions]
    if not sequence:
        raise ValueError(
            "LAMA returned an empty plan. The sequence dataset pipeline needs "
            "at least one symbolic skill."
        )
    validate_sequence_actions(sequence, "LAMA")
    print(f"[Sequence] LAMA plan file: {result.plan_file}", flush=True)
    return sequence


def print_sequence_dry_run(
    sequence: List[str],
    primitive_steps: int,
    primitive_action_steps: Dict[str, int],
    problem_file: Path,
    symbolic_planner: str,
) -> None:
    step_counts = [
        int(primitive_action_steps.get(parse_action_name(action), primitive_steps))
        for action in sequence
    ]
    total_steps = sum(step_counts)
    holdings = parse_goal_holdings(problem_file)
    placements = parse_goal_placements(problem_file)

    print("\n" + "=" * 80)
    print(f"[Sequence] Dry run: {symbolic_planner} curriculum plan")
    print("=" * 80)
    print(f"[Sequence] Problem file: {problem_file}")
    print("\n[Sequence] Goal holdings:")
    if holdings:
        for obj in holdings:
            print(f"  {obj}")
    else:
        print("  none")

    print("\n[Sequence] Goal placements:")
    if placements:
        for obj, container in placements:
            print(f"  {obj} -> {container}")
    else:
        print("  none")

    print(f"\n[Sequence] {symbolic_planner.upper()} primitive sequence:")
    for idx, (action, steps) in enumerate(zip(sequence, step_counts), start=1):
        print(f"  {idx}. {action} [{steps} steps]")

    print("\n[Sequence] Step budget:")
    print(f"  primitive_steps = {primitive_steps}")
    print(f"  action_overrides = {primitive_action_steps}")
    print(f"  num_primitives  = {len(sequence)}")
    print(f"  total_steps     = {total_steps}")
    print("=" * 80)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Generate a full SCRL demonstration PKL from a PDDL action/problem."
    )
    parser.add_argument(
        "--stop-after",
        choices=["sampling", "planning", "pkl", "eval-goals", "training"],
        default=None,
        help=(
            "Stop the wrapper after a named pipeline stage. This is cleaner than "
            "combining --skip-* flags when you only want to inspect an intermediate file."
        ),
    )

    # Sequence options.
    parser.add_argument(
        "--sequence-mode",
        choices=["none", "pick-place-goal"],
        default="none",
        help=(
            "Script a multi-primitive sequence from the PDDL goal. "
            "pick-place-goal maps each (in objectX containerY) goal to "
            "(cluttered_pick objectX) then (place_sequence objectX containerY)."
        ),
    )
    parser.add_argument(
        "--symbolic-planner",
        choices=["scripted", "lama"],
        default="scripted",
        help=(
            "How to obtain sequence actions. 'scripted' preserves the existing "
            "goal-to-skill mapping; 'lama' runs Fast Downward on the domain/problem."
        ),
    )
    parser.add_argument(
        "--lama-planner-cmd",
        default=None,
        help="Path to fast-downward.py/fast-downward; auto-detected if omitted.",
    )
    parser.add_argument(
        "--lama-alias",
        default=DEFAULT_LAMA_ALIAS,
        help=f"Fast Downward alias used by LAMA. Default: {DEFAULT_LAMA_ALIAS}.",
    )
    parser.add_argument(
        "--lama-plan-file",
        type=Path,
        default=None,
        help="Optional sas_plan output path.",
    )
    parser.add_argument(
        "--lama-timeout",
        type=float,
        default=None,
        help="Optional LAMA timeout in seconds.",
    )
    parser.add_argument(
        "--primitive-steps",
        type=int,
        default=75,
        help="Number of steps allocated to each primitive in sequence mode.",
    )
    parser.add_argument("--align-steps", type=int, default=None)
    parser.add_argument("--pick-steps", type=int, default=None)
    parser.add_argument("--move-align-steps", type=int, default=None)
    parser.add_argument("--place-steps", type=int, default=None)
    parser.add_argument(
        "--sequence-target-trajectories",
        type=int,
        default=None,
        help="Future sequence mode: number of full multi-primitive trajectories to generate.",
    )
    parser.add_argument(
        "--dry-run-sequence",
        action="store_true",
        help="Only print the scripted sequence and total step budget; do not sample or plan.",
    )

    # Sampling options.
    parser.add_argument("--action", default=None, help="Grounded PDDL action, e.g. '(cluttered_pick object0)'.")
    parser.add_argument("--problem-file", type=Path, default=None, help="PDDL problem file.")
    parser.add_argument("--domain-file", type=Path, default=None, help="Optional PDDL domain file.")
    parser.add_argument("--num-objects", type=int, default=None, help="Override object count.")
    parser.add_argument("--num-samples", type=int, default=None, help="Number of sampled start/goal pairs.")
    parser.add_argument(
        "--target-policy",
        choices=["fixed", "random", "highest-y"],
        default="fixed",
        help="Target selection policy for sampler.",
    )
    parser.add_argument(
        "--focused-sample-mode",
        choices=["none", "align_z_descent", "align_xy"],
        default="none",
        help="Focused sampler mode.",
    )
    parser.add_argument("--focused-sample-fraction", type=float, default=0.0)
    parser.add_argument("--descriptor-mix", action="append", default=[], help="Sampler descriptor mix, e.g. align_xy=0.5.")
    parser.add_argument("--paired-align-xy-z", action="store_true")
    parser.add_argument(
        "--align-goal-z-jitter",
        type=float,
        default=0.005,
        help="Aligned-goal Z variation around the nominal target in meters.",
    )
    parser.add_argument(
        "--sample-json",
        type=Path,
        default=None,
        help="Optional path to copy the sampler JSON to after sampling.",
    )
    parser.add_argument(
        "--skip-sampling",
        action="store_true",
        help="Reuse --sample-json instead of running training_descriptor_sampler.py.",
    )

    # Planning options.
    parser.add_argument("--trajectory-json", type=Path, default=None, help="Trajectory JSON output path.")
    parser.add_argument(
        "--scene-xml",
        type=str,
        default="simple_scene.xml",
        help="MuJoCo scene XML used by planning, conversion, eval goals, and optional training.",
    )
    parser.add_argument("--num-steps", type=int, default=None, help="Fixed waypoint count.")
    parser.add_argument("--target-trajectories", type=int, default=None, help="Stop after this many planned trajectories.")
    parser.add_argument("--target-descriptor-count", action="append", default=[])
    parser.add_argument("--descriptor-num-steps", action="append", default=[])
    parser.add_argument("--descriptor-active-steps", action="append", default=[])
    parser.add_argument("--descriptor-controller-mode", action="append", default=[])
    parser.add_argument("--controller-lift-gain", type=float, default=6.0)
    parser.add_argument("--controller-base-gain", type=float, default=6.0)
    parser.add_argument("--controller-arm-gain", type=float, default=6.0)
    parser.add_argument("--controller-goal-tolerance", type=float, default=5e-3)
    parser.add_argument(
        "--cluttered-pick-approach-mode",
        choices=["staged_xy_then_z", "direct"],
        default="staged_xy_then_z",
    )
    parser.add_argument(
        "--rrt-timeout",
        type=float,
        default=30.0,
        help="Maximum wall-clock seconds for each RRT planning call.",
    )
    parser.add_argument("--debug-rrt-failures", action="store_true")
    parser.add_argument("--skip-planning", action="store_true", help="Reuse --trajectory-json instead of planning.")

    # PKL conversion options.
    parser.add_argument("--output-pkl", type=Path, default=None, help="Final PKL output path.")
    parser.add_argument("--imsize", type=int, default=48)
    parser.add_argument("--camera-name", default="left_front_view")
    parser.add_argument("--image-mode", choices=["rgb", "depth", "pointcloud"], default="rgb")
    parser.add_argument(
        "--observation-format",
        choices=[
            "state", "image", "pointcloud", "object_pointcloud",
            "fused_object_pointcloud",
        ],
        default="image",
        help=(
            "Saved observation format. Use 'state' for normalized simulator "
            "state, keep 'image' for normal RGB/depth; use "
            "'pointcloud' for scene-level PointNet, 'object_pointcloud' for "
            "object-centric PointNet slots, and 'fused_object_pointcloud' "
            "for RGB plus object slots."
        ),
    )
    parser.add_argument(
        "--pointcloud-num-points",
        type=int,
        default=None,
        help=(
            "Scene points or points per object slot. Defaults to 2048 for "
            "scene clouds and 128 for object-centric clouds."
        ),
    )
    parser.add_argument(
        "--pointcloud-num-slots",
        type=int,
        default=None,
        help=(
            "Fixed object-centric slot cap including container and gripper. "
            "Defaults to --num-objects + 2."
        ),
    )
    parser.add_argument(
        "--pointcloud-no-rgb",
        action="store_true",
        help="Use XYZ-only point clouds instead of XYZRGB.",
    )
    parser.add_argument(
        "--object-pointcloud-sampling",
        choices=["uniform", "farthest"],
        default="farthest",
        help="Downsampling method for each object-centric point-cloud slot.",
    )
    parser.add_argument(
        "--pointcloud-source",
        choices=["camera", "radar"],
        default="camera",
        help="Point-cloud source for pointcloud/object_pointcloud observations.",
    )
    parser.add_argument("--radar-site", default="left_front_radar")
    parser.add_argument("--radar-rows", type=int, default=128)
    parser.add_argument("--radar-cols", type=int, default=128)
    parser.add_argument("--radar-fovy", type=float, default=None)
    parser.add_argument(
        "--radar-color-source",
        choices=["geom", "renderer"],
        default="geom",
        help="RGB source for radar point clouds.",
    )
    parser.add_argument("--depth-min", type=float, default=0.5)
    parser.add_argument("--depth-max", type=float, default=3.0)
    parser.add_argument("--num-workers", type=int, default=1)
    parser.add_argument("--no-final-hold", action="store_true")
    parser.add_argument(
        "--extend-final-hold-to",
        type=int,
        default=None,
        metavar="NUM_TRANSITIONS",
        help="Repeat the final waypoint until each converted trajectory has this many transitions.",
    )
    parser.add_argument("--no-weld-activation", action="store_true")
    parser.add_argument("--weld-name", default="gripper_object_weld")
    parser.add_argument("--pick-height-threshold", type=float, default=0.85)
    parser.add_argument("--force-action-dim", action="append", default=[])
    parser.add_argument("--force-action-dim-from-step", action="append", default=[])
    parser.add_argument("--force-action-dim-from-attachment", action="append", default=[])
    parser.add_argument("--force-gripper-action", type=float, default=None)
    parser.add_argument("--force-gripper-after-pick-aligned", type=float, default=None)
    parser.add_argument("--pick-aligned-action-offset", type=int, default=0)
    parser.add_argument("--force-gripper-after-place-ready", type=float, default=None)
    parser.add_argument("--place-ready-action-offset", type=int, default=0)
    parser.add_argument("--skip-conversion", action="store_true", help="Stop after writing trajectory JSON.")

    # Eval-goal generation options.
    parser.add_argument("--eval-goals", type=Path, default=None, help="Optional eval_goals.pkl output path.")
    parser.add_argument(
        "--eval-goal-source",
        choices=["auto", "env", "sampled-states", "trajectories", "sampler"],
        default="auto",
        help=(
            "Source for optional eval-goal generation. auto uses sampler for "
            "single-action pipelines and freshly sampled final states for "
            "sequence pipelines."
        ),
    )
    parser.add_argument("--eval-num-goals", type=int, default=500)
    parser.add_argument(
        "--eval-sample-json",
        type=Path,
        default=None,
        help=(
            "Optional sampled-state JSON used for eval-goal generation. In "
            "sequence mode, this stores freshly sampled final sequence goals."
        ),
    )
    parser.add_argument("--eval-action", default=None, help="Optional action override for eval-goal sampler.")
    parser.add_argument("--eval-problem-file", type=Path, default=None)
    parser.add_argument("--eval-domain-file", type=Path, default=None)
    parser.add_argument("--eval-task-stage", default=None)
    parser.add_argument("--eval-target-policy", choices=["fixed", "random", "highest-y"], default=None)
    parser.add_argument("--eval-sample-order", choices=["sequential", "random"], default="sequential")
    parser.add_argument("--eval-seed", type=int, default=0)
    parser.add_argument("--eval-goal-state-key", default="goal_state")
    parser.add_argument(
        "--eval-reset-object-z-policy",
        choices=["auto", "goal", "table", "random-table-outside-container"],
        default="auto",
    )
    parser.add_argument("--mujoco-gl", choices=["auto", "egl", "osmesa", "glfw"], default="auto")

    # Training options.
    parser.add_argument(
        "--run-training",
        action="store_true",
        help="After dataset/eval-goal generation, run SCRL training automatically.",
    )
    parser.add_argument(
        "--train-data-dir",
        type=Path,
        default=REPO_ROOT / "data",
        help="Data directory passed to train_eval_stable_contrastive_rl.py.",
    )
    parser.add_argument("--train-base-log-dir", type=Path, default=None)
    parser.add_argument("--train-name", default=None)
    parser.add_argument("--train-task-stage", default=None)
    parser.add_argument("--train-pretrained-rl-path", default=None)
    parser.add_argument("--train-start-epoch", type=int, default=None)
    parser.add_argument("--train-num-epochs", type=int, default=None)
    parser.add_argument("--train-wandb-group", default=None)
    parser.add_argument("--train-wandb-name", default=None)
    parser.add_argument(
        "--train-arg-binding",
        action="append",
        default=[],
        help=(
            "Additional --arg_binding passed to train_eval_stable_contrastive_rl.py. "
            "Can be repeated, e.g. --train-arg-binding env_kwargs.image_mode=depth."
        ),
    )
    parser.add_argument("--train-local", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--train-gpu", action=argparse.BooleanOptionalAction, default=True)

    args = parser.parse_args()
    args.primitive_action_steps = {
        action: steps
        for action, steps in {
            "align": args.align_steps,
            "pick": args.pick_steps,
            "move_align": args.move_align_steps,
            "place": args.place_steps,
        }.items()
        if steps is not None
    }
    if args.pointcloud_num_points is None:
        args.pointcloud_num_points = (
            128 if args.observation_format in (
                "object_pointcloud", "fused_object_pointcloud") else 2048
        )
    if args.pointcloud_num_slots is None:
        args.pointcloud_num_slots = int(args.num_objects or 1) + 2

    if args.sequence_mode != "none":
        if args.sequence_mode == "pick-place-goal":
            if args.symbolic_planner == "lama":
                sequence = lama_pick_place_sequence(
                    domain_file=args.domain_file,
                    problem_file=args.problem_file,
                    planner_cmd=args.lama_planner_cmd,
                    alias=args.lama_alias,
                    plan_file=args.lama_plan_file,
                    timeout=args.lama_timeout,
                )
            else:
                sequence = scripted_pick_place_sequence(args.problem_file)
                validate_sequence_actions(sequence, "Scripted planner")
        else:
            raise ValueError(f"Unsupported sequence mode: {args.sequence_mode}")

        if args.dry_run_sequence:
            print_sequence_dry_run(
                sequence,
                args.primitive_steps,
                args.primitive_action_steps,
                args.problem_file,
                args.symbolic_planner,
            )
            return

        args.eval_task_stage = resolve_env_task_stage(args.eval_task_stage, sequence)
        args.train_task_stage = resolve_env_task_stage(args.train_task_stage, sequence)

        num_sequences = args.sequence_target_trajectories or args.num_samples
        if num_sequences is None:
            raise ValueError(
                "--sequence-mode requires --sequence-target-trajectories "
                "or --num-samples."
            )

        sample_json = args.sample_json or default_sequence_sample_json(
            args.sequence_mode,
            num_sequences,
        )
        sample_json.parent.mkdir(parents=True, exist_ok=True)

        from pddl_scripts.training_descriptor_sampler import (
            build_pick_place_sequence_samples,
            sequence_boundaries_match,
        )

        data = build_pick_place_sequence_samples(
            sequence_actions=sequence,
            num_sequences=num_sequences,
            problem_file=str(args.problem_file),
            domain_file=str(args.domain_file) if args.domain_file is not None else None,
            num_objects=args.num_objects,
            primitive_steps=args.primitive_steps,
            primitive_action_steps=args.primitive_action_steps,
        )
        data["symbolic_planner"] = args.symbolic_planner
        if args.symbolic_planner == "lama":
            data["lama_alias"] = args.lama_alias

        with open(sample_json, "w") as f:
            json.dump(data, f, indent=2)

        matched = sum(
            1 for sequence_record in data["sequences"]
            if sequence_boundaries_match(sequence_record)
        )

        print("\n" + "=" * 80, flush=True)
        print("[Sequence] Sampled chained primitive states", flush=True)
        print("=" * 80, flush=True)
        print(f"Sequence mode:      {args.sequence_mode}", flush=True)
        print(f"Symbolic planner:   {args.symbolic_planner}", flush=True)
        if args.eval_task_stage is not None:
            print(f"Eval task stage:    {args.eval_task_stage}", flush=True)
        if args.train_task_stage is not None:
            print(f"Train task stage:   {args.train_task_stage}", flush=True)
        print(f"Sequences:          {data['num_sequences']}", flush=True)
        print(f"Objects:            {data['num_objects']}", flush=True)
        print(f"Primitive steps:    {data['primitive_steps']}", flush=True)
        print(f"Primitives/seq:     {len(data['sequence_actions'])}", flush=True)
        print(f"Steps/seq:          {data['sequences'][0]['num_steps']}", flush=True)
        print(f"Boundary matches:   {matched}/{data['num_sequences']}", flush=True)
        print(f"Sample JSON:        {sample_json}", flush=True)
        print("=" * 80, flush=True)
        if maybe_stop_after(args, "sampling", f"sample JSON written to {sample_json}"):
            return

        planned_sequence_target = (
            args.target_trajectories
            if args.target_trajectories is not None
            else args.sequence_target_trajectories
        )

        trajectory_json = args.trajectory_json or default_sequence_trajectory_json(
            args.sequence_mode,
            planned_sequence_target,
            num_sequences,
        )

        if args.skip_planning:
            if args.trajectory_json is None:
                raise ValueError("--skip-planning requires --trajectory-json")
            if not trajectory_json.exists():
                raise FileNotFoundError(f"--trajectory-json does not exist: {trajectory_json}")
            print(f"[Pipeline] Reusing sequence trajectory JSON: {trajectory_json}", flush=True)
        else:
            trajectory_json.parent.mkdir(parents=True, exist_ok=True)
            planner_cmd = [
                sys.executable,
                "pddl_scripts/trajectory_motion_planner.py",
                "--input",
                str(sample_json),
                "--output",
                str(trajectory_json),
                "--scene-xml",
                args.scene_xml,
                "--controller-lift-gain",
                str(args.controller_lift_gain),
                "--controller-base-gain",
                str(args.controller_base_gain),
                "--controller-arm-gain",
                str(args.controller_arm_gain),
                "--controller-goal-tolerance",
                str(args.controller_goal_tolerance),
                "--cluttered-pick-approach-mode",
                args.cluttered_pick_approach_mode,
                "--rrt-timeout",
                str(args.rrt_timeout),
            ]
            add_optional(planner_cmd, "--num-steps", args.num_steps)
            add_optional(planner_cmd, "--target-trajectories", planned_sequence_target)
            add_repeated(planner_cmd, "--descriptor-num-steps", args.descriptor_num_steps)
            add_repeated(planner_cmd, "--descriptor-active-steps", args.descriptor_active_steps)
            add_repeated(planner_cmd, "--descriptor-controller-mode", args.descriptor_controller_mode)
            if args.target_descriptor_count:
                raise ValueError(
                    "--target-descriptor-count is not supported for sequence mode. "
                    "Use --target-trajectories to request full sequence trajectories."
                )
            if args.debug_rrt_failures:
                planner_cmd.append("--debug-rrt-failures")

            run_checked(planner_cmd, "2/3 Planning chained sequence trajectories")

            if not trajectory_json.exists():
                raise FileNotFoundError(
                    "Motion planner finished, but expected output was not found: "
                    f"{trajectory_json}"
                )
        if maybe_stop_after(args, "planning", f"trajectory JSON written to {trajectory_json}"):
            return

        if args.skip_conversion or args.output_pkl is None:
            if args.run_training:
                raise ValueError("--run-training requires PKL conversion; do not use --skip-conversion")
            if args.eval_goals is not None:
                eval_source = (
                    "sampled-states"
                    if args.eval_goal_source == "auto"
                    else args.eval_goal_source
                )
                eval_input_json = None
                if eval_source == "trajectories":
                    eval_input_json = trajectory_json
                elif eval_source == "sampled-states":
                    eval_input_json = args.eval_sample_json or default_sequence_eval_sample_json(
                        args.sequence_mode,
                        args.eval_num_goals,
                    )
                    write_sequence_eval_sample_json(
                        args=args,
                        sequence=sequence,
                        build_pick_place_sequence_samples=build_pick_place_sequence_samples,
                        path=eval_input_json,
                    )
                elif eval_source == "sampler":
                    raise ValueError(
                        "--eval-goal-source sampler is not supported for sequence mode. "
                        "Use auto/sampled-states for freshly sampled final sequence goals."
                    )
                eval_cmd = build_eval_goal_command(
                    args,
                    source=eval_source,
                    input_json=eval_input_json,
                    default_action=None,
                    default_problem_file=args.problem_file,
                    default_domain_file=args.domain_file,
                )
                args.eval_goals.parent.mkdir(parents=True, exist_ok=True)
                run_checked(eval_cmd, "4/4 Generating sequence eval goals")
                if maybe_stop_after(args, "eval-goals", f"eval goals written to {args.eval_goals}"):
                    return

            print("\n" + "=" * 80, flush=True)
            print("[Pipeline] Sequence sample + planning complete", flush=True)
            print(f"Sample JSON:     {sample_json}", flush=True)
            print(f"Trajectory JSON: {trajectory_json}", flush=True)
            if args.eval_goals is not None:
                print(f"Eval goals:      {args.eval_goals}", flush=True)
            print(
                "PKL conversion skipped. Pass --output-pkl to continue into "
                "trajectory_json_to_pkl.py after sequence trajectory validation.",
                flush=True,
            )
            print("=" * 80, flush=True)
            return

        args.output_pkl.parent.mkdir(parents=True, exist_ok=True)
        converter_cmd = [
            sys.executable,
            "pddl_scripts/trajectory_json_to_pkl.py",
            "--input",
            str(trajectory_json),
            "--output",
            str(args.output_pkl),
            "--scene-xml",
            args.scene_xml,
            "--num-objects",
            str(args.num_objects or 1),
            "--imsize",
            str(args.imsize),
            "--camera-name",
            args.camera_name,
            "--image-mode",
            args.image_mode,
            "--observation-format",
            args.observation_format,
            "--pointcloud-num-points",
            str(args.pointcloud_num_points),
            "--object-pointcloud-sampling",
            args.object_pointcloud_sampling,
            "--pointcloud-source",
            args.pointcloud_source,
            "--radar-site",
            args.radar_site,
            "--radar-rows",
            str(args.radar_rows),
            "--radar-cols",
            str(args.radar_cols),
            "--radar-color-source",
            args.radar_color_source,
            "--depth-min",
            str(args.depth_min),
            "--depth-max",
            str(args.depth_max),
            "--num-workers",
            str(args.num_workers),
            "--weld-name",
            args.weld_name,
            "--pick-height-threshold",
            str(args.pick_height_threshold),
        ]
        add_optional(converter_cmd, "--pointcloud-num-slots", args.pointcloud_num_slots)
        add_optional(converter_cmd, "--radar-fovy", args.radar_fovy)
        if args.pointcloud_no_rgb:
            converter_cmd.append("--pointcloud-no-rgb")
        add_repeated(converter_cmd, "--force-action-dim", args.force_action_dim)
        add_repeated(converter_cmd, "--force-action-dim-from-step", args.force_action_dim_from_step)
        add_repeated(
            converter_cmd,
            "--force-action-dim-from-attachment",
            args.force_action_dim_from_attachment,
        )
        add_optional(converter_cmd, "--force-gripper-action", args.force_gripper_action)
        add_optional(
            converter_cmd,
            "--force-gripper-after-pick-aligned",
            args.force_gripper_after_pick_aligned,
        )
        converter_cmd.extend(["--pick-aligned-action-offset", str(args.pick_aligned_action_offset)])
        add_optional(
            converter_cmd,
            "--force-gripper-after-place-ready",
            args.force_gripper_after_place_ready,
        )
        converter_cmd.extend(["--place-ready-action-offset", str(args.place_ready_action_offset)])
        add_optional(
            converter_cmd,
            "--extend-final-hold-to",
            args.extend_final_hold_to,
        )
        if args.no_final_hold:
            converter_cmd.append("--no-final-hold")
        if args.no_weld_activation:
            converter_cmd.append("--no-weld-activation")

        run_checked(converter_cmd, "3/3 Converting sequence trajectories to PKL")

        if not args.output_pkl.exists():
            raise FileNotFoundError(
                "Converter finished, but expected PKL was not found: "
                f"{args.output_pkl}"
            )
        if maybe_stop_after(args, "pkl", f"PKL written to {args.output_pkl}"):
            return

        if args.eval_goals is not None:
            eval_source = (
                "sampled-states"
                if args.eval_goal_source == "auto"
                else args.eval_goal_source
            )
            eval_input_json = None
            if eval_source == "trajectories":
                eval_input_json = trajectory_json
            elif eval_source == "sampled-states":
                eval_input_json = args.eval_sample_json or default_sequence_eval_sample_json(
                    args.sequence_mode,
                    args.eval_num_goals,
                )
                write_sequence_eval_sample_json(
                    args=args,
                    sequence=sequence,
                    build_pick_place_sequence_samples=build_pick_place_sequence_samples,
                    path=eval_input_json,
                )
            elif eval_source == "sampler":
                raise ValueError(
                    "--eval-goal-source sampler is not supported for sequence mode. "
                    "Use auto/sampled-states for freshly sampled final sequence goals."
                )
            eval_cmd = build_eval_goal_command(
                args,
                source=eval_source,
                input_json=eval_input_json,
                default_action=None,
                default_problem_file=args.problem_file,
                default_domain_file=args.domain_file,
            )
            args.eval_goals.parent.mkdir(parents=True, exist_ok=True)
            run_checked(eval_cmd, "4/4 Generating sequence eval goals")
            if maybe_stop_after(args, "eval-goals", f"eval goals written to {args.eval_goals}"):
                return

        if args.run_training:
            train_cmd = build_training_command(args)
            run_checked(train_cmd, "5/5 Training SCRL policy")
            if maybe_stop_after(args, "training", f"training launched with log dir {args.train_base_log_dir}"):
                return

        print("\n" + "=" * 80, flush=True)
        print("[Pipeline] Sequence pipeline complete", flush=True)
        print(f"Sample JSON:     {sample_json}", flush=True)
        print(f"Trajectory JSON: {trajectory_json}", flush=True)
        print(f"Output PKL:      {args.output_pkl}", flush=True)
        if args.eval_goals is not None:
            print(f"Eval goals:      {args.eval_goals}", flush=True)
        if args.run_training:
            print(f"Training log dir:{args.train_base_log_dir}", flush=True)
        print("=" * 80, flush=True)
        return

    if args.action is None:
        raise ValueError("--action is required unless --sequence-mode is used.")
    if args.num_samples is None:
        raise ValueError("--num-samples is required unless --sequence-mode is used.")
    if args.output_pkl is None:
        raise ValueError("--output-pkl is required unless --sequence-mode --dry-run-sequence is used.")

    action_name = parse_action_name(args.action)
    produced_sample_json = default_sample_json(action_name, args.num_samples)
    sample_json = args.sample_json or produced_sample_json
    trajectory_json = args.trajectory_json or default_trajectory_json(
        action_name,
        args.target_trajectories,
        args.num_samples,
    )

    if args.skip_sampling:
        if args.sample_json is None:
            raise ValueError("--skip-sampling requires --sample-json")
        if not sample_json.exists():
            raise FileNotFoundError(f"--sample-json does not exist: {sample_json}")
        print(f"[Pipeline] Reusing sampled JSON: {sample_json}", flush=True)
    else:
        sampler_cmd = [
            sys.executable,
            "pddl_scripts/training_descriptor_sampler.py",
            "--action",
            args.action,
            "--num-samples",
            str(args.num_samples),
            "--target-policy",
            args.target_policy,
            "--focused-sample-mode",
            args.focused_sample_mode,
            "--focused-sample-fraction",
            str(args.focused_sample_fraction),
            "--align-goal-z-jitter",
            str(args.align_goal_z_jitter),
        ]
        add_optional(sampler_cmd, "--problem-file", args.problem_file)
        add_optional(sampler_cmd, "--domain-file", args.domain_file)
        add_optional(sampler_cmd, "--num-objects", args.num_objects)
        add_repeated(sampler_cmd, "--descriptor-mix", args.descriptor_mix)
        if args.paired_align_xy_z:
            sampler_cmd.append("--paired-align-xy-z")

        run_checked(sampler_cmd, "1/3 Sampling descriptor states")

        if not produced_sample_json.exists():
            raise FileNotFoundError(
                "Sampler finished, but expected output was not found: "
                f"{produced_sample_json}"
            )
        if sample_json != produced_sample_json:
            sample_json.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(produced_sample_json, sample_json)
            print(f"[Pipeline] Copied sampled JSON to {sample_json}", flush=True)
    if maybe_stop_after(args, "sampling", f"sample JSON written to {sample_json}"):
        return

    if args.skip_planning:
        if args.trajectory_json is None:
            raise ValueError("--skip-planning requires --trajectory-json")
        if not trajectory_json.exists():
            raise FileNotFoundError(f"--trajectory-json does not exist: {trajectory_json}")
        print(f"[Pipeline] Reusing trajectory JSON: {trajectory_json}", flush=True)
    else:
        trajectory_json.parent.mkdir(parents=True, exist_ok=True)
        planner_cmd = [
            sys.executable,
            "pddl_scripts/trajectory_motion_planner.py",
            "--input",
            str(sample_json),
            "--output",
            str(trajectory_json),
            "--scene-xml",
            args.scene_xml,
            "--controller-lift-gain",
            str(args.controller_lift_gain),
            "--controller-base-gain",
            str(args.controller_base_gain),
            "--controller-arm-gain",
            str(args.controller_arm_gain),
            "--controller-goal-tolerance",
            str(args.controller_goal_tolerance),
            "--cluttered-pick-approach-mode",
            args.cluttered_pick_approach_mode,
            "--rrt-timeout",
            str(args.rrt_timeout),
        ]
        add_optional(planner_cmd, "--num-steps", args.num_steps)
        add_optional(planner_cmd, "--target-trajectories", args.target_trajectories)
        add_repeated(planner_cmd, "--target-descriptor-count", args.target_descriptor_count)
        add_repeated(planner_cmd, "--descriptor-num-steps", args.descriptor_num_steps)
        add_repeated(planner_cmd, "--descriptor-active-steps", args.descriptor_active_steps)
        add_repeated(planner_cmd, "--descriptor-controller-mode", args.descriptor_controller_mode)
        if args.debug_rrt_failures:
            planner_cmd.append("--debug-rrt-failures")

        run_checked(planner_cmd, "2/3 Planning MuJoCo trajectories")

        if not trajectory_json.exists():
            raise FileNotFoundError(
            "Motion planner finished, but expected output was not found: "
            f"{trajectory_json}"
        )
    if maybe_stop_after(args, "planning", f"trajectory JSON written to {trajectory_json}"):
        return

    if args.skip_conversion:
        if args.run_training:
            raise ValueError("--run-training requires PKL conversion; do not use --skip-conversion")
        if args.eval_goals is not None:
            eval_source = (
                "sampler"
                if args.eval_goal_source == "auto"
                else args.eval_goal_source
            )
            eval_input_json = None
            if eval_source == "trajectories":
                eval_input_json = trajectory_json
            elif eval_source == "sampled-states":
                eval_input_json = sample_json
            eval_cmd = build_eval_goal_command(
                args,
                source=eval_source,
                input_json=eval_input_json,
                default_action=args.action,
                default_problem_file=args.problem_file,
                default_domain_file=args.domain_file,
            )
            args.eval_goals.parent.mkdir(parents=True, exist_ok=True)
            run_checked(eval_cmd, "4/4 Generating eval goals")
            if maybe_stop_after(args, "eval-goals", f"eval goals written to {args.eval_goals}"):
                return
        print("[Pipeline] Skipping PKL conversion as requested.", flush=True)
        print(f"[Pipeline] Trajectory JSON: {trajectory_json}", flush=True)
        if args.eval_goals is not None:
            print(f"[Pipeline] Eval goals: {args.eval_goals}", flush=True)
        return

    args.output_pkl.parent.mkdir(parents=True, exist_ok=True)
    converter_cmd = [
        sys.executable,
        "pddl_scripts/trajectory_json_to_pkl.py",
        "--input",
        str(trajectory_json),
        "--output",
        str(args.output_pkl),
        "--scene-xml",
        args.scene_xml,
        "--num-objects",
        str(args.num_objects or 1),
        "--imsize",
        str(args.imsize),
        "--camera-name",
        args.camera_name,
        "--image-mode",
        args.image_mode,
        "--observation-format",
        args.observation_format,
        "--pointcloud-num-points",
        str(args.pointcloud_num_points),
        "--object-pointcloud-sampling",
        args.object_pointcloud_sampling,
        "--pointcloud-source",
        args.pointcloud_source,
        "--radar-site",
        args.radar_site,
        "--radar-rows",
        str(args.radar_rows),
        "--radar-cols",
        str(args.radar_cols),
        "--radar-color-source",
        args.radar_color_source,
        "--depth-min",
        str(args.depth_min),
        "--depth-max",
        str(args.depth_max),
        "--num-workers",
        str(args.num_workers),
        "--weld-name",
        args.weld_name,
        "--pick-height-threshold",
        str(args.pick_height_threshold),
    ]
    add_optional(converter_cmd, "--pointcloud-num-slots", args.pointcloud_num_slots)
    add_optional(converter_cmd, "--radar-fovy", args.radar_fovy)
    if args.pointcloud_no_rgb:
        converter_cmd.append("--pointcloud-no-rgb")
    add_repeated(converter_cmd, "--force-action-dim", args.force_action_dim)
    add_repeated(converter_cmd, "--force-action-dim-from-step", args.force_action_dim_from_step)
    add_repeated(
        converter_cmd,
        "--force-action-dim-from-attachment",
        args.force_action_dim_from_attachment,
    )
    add_optional(converter_cmd, "--force-gripper-action", args.force_gripper_action)
    add_optional(
        converter_cmd,
        "--force-gripper-after-pick-aligned",
        args.force_gripper_after_pick_aligned,
    )
    converter_cmd.extend(["--pick-aligned-action-offset", str(args.pick_aligned_action_offset)])
    add_optional(
        converter_cmd,
        "--force-gripper-after-place-ready",
        args.force_gripper_after_place_ready,
    )
    converter_cmd.extend(["--place-ready-action-offset", str(args.place_ready_action_offset)])
    add_optional(
        converter_cmd,
        "--extend-final-hold-to",
        args.extend_final_hold_to,
    )
    if args.no_final_hold:
        converter_cmd.append("--no-final-hold")
    if args.no_weld_activation:
        converter_cmd.append("--no-weld-activation")

    run_checked(converter_cmd, "3/3 Converting trajectories to PKL")

    if not args.output_pkl.exists():
        raise FileNotFoundError(
        "Converter finished, but expected PKL was not found: "
        f"{args.output_pkl}"
    )
    if maybe_stop_after(args, "pkl", f"PKL written to {args.output_pkl}"):
        return

    if args.eval_goals is not None:
        eval_source = (
            "sampler"
            if args.eval_goal_source == "auto"
            else args.eval_goal_source
        )
        eval_input_json = None
        if eval_source == "trajectories":
            eval_input_json = trajectory_json
        elif eval_source == "sampled-states":
            eval_input_json = sample_json
        eval_cmd = build_eval_goal_command(
            args,
            source=eval_source,
            input_json=eval_input_json,
            default_action=args.action,
            default_problem_file=args.problem_file,
            default_domain_file=args.domain_file,
        )
        args.eval_goals.parent.mkdir(parents=True, exist_ok=True)
        run_checked(eval_cmd, "4/4 Generating eval goals")
        if maybe_stop_after(args, "eval-goals", f"eval goals written to {args.eval_goals}"):
            return

    if args.run_training:
        train_cmd = build_training_command(args)
        run_checked(train_cmd, "5/5 Training SCRL policy")
        if maybe_stop_after(args, "training", f"training launched with log dir {args.train_base_log_dir}"):
            return

    print("\n" + "=" * 80, flush=True)
    print("[Pipeline] Complete", flush=True)
    print(f"Sample JSON:     {sample_json}", flush=True)
    print(f"Trajectory JSON: {trajectory_json}", flush=True)
    print(f"Output PKL:      {args.output_pkl}", flush=True)
    if args.eval_goals is not None:
        print(f"Eval goals:      {args.eval_goals}", flush=True)
    if args.run_training:
        print(f"Training log dir:{args.train_base_log_dir}", flush=True)
    print("=" * 80, flush=True)


if __name__ == "__main__":
    main()
