#!/usr/bin/env python3
"""Print a compact table for the most useful training progress.csv columns."""
"""python scripts/summarize_progress.py sbatch/slurm_train_logs/2755698/experiments/train_eval_stable_contrastive_rl/run0/id0/progress.csv --last 20"""

import argparse
import csv
from pathlib import Path


DEFAULT_COLUMNS = [
    ("epoch", "epoch", "int"),
    ("trainer/num train calls", "train_calls", "int"),
    ("eval/state_desired_goal/final/align_success Mean", "succ", "float"),
    ("eval/state_desired_goal/final/x_aligned Mean", "x_ok", "float"),
    ("eval/state_desired_goal/final/in_front Mean", "front_ok", "float"),
    ("eval/state_desired_goal/final/z_aligned Mean", "z_ok", "float"),
    ("eval/state_desired_goal/final/dx_distance Mean", "dx", "float"),
    ("eval/state_desired_goal/final/dy_distance Mean", "dy", "float"),
    ("eval/state_desired_goal/final/dz_distance Mean", "dz", "float"),
    ("eval/state_desired_goal/final/target_dz_error_distance Mean", "dz_err", "float"),
    ("eval/state_desired_goal/final/lift_qpos Mean", "lift", "float"),
    ("eval/state_desired_goal/final/goal_lift_qpos Mean", "goal_lift", "float"),
    ("eval/state_desired_goal/final/lift_error Mean", "lift_err", "float"),
    ("eval/actions/base Mean", "act_base", "float"),
    ("eval/actions/lift Mean", "act_lift", "float"),
    ("eval/actions/arm Mean", "act_arm", "float"),
    ("eval/actions/gripper Mean", "act_grip", "float"),
    ("eval/actions/base final Mean", "act_base_final", "float"),
    ("eval/actions/lift final Mean", "act_lift_final", "float"),
    ("eval/actions/arm final Mean", "act_arm_final", "float"),
    ("eval/actions/gripper final Mean", "act_grip_final", "float"),
]


def format_value(value, kind):
    if value in (None, ""):
        return ""
    try:
        number = float(value)
    except ValueError:
        return value
    if kind == "int":
        return str(int(number))
    return f"{number:.4f}"


def print_table(rows, columns):
    formatted_rows = []
    widths = {label: len(label) for _, label, _ in columns}

    for row in rows:
        formatted = {}
        for key, label, kind in columns:
            value = format_value(row.get(key, ""), kind)
            formatted[label] = value
            widths[label] = max(widths[label], len(value))
        formatted_rows.append(formatted)

    labels = [label for _, label, _ in columns]
    print("  ".join(label.rjust(widths[label]) for label in labels))
    print("  ".join("-" * widths[label] for label in labels))
    for row in formatted_rows:
        print("  ".join(row[label].rjust(widths[label]) for label in labels))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("progress_csv", type=Path)
    parser.add_argument("--last", type=int, default=20, help="Number of final rows to show.")
    args = parser.parse_args()

    with args.progress_csv.open() as f:
        rows = list(csv.DictReader(f))

    if not rows:
        raise SystemExit(f"No rows found in {args.progress_csv}")

    available = set(rows[0].keys())
    columns = [column for column in DEFAULT_COLUMNS if column[0] in available]
    print_table(rows[-args.last:], columns)


if __name__ == "__main__":
    main()
