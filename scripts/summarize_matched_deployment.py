#!/usr/bin/env python3
"""Summarize matched policy-agnostic deployment episode JSON files."""

from __future__ import annotations

import argparse
from collections import Counter
import csv
import json
from pathlib import Path
import statistics


CONTROLLERS = ("scrl", "td3_bc")
STANDALONE = {
    "scrl": {
        "checkpoint": "sbatch/slurm_train_logs/sequence_pick_place_curriculum2_lama_h1200_threshold0p1/4558536/experiments/train_eval_stable_contrastive_rl/run0/id0/best.pt",
        "selection_epoch": 95,
        "metric": "endpoint_curriculum_goal_success",
        "successes": 16,
        "episodes": 25,
        "success_rate": 0.64,
        "criterion": "historical SCRL C2 goal: in(object0,container0) and on-table(object1)",
    },
    "td3_bc": {
        "checkpoint": "sbatch/slurm_train_logs/td3_bc_curriculum2/4926714/model/best",
        "selection_step": 20000,
        "metric": "endpoint_curriculum_goal_success",
        "successes": 4,
        "episodes": 25,
        "success_rate": 0.16,
        "historical_p0_successes": 6,
        "historical_p0_success_rate": 0.24,
        "criterion": "P1: in(object0,container0), on-table(object1), and handempty",
    },
}


def parse_action(text):
    tokens = text.strip()[1:-1].split()
    return (tokens[0], tuple(tokens[1:])) if tokens else ("", ())


def action_records(episode, name, object_name):
    selected = []
    for record in episode.get("actions", []):
        action_name, args = parse_action(record["action"])
        if action_name == name and args and args[0] == object_name:
            selected.append(record)
    return selected


def action_was_reached(episode, records, name, object_name):
    """Include actions selected by the executor before goal construction failed."""
    if records:
        return True
    current = episode.get("current_action")
    if not current:
        return False
    current_name, current_args = parse_action(current)
    return current_name == name and bool(current_args) and current_args[0] == object_name


def any_physical(records, key):
    return any(bool((record.get("physical_diagnostics") or {}).get(key)) for record in records)


def any_symbolic(records):
    return any(bool(record.get("success")) for record in records)


def max_td3_diagnostics(episode):
    diagnostics = [
        record.get("controller_diagnostics") or {}
        for record in episode.get("actions", [])
    ]
    return {
        "td3_action_calls": sum(
            int(item.get("action_calls", 0)) for item in diagnostics
        ),
        "td3_max_abs_normalized_input": max(
            (float(item.get("max_abs_normalized_input", 0.0)) for item in diagnostics),
            default=0.0,
        ),
        "td3_ood_input_calls": sum(
            int(item.get("ood_input_calls", 0)) for item in diagnostics
        ),
        "td3_object1_goal_attachment_normalized": max(
            (
                abs(float((item.get("object1_attachment") or {}).get("goal_normalized") or 0.0))
                for item in diagnostics
            ),
            default=0.0,
        ),
    }


def terminal_stage(episode):
    if episode.get("canonical_full_task_success"):
        return "full_task_success"
    current = episode.get("current_action")
    if current:
        name, args = parse_action(current)
        return f"{name}_{args[0]}" if args else name
    actions = episode.get("actions", [])
    if actions:
        name, args = parse_action(actions[-1]["action"])
        return f"{name}_{args[0]}" if args else name
    return "planning"


def initial_plan(episode):
    """Keep the generated initial plan even if a later replan fails."""
    attempts = episode.get("planning_attempts", [])
    if attempts:
        return attempts[0].get("plan", [])
    return episode.get("plan", [])


def failure_category(episode):
    if episode.get("canonical_full_task_success"):
        return "success"
    reason = episode.get("failure_reason")
    detail = episode.get("failure_detail") or ""
    if "IK failed while constructing the runtime goal" in detail:
        return "shared_goal_construction_error"
    if reason == "planner_error":
        return "planner_replanning_error"
    if reason in {"primitive_timeout", "total_episode_horizon_exhausted"}:
        return "policy_timeout"
    return reason or "unknown"


def stage_status(reached, succeeded):
    if not reached:
        return "not_reached"
    return "success" if succeeded else "failure"


def episode_row(controller, seed, episode, source_path):
    pick0 = action_records(episode, "cluttered_pick", "object0")
    place0 = action_records(episode, "place_sequence", "object0")
    pick1 = action_records(episode, "cluttered_pick", "object1")
    place1 = action_records(episode, "place_sequence", "object1")
    pick0_reached = action_was_reached(
        episode, pick0, "cluttered_pick", "object0"
    )
    place0_reached = action_was_reached(
        episode, place0, "place_sequence", "object0"
    )
    pick1_reached = action_was_reached(
        episode, pick1, "cluttered_pick", "object1"
    )
    place1_reached = action_was_reached(
        episode, place1, "place_sequence", "object1"
    )
    action_steps = [
        {
            "action": record["action"],
            "steps": int(record["steps"]),
            "success": bool(record["success"]),
            "planning_attempt_index": int(record["planning_attempt_index"]),
        }
        for record in episode.get("actions", [])
    ]
    first_physical_grasp = any_physical(pick0, "attachment_observed")
    first_symbolic_pick = any_symbolic(pick0)
    first_placement = any_physical(place0, "placement_observed")
    second_physical_grasp = any_physical(pick1, "attachment_observed")
    second_symbolic_pick = any_symbolic(pick1)
    second_placement = any_physical(place1, "placement_observed")
    category = failure_category(episode)
    infrastructure_error = category in {
        "shared_goal_construction_error",
        "planner_replanning_error",
    }
    row = {
        "controller": controller,
        "seed": seed,
        "source_json": str(source_path),
        "generated_plan": json.dumps(initial_plan(episode)),
        "first_grasp_reached": pick0_reached,
        "first_object_physical_grasp_success": first_physical_grasp,
        "first_object_physical_grasp_status": stage_status(
            pick0_reached, first_physical_grasp
        ),
        "first_object_symbolic_pick_success": first_symbolic_pick,
        "first_object_symbolic_pick_status": stage_status(
            pick0_reached, first_symbolic_pick
        ),
        "first_placement_reached": place0_reached,
        "first_object_placement_success": first_placement,
        "first_object_placement_status": stage_status(
            place0_reached, first_placement
        ),
        "first_object_symbolic_place_success": any_symbolic(place0),
        "reached_object1": pick1_reached or place1_reached,
        "second_grasp_reached": pick1_reached,
        "second_object_physical_grasp_success": second_physical_grasp,
        "second_object_physical_grasp_status": stage_status(
            pick1_reached, second_physical_grasp
        ),
        "second_object_symbolic_pick_success": second_symbolic_pick,
        "second_object_symbolic_pick_status": stage_status(
            pick1_reached, second_symbolic_pick
        ),
        "second_placement_reached": place1_reached,
        "second_object_placement_success": second_placement,
        "second_object_placement_status": stage_status(
            place1_reached, second_placement
        ),
        "second_object_symbolic_place_success": any_symbolic(place1),
        "full_task_success": bool(episode.get("canonical_full_task_success")),
        "terminal_failure_stage": terminal_stage(episode),
        "failure_reason": episode.get("failure_reason"),
        "failure_category": category,
        "infrastructure_error": infrastructure_error,
        "failure_class": (
            "success"
            if episode.get("canonical_full_task_success")
            else "infrastructure"
            if infrastructure_error
            else "controller_or_recovery"
        ),
        "failure_detail": episode.get("failure_detail"),
        "replan_count": int(episode.get("replan_count", 0)),
        "total_execution_steps": int(episode.get("total_steps", 0)),
        "primitive_execution_steps": json.dumps(action_steps),
        "action_attempt_count": len(action_steps),
    }
    row.update(max_td3_diagnostics(episode))
    return row


def rate(successes, denominator):
    return None if denominator == 0 else successes / denominator


def metric(rows, success_key, reached_key=None):
    successful = sum(bool(row[success_key]) for row in rows)
    reached = len(rows) if reached_key is None else sum(bool(row[reached_key]) for row in rows)
    return {
        "successes": successful,
        "overall_denominator": len(rows),
        "overall_rate": rate(successful, len(rows)),
        "conditional_denominator": reached,
        "conditional_rate": rate(successful, reached),
    }


def primitive_step_summary(rows):
    grouped = {}
    for row in rows:
        for record in json.loads(row["primitive_execution_steps"]):
            name, args = parse_action(record["action"])
            key = f"{name}_{args[0]}" if args else name
            grouped.setdefault(key, []).append(record)
    summary = {}
    for key, records in grouped.items():
        values = [int(record["steps"]) for record in records]
        summary[key] = {
            "attempts": len(values),
            "successful_attempts": sum(bool(record["success"]) for record in records),
            "values": values,
            "mean": statistics.fmean(values),
            "median": statistics.median(values),
            "min": min(values),
            "max": max(values),
        }
    return summary


def controller_summary(rows):
    steps = [row["total_execution_steps"] for row in rows]
    replans = [row["replan_count"] for row in rows]
    td3_action_calls = sum(row["td3_action_calls"] for row in rows)
    td3_ood_calls = sum(row["td3_ood_input_calls"] for row in rows)
    return {
        "episodes": len(rows),
        "metrics": {
            "first_object_physical_grasp_success": metric(
                rows, "first_object_physical_grasp_success", "first_grasp_reached"
            ),
            "first_object_symbolic_pick_success": metric(
                rows, "first_object_symbolic_pick_success", "first_grasp_reached"
            ),
            "first_object_placement_success": metric(
                rows, "first_object_placement_success", "first_placement_reached"
            ),
            "reached_object1": metric(
                rows, "reached_object1", "first_object_placement_success"
            ),
            "second_object_physical_grasp_success": metric(
                rows, "second_object_physical_grasp_success", "second_grasp_reached"
            ),
            "second_object_placement_success": metric(
                rows, "second_object_placement_success", "second_placement_reached"
            ),
            "full_task_success": metric(
                rows, "full_task_success", "second_placement_reached"
            ),
        },
        "terminal_stage_counts": dict(Counter(row["terminal_failure_stage"] for row in rows)),
        "failure_reason_counts": dict(Counter(row["failure_reason"] for row in rows)),
        "failure_category_counts": dict(Counter(row["failure_category"] for row in rows)),
        "failure_class_counts": dict(Counter(row["failure_class"] for row in rows)),
        "infrastructure_errors": sum(bool(row["infrastructure_error"]) for row in rows),
        "replans": {
            "values": replans,
            "mean": statistics.fmean(replans),
            "median": statistics.median(replans),
            "total": sum(replans),
        },
        "execution_steps": {
            "values": steps,
            "mean": statistics.fmean(steps),
            "median": statistics.median(steps),
            "min": min(steps),
            "max": max(steps),
        },
        "primitive_execution_steps": primitive_step_summary(rows),
        "td3_normalized_input": {
            "max_abs": max(row["td3_max_abs_normalized_input"] for row in rows),
            "action_calls": td3_action_calls,
            "ood_input_calls": td3_ood_calls,
            "ood_input_rate": rate(td3_ood_calls, td3_action_calls),
        },
    }


def paired_rows(rows):
    by_controller_seed = {
        (row["controller"], row["seed"]): row for row in rows
    }
    paired = []
    seeds = sorted({row["seed"] for row in rows})
    for seed in seeds:
        scrl = by_controller_seed[("scrl", seed)]
        td3 = by_controller_seed[("td3_bc", seed)]
        paired.append({
            "seed": seed,
            "scrl_full_task_success": scrl["full_task_success"],
            "td3_bc_full_task_success": td3["full_task_success"],
            "full_task_outcome": (
                "both_success"
                if scrl["full_task_success"] and td3["full_task_success"]
                else "scrl_only"
                if scrl["full_task_success"]
                else "td3_bc_only"
                if td3["full_task_success"]
                else "both_failure"
            ),
            "scrl_failure_stage": scrl["terminal_failure_stage"],
            "td3_bc_failure_stage": td3["terminal_failure_stage"],
            "scrl_total_execution_steps": scrl["total_execution_steps"],
            "td3_bc_total_execution_steps": td3["total_execution_steps"],
            "execution_step_difference_td3_minus_scrl": (
                td3["total_execution_steps"] - scrl["total_execution_steps"]
            ),
            "scrl_replan_count": scrl["replan_count"],
            "td3_bc_replan_count": td3["replan_count"],
            "replan_difference_td3_minus_scrl": (
                td3["replan_count"] - scrl["replan_count"]
            ),
        })
    return paired


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("result_root", type=Path)
    parser.add_argument("--episodes-per-controller", type=int, default=5)
    args = parser.parse_args()
    rows = []
    missing = []
    for controller in CONTROLLERS:
        for seed in range(args.episodes_per_controller):
            path = args.result_root / controller / f"seed_{seed}" / "result.json"
            if not path.is_file():
                missing.append(str(path))
                continue
            rows.append(episode_row(controller, seed, json.loads(path.read_text()), path))
    if missing:
        raise FileNotFoundError("Missing episode results:\n" + "\n".join(missing))

    csv_path = args.result_root / "episodes.csv"
    with csv_path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

    paired = paired_rows(rows)
    paired_csv_path = args.result_root / "paired_comparison.csv"
    with paired_csv_path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(paired[0]))
        writer.writeheader()
        writer.writerows(paired)

    summary = {
        "evaluation": {
            "seeds": list(range(args.episodes_per_controller)),
            "episodes_per_controller": args.episodes_per_controller,
            "preferred_first_object": 0,
            "primitive_horizon": 600,
            "total_horizon": 2400,
            "max_replans": 3,
            "physical_grasp_definition": "persistent MuJoCo attachment observed at any step of the object's cluttered_pick macro",
            "placement_definition": "in(object,container0) and handempty simultaneously observed at any step of place_sequence",
            "conditional_rate_definition": "successes divided by episodes that attempted the corresponding primitive",
        },
        "standalone_checkpoint_evidence": STANDALONE,
        "controllers": {
            controller: controller_summary(
                [row for row in rows if row["controller"] == controller]
            )
            for controller in CONTROLLERS
        },
        "paired_comparison": {
            "episodes": len(paired),
            "full_task_outcomes": dict(
                Counter(row["full_task_outcome"] for row in paired)
            ),
            "rows": paired,
        },
    }
    summary_path = args.result_root / "summary.json"
    summary_path.write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2))
    print(f"Wrote {csv_path}")
    print(f"Wrote {paired_csv_path}")
    print(f"Wrote {summary_path}")


if __name__ == "__main__":
    main()
