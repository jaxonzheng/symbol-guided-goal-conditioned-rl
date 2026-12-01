#!/usr/bin/env python3
"""Aggregate full-task symbolic deployment episodes by evaluation condition."""

from __future__ import annotations

import argparse
from collections import defaultdict
import csv
import json
from pathlib import Path


PRIMITIVES = ("align", "pick", "move_align", "place")


def _condition_key(episode: dict, path: Path):
    metadata = episode.get("batch_metadata", {})
    configuration = metadata.get("configuration")
    replanning = metadata.get("replanning")
    if configuration and replanning:
        return configuration, replanning

    relative_parts = path.parts
    if len(relative_parts) >= 3:
        return relative_parts[-3], relative_parts[-2]
    raise ValueError(f"Cannot infer condition from {path}")


def summarize_episodes(episodes):
    grouped = defaultdict(list)
    for path, episode in episodes:
        grouped[_condition_key(episode, path)].append(episode)

    summaries = []
    for (configuration, replanning), items in sorted(grouped.items()):
        primitive_attempts = {
            name: {"attempts": 0, "successes": 0, "episodes_attempted": 0,
                   "episodes_with_success": 0}
            for name in PRIMITIVES
        }
        total_replans = 0
        replanned_episodes = 0
        completed = 0
        failure_reasons = defaultdict(int)

        for episode in items:
            completed += bool(episode.get("plan_completed"))
            replans = int(episode.get("replan_count", 0))
            total_replans += replans
            replanned_episodes += replans > 0
            failure_reasons[str(episode.get("failure_reason"))] += 1

            actions_by_name = defaultdict(list)
            for record in episode.get("actions", []):
                action_name = str(record.get("action", "")).lstrip("(").split(maxsplit=1)[0]
                if action_name in primitive_attempts:
                    actions_by_name[action_name].append(bool(record.get("success")))
            for action_name, outcomes in actions_by_name.items():
                stats = primitive_attempts[action_name]
                stats["attempts"] += len(outcomes)
                stats["successes"] += sum(outcomes)
                stats["episodes_attempted"] += 1
                stats["episodes_with_success"] += any(outcomes)

        episode_count = len(items)
        for stats in primitive_attempts.values():
            stats["attempt_success_rate"] = (
                stats["successes"] / stats["attempts"] if stats["attempts"] else None
            )
            stats["episode_success_rate_when_attempted"] = (
                stats["episodes_with_success"] / stats["episodes_attempted"]
                if stats["episodes_attempted"] else None
            )

        summaries.append({
            "configuration": configuration,
            "replanning": replanning,
            "episodes": episode_count,
            "full_plan_completions": completed,
            "full_plan_completion_rate": completed / episode_count,
            "total_replanning_events": total_replans,
            "mean_replanning_events": total_replans / episode_count,
            "episodes_with_replanning": replanned_episodes,
            "primitive_metrics": primitive_attempts,
            "failure_reasons": dict(sorted(failure_reasons.items())),
        })
    return summaries


def write_csv(summaries, path: Path):
    fields = [
        "configuration", "replanning", "episodes", "full_plan_completions",
        "full_plan_completion_rate", "total_replanning_events",
        "mean_replanning_events", "episodes_with_replanning",
    ]
    for primitive in PRIMITIVES:
        fields.extend([
            f"{primitive}_attempts", f"{primitive}_successes",
            f"{primitive}_attempt_success_rate", f"{primitive}_episodes_attempted",
            f"{primitive}_episodes_with_success",
            f"{primitive}_episode_success_rate_when_attempted",
        ])
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for summary in summaries:
            row = {key: summary[key] for key in fields[:8]}
            for primitive, metrics in summary["primitive_metrics"].items():
                for key, value in metrics.items():
                    row[f"{primitive}_{key}"] = value
            writer.writerow(row)


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-root", type=Path, required=True)
    parser.add_argument("--output-json", type=Path, required=True)
    parser.add_argument("--output-csv", type=Path, required=True)
    return parser.parse_args()


def main():
    args = parse_args()
    episodes = []
    for path in sorted(args.input_root.glob("*/*/seed_*.json")):
        episodes.append((path, json.loads(path.read_text())))
    if not episodes:
        raise SystemExit(f"No episode JSON files found under {args.input_root}")

    summaries = summarize_episodes(episodes)
    args.output_json.parent.mkdir(parents=True, exist_ok=True)
    args.output_csv.parent.mkdir(parents=True, exist_ok=True)
    args.output_json.write_text(json.dumps(summaries, indent=2, sort_keys=True) + "\n")
    write_csv(summaries, args.output_csv)
    print(json.dumps(summaries, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
