"""Save per-episode first-hit and endpoint curriculum predicate values."""

import csv
import json
import os

import numpy as np


def _as_bool(value):
    array = np.asarray(value)
    return bool(array.reshape(-1)[0]) if array.size else False


def _predicate_keys(paths):
    keys = set()
    for path in paths:
        for info in path.get("env_infos", ()):
            keys.update(
                key for key in info
                if key == "curriculum_goal_success"
                or key.startswith("curriculum_goal_")
            )
    return sorted(keys)


def _column_name(key):
    return key.replace("/", "_").replace("-", "_")


def rows_from_paths(paths):
    """Return one row per episode for all available curriculum predicates."""
    keys = _predicate_keys(paths)
    rows = []
    for episode, path in enumerate(paths):
        infos = list(path.get("env_infos", ()))
        row = {"episode": episode, "steps": len(infos)}
        for key in keys:
            values = [_as_bool(info.get(key, False)) for info in infos]
            first_hit = next(
                (step for step, value in enumerate(values) if value), None
            )
            name = _column_name(key)
            row[f"ever_{name}"] = first_hit is not None
            row[f"first_{name}"] = first_hit
            row[f"final_{name}"] = values[-1] if values else False
        rows.append(row)
    return keys, rows


def summarize_rows(keys, rows):
    episode_count = len(rows)
    summary = {"episodes": episode_count, "predicates": {}}
    for key in keys:
        name = _column_name(key)
        ever_count = sum(bool(row[f"ever_{name}"]) for row in rows)
        final_count = sum(bool(row[f"final_{name}"]) for row in rows)
        summary["predicates"][key] = {
            "ever_count": ever_count,
            "ever_rate": ever_count / episode_count if episode_count else 0.0,
            "final_count": final_count,
            "final_rate": final_count / episode_count if episode_count else 0.0,
        }
    return summary


class CurriculumPathDiagnosticsSaveFunction:
    """Save predicate persistence diagnostics before the collector is cleared."""

    def __init__(self, path_collector, logdir):
        self.path_collector = path_collector
        self.output_dir = os.path.join(logdir, "curriculum_path_diagnostics")

    def __call__(self, algorithm, epoch):
        paths = list(self.path_collector.get_epoch_paths())
        keys, rows = rows_from_paths(paths)
        if not rows or not keys:
            print("WARNING: no curriculum predicate diagnostics were available")
            return

        os.makedirs(self.output_dir, exist_ok=True)
        stem = os.path.join(self.output_dir, f"epoch_{epoch}")
        with open(stem + ".csv", "w", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)

        summary = summarize_rows(keys, rows)
        with open(stem + "_summary.json", "w") as handle:
            json.dump(summary, handle, indent=2)
            handle.write("\n")
        print(
            f"Saved {len(rows)} curriculum path diagnostics to {stem}.csv"
        )
