#!/usr/bin/env python3
"""Summarize flat SCRL and prepare a matched three-controller comparison."""

from __future__ import annotations

import argparse
import csv
import json
import math
from pathlib import Path
from statistics import mean, median
from collections import Counter


METRICS = (
    "object0_physical_grasp",
    "object0_placement",
    "object1_physical_grasp",
    "object1_placement",
    "full_task_success",
)
PLANNER_COLUMNS = {
    "object0_physical_grasp": "first_object_physical_grasp_success",
    "object0_placement": "first_object_placement_success",
    "object1_physical_grasp": "second_object_physical_grasp_success",
    "object1_placement": "second_object_placement_success",
    "full_task_success": "full_task_success",
}


def wilson(successes, total, z=1.959963984540054):
    if total <= 0:
        return None
    p = successes / total
    denominator = 1.0 + z * z / total
    center = (p + z * z / (2.0 * total)) / denominator
    half = z * math.sqrt(p * (1.0 - p) / total + z * z / (4.0 * total * total)) / denominator
    return [max(0.0, center - half), min(1.0, center + half)]


def rate(successes, total):
    return {
        "successes": successes,
        "episodes": total,
        "rate": successes / total if total else None,
        "wilson_95": wilson(successes, total),
    }


def load_flat(root, expected):
    paths = sorted(root.glob("flat_scrl/seed_*/result.json"))
    if len(paths) != expected:
        raise RuntimeError(f"Expected {expected} flat results, found {len(paths)}")
    episodes = [json.loads(path.read_text()) for path in paths]
    seeds = sorted(int(item["seed"]) for item in episodes)
    if seeds != list(range(expected)):
        raise RuntimeError(f"Flat result seeds are incomplete or duplicated: {seeds}")
    return sorted(episodes, key=lambda item: int(item["seed"]))


def write_flat_csv(root, episodes):
    fields = ["controller", "seed", "total_steps"]
    fields += [f"{metric}_{kind}" for metric in METRICS for kind in ("ever", "endpoint")]
    path = root / "flat_episodes.csv"
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for episode in episodes:
            row = {
                "controller": "flat_scrl",
                "seed": episode["seed"],
                "total_steps": episode["total_steps"],
            }
            for metric in METRICS:
                for kind in ("ever", "endpoint"):
                    row[f"{metric}_{kind}"] = bool(episode["metrics"][metric][kind])
            writer.writerow(row)
    return path


def planner_counts(matched_csv):
    rows = list(csv.DictReader(matched_csv.open()))
    output = {}
    for controller in ("scrl", "td3_bc"):
        subset = [row for row in rows if row["controller"] == controller]
        output[controller] = {
            metric: sum(row[column].strip().lower() == "true" for row in subset)
            for metric, column in PLANNER_COLUMNS.items()
        }
    return output


def plot_comparison(root, comparison_rows):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np

    controllers = ("scrl_lama", "td3_bc_lama", "flat_scrl")
    labels = ("SCRL + LAMA", "TD3+BC + LAMA", "Flat SCRL")
    colors = ("#2A9D8F", "#7B61A8", "#D97843")
    stage_labels = (
        "Object 0\ngrasp", "Object 0\nplacement", "Object 1\ngrasp",
        "Object 1\nplacement", "Full-task\nsuccess",
    )
    index = {(row["controller"], row["metric"]): row for row in comparison_rows}
    x = np.arange(len(METRICS), dtype=float)
    width = 0.24
    fig, ax = plt.subplots(figsize=(9.2, 4.8))
    for controller_index, (controller, label, color) in enumerate(zip(controllers, labels, colors)):
        rows = [index[(controller, metric)] for metric in METRICS]
        values = np.array([row["rate"] * 100.0 for row in rows])
        intervals = np.array([row["wilson_95"] for row in rows]) * 100.0
        positions = x + (controller_index - 1) * width
        bars = ax.bar(positions, values, width, label=label, color=color, edgecolor="white")
        ax.errorbar(
            positions,
            values,
            yerr=np.vstack((
                np.maximum(values - intervals[:, 0], 0.0),
                np.maximum(intervals[:, 1] - values, 0.0),
            )),
            fmt="none",
            ecolor="#252525",
            capsize=3,
            linewidth=1.1,
            zorder=4,
        )
        for bar, value in zip(bars, values):
            if value == 0:
                ax.scatter(bar.get_x() + bar.get_width() / 2, 0.8, marker="_", s=90, color="#252525", zorder=5)
            ax.text(
                bar.get_x() + bar.get_width() / 2,
                max(value + 2.0, 4.5),
                f"{value:.0f}%",
                ha="center",
                va="bottom",
                fontsize=9.5,
            )
    ax.set_ylabel("Overall success rate (%)", fontsize=12)
    ax.set_xticks(x, stage_labels, fontsize=10.5)
    ax.set_ylim(0, 100)
    ax.tick_params(axis="y", labelsize=10.5)
    ax.grid(axis="y", color="#D8D8D8", linewidth=0.7, alpha=0.8)
    ax.set_axisbelow(True)
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(fontsize=10.5, frameon=False, ncol=3, loc="upper right")
    fig.tight_layout()
    figure_dir = root / "thesis_figures"
    figure_dir.mkdir(exist_ok=True)
    for suffix in ("pdf", "svg", "png"):
        fig.savefig(
            figure_dir / f"three_controller_stagewise_success.{suffix}",
            dpi=300 if suffix == "png" else None,
            bbox_inches="tight",
        )
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("result_root", type=Path)
    parser.add_argument("--matched-root", type=Path, required=True)
    parser.add_argument("--episodes", type=int, default=100)
    args = parser.parse_args()
    root = args.result_root.resolve()
    episodes = load_flat(root, args.episodes)
    flat_csv = write_flat_csv(root, episodes)

    summary = {
        "evaluation": {
            "episodes": args.episodes,
            "seeds": list(range(args.episodes)),
            "checkpoint": episodes[0]["checkpoint"],
            "total_horizon": episodes[0]["total_horizon"],
            "goal_conditioning": "one fixed complete-task RGB goal per episode",
            "planner_invoked": False,
            "replanning_used": False,
            "goal_switching_used": False,
        },
        "metrics": {},
        "execution_steps": {},
        "failure_category_counts": dict(
            sorted(Counter(item["flat_failure_category"] for item in episodes).items())
        ),
    }
    for metric in METRICS:
        summary["metrics"][metric] = {
            kind: rate(
                sum(bool(item["metrics"][metric][kind]) for item in episodes),
                len(episodes),
            )
            for kind in ("ever", "endpoint")
        }
    steps = [int(item["total_steps"]) for item in episodes]
    summary["execution_steps"] = {
        "mean": mean(steps),
        "median": median(steps),
        "minimum": min(steps),
        "maximum": max(steps),
    }
    (root / "flat_summary.json").write_text(json.dumps(summary, indent=2) + "\n")

    planner = planner_counts(args.matched_root.resolve() / "episodes.csv")
    comparison_rows = []
    for controller, counts in (
        ("scrl_lama", planner["scrl"]),
        ("td3_bc_lama", planner["td3_bc"]),
        (
            "flat_scrl",
            {
                metric: summary["metrics"][metric]["ever"]["successes"]
                for metric in METRICS
            },
        ),
    ):
        for metric in METRICS:
            comparison_rows.append({
                "controller": controller,
                "metric": metric,
                **rate(counts[metric], args.episodes),
            })
    (root / "three_controller_summary.json").write_text(
        json.dumps(comparison_rows, indent=2) + "\n"
    )
    comparison_csv = root / "three_controller_comparison.csv"
    with comparison_csv.open("w", newline="") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=("controller", "metric", "successes", "episodes", "rate", "wilson_95"),
        )
        writer.writeheader()
        for row in comparison_rows:
            serialized = dict(row)
            serialized["wilson_95"] = json.dumps(serialized["wilson_95"])
            writer.writerow(serialized)
    plot_comparison(root, comparison_rows)
    print(json.dumps({
        "flat_summary": str(root / "flat_summary.json"),
        "flat_episodes": str(flat_csv),
        "comparison": str(comparison_csv),
    }, indent=2))


if __name__ == "__main__":
    main()
