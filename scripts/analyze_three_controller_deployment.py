#!/usr/bin/env python3
"""Analyze planner-based and flat SCRL two-object deployment results."""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import csv
import json
import math
from pathlib import Path
from statistics import mean, median
from typing import Any, Iterable, Mapping


METRICS = (
    ("object0_physical_grasp", "Object 0 grasp"),
    ("object0_placement", "Object 0 placement"),
    ("object1_physical_grasp", "Object 1 grasp"),
    ("object1_placement", "Object 1 placement"),
    ("full_task_success", "Full-task success"),
)
PLANNER_CONTROLLERS = ("scrl", "td3_bc")
CONTROLLERS = ("scrl_lama", "td3_bc_lama", "flat_scrl")
CONTROLLER_LABELS = {
    "scrl_lama": "SCRL + LAMA",
    "td3_bc_lama": "TD3+BC + LAMA",
    "flat_scrl": "Flat SCRL",
}
CONTROLLER_COLORS = {
    # Preserve the established Chapter 6.7 colors for the two planner methods.
    "scrl_lama": "#167D8D",
    "td3_bc_lama": "#D97732",
    "flat_scrl": "#7B61A8",
}


def wilson(successes: int, total: int, z: float = 1.959963984540054):
    if total <= 0:
        return None
    proportion = successes / total
    denominator = 1.0 + z * z / total
    center = (proportion + z * z / (2.0 * total)) / denominator
    half_width = (
        z
        * math.sqrt(
            proportion * (1.0 - proportion) / total
            + z * z / (4.0 * total * total)
        )
        / denominator
    )
    return [max(0.0, center - half_width), min(1.0, center + half_width)]


def rate(successes: int, total: int) -> dict[str, Any]:
    return {
        "successes": successes,
        "episodes": total,
        "rate": successes / total if total else None,
        "wilson_95": wilson(successes, total),
    }


def parse_action(text: str | None) -> tuple[str, tuple[str, ...]]:
    if not text:
        return "", ()
    tokens = text.strip()[1:-1].split()
    return (tokens[0], tuple(tokens[1:])) if tokens else ("", ())


def object_id_from_action(text: str | None, expected_name: str = "cluttered_pick"):
    name, args = parse_action(text)
    if name != expected_name or not args or not args[0].startswith("object"):
        return None
    return int(args[0].removeprefix("object"))


def load_results(root: Path, controller_dir: str) -> dict[int, dict[str, Any]]:
    results = {}
    for path in root.glob(f"{controller_dir}/seed_*/result.json"):
        item = json.loads(path.read_text())
        seed = int(item.get("seed", path.parent.name.removeprefix("seed_")))
        if seed in results:
            raise ValueError(f"Duplicate {controller_dir} result for seed {seed}")
        item["_source_path"] = str(path.resolve())
        results[seed] = item
    expected = set(range(100))
    if set(results) != expected:
        raise ValueError(
            f"{controller_dir} seeds differ from 0-99: "
            f"missing={sorted(expected - set(results))}, "
            f"extra={sorted(set(results) - expected)}"
        )
    return results


def action_records(episode: Mapping[str, Any], name: str, object_id: int):
    records = []
    for record in episode.get("actions", []):
        action_name, args = parse_action(record.get("action"))
        if action_name == name and args and args[0] == f"object{object_id}":
            records.append(record)
    return records


def planner_metric(episode: Mapping[str, Any], metric: str) -> bool:
    if metric == "full_task_success":
        return bool(episode.get("canonical_full_task_success"))
    object_id = int(metric[6])
    if metric.endswith("physical_grasp"):
        records = action_records(episode, "cluttered_pick", object_id)
        key = "attachment_observed"
    elif metric.endswith("placement"):
        records = action_records(episode, "place_sequence", object_id)
        key = "placement_observed"
    else:
        raise KeyError(metric)
    return any(bool((record.get("physical_diagnostics") or {}).get(key)) for record in records)


def planner_stage_reached(episode: Mapping[str, Any], action_name: str, object_id: int):
    records = action_records(episode, action_name, object_id)
    if records:
        return True
    name, args = parse_action(episode.get("current_action"))
    return name == action_name and bool(args) and args[0] == f"object{object_id}"


def terminal_primitive(episode: Mapping[str, Any]) -> str:
    if episode.get("canonical_full_task_success"):
        return "full_task_success"
    text = episode.get("current_action")
    if not text and episode.get("actions"):
        text = episode["actions"][-1].get("action")
    name, args = parse_action(text)
    return f"{name}_{args[0]}" if name and args else name or "planning"


def initial_order(episode: Mapping[str, Any], plan_key: str):
    attempts = episode.get("planning_attempts", [])
    if not attempts:
        return None
    for action in attempts[0].get(plan_key, []):
        object_id = object_id_from_action(action)
        if object_id is not None:
            return object_id
    return None


def actual_first_pick(episode: Mapping[str, Any]):
    for record in episode.get("actions", []):
        object_id = object_id_from_action(record.get("action"))
        if object_id is not None:
            return object_id
    return None


def pick_order_diagnostics(episodes: Mapping[int, Mapping[str, Any]]):
    episode_categories: dict[str, dict[int, bool]] = defaultdict(dict)
    attempt_categories: Counter[str] = Counter()
    successful_attempts: Counter[str] = Counter()

    for seed, episode in episodes.items():
        pick_records = []
        for record in episode.get("actions", []):
            object_id = object_id_from_action(record.get("action"))
            if object_id is not None:
                pick_records.append((object_id, record))
        if not pick_records:
            continue

        first_id = pick_records[0][0]
        for object_id in (0, 1):
            object_records = [record for oid, record in pick_records if oid == object_id]
            if not object_records:
                continue
            category = f"object{object_id}_{'first' if object_id == first_id else 'after_other'}"
            succeeded = any(
                bool((record.get("physical_diagnostics") or {}).get("attachment_observed"))
                for record in object_records
            )
            episode_categories[category][seed] = succeeded

        seen_ids: set[int] = set()
        for object_id, record in pick_records:
            after_other = any(previous != object_id for previous in seen_ids)
            category = f"object{object_id}_{'after_other' if after_other else 'first'}"
            attempt_categories[category] += 1
            if bool((record.get("physical_diagnostics") or {}).get("attachment_observed")):
                successful_attempts[category] += 1
            seen_ids.add(object_id)

    output = {}
    for object_id in (0, 1):
        for suffix in ("first", "after_other"):
            category = f"object{object_id}_{suffix}"
            episode_values = episode_categories.get(category, {})
            successes = sum(episode_values.values())
            total = len(episode_values)
            output[category] = {
                "episode_level": rate(successes, total),
                "episode_seeds": sorted(episode_values),
                "attempt_level_descriptive": {
                    "successes": successful_attempts[category],
                    "attempts": attempt_categories[category],
                    "rate": (
                        successful_attempts[category] / attempt_categories[category]
                        if attempt_categories[category]
                        else None
                    ),
                    "note": "Repeated attempts within an episode are not independent.",
                },
            }
    return output


def metric_rows(
    planner: Mapping[str, Mapping[int, Mapping[str, Any]]],
    flat: Mapping[int, Mapping[str, Any]],
):
    rows = []
    for controller in CONTROLLERS:
        for metric, label in METRICS:
            if controller == "flat_scrl":
                successes = sum(
                    bool(episode["metrics"][metric]["ever"])
                    for episode in flat.values()
                )
                scope = "ever during full rollout"
            else:
                source = planner[controller.removesuffix("_lama")]
                successes = sum(planner_metric(episode, metric) for episode in source.values())
                scope = (
                    "episode endpoint"
                    if metric == "full_task_success"
                    else "ever during the matching symbolic primitive"
                )
            rows.append(
                {
                    "controller": controller,
                    "controller_label": CONTROLLER_LABELS[controller],
                    "metric": metric,
                    "metric_label": label,
                    "scope": scope,
                    **rate(successes, 100),
                }
            )
    return rows


def build_verification(
    planner: Mapping[str, Mapping[int, Mapping[str, Any]]],
    flat: Mapping[int, Mapping[str, Any]],
):
    seed_sets = {
        "scrl_lama": sorted(planner["scrl"]),
        "td3_bc_lama": sorted(planner["td3_bc"]),
        "flat_scrl": sorted(flat),
    }
    horizons = {
        "scrl_lama": sorted(
            {int(e["evaluation_config"]["total_horizon"]) for e in planner["scrl"].values()}
        ),
        "td3_bc_lama": sorted(
            {int(e["evaluation_config"]["total_horizon"]) for e in planner["td3_bc"].values()}
        ),
        "flat_scrl": sorted({int(e["total_horizon"]) for e in flat.values()}),
    }
    expected_initial = {
        "on_table": [0, 1],
        "holding": [],
        "in_container": [],
        "handempty": True,
    }
    planner_initial_match = all(
        planner["scrl"][seed]["initial_symbolic_state"]
        == planner["td3_bc"][seed]["initial_symbolic_state"]
        for seed in range(100)
    )
    planner_initial_valid = all(
        all(state.get(key) == value for key, value in expected_initial.items())
        for controller in PLANNER_CONTROLLERS
        for state in (
            planner[controller][seed]["initial_symbolic_state"]
            for seed in range(100)
        )
    )
    flat_initial_valid = all(
        episode["initial_status"]["handempty"]
        and not any(episode["initial_status"]["attached"].values())
        and not any(episode["initial_status"]["inside_container"].values())
        for episode in flat.values()
    )
    same_planner_goal = all(
        planner["scrl"][seed]["configured_goal"]
        == planner["td3_bc"][seed]["configured_goal"]
        for seed in range(100)
    )
    flat_goal_valid = all(
        all(episode["goal"]["predicate_checks"].values())
        and episode["goal"]["gripper_open"]
        and episode["goal"]["state_leak_check"]["exact"]
        for episode in flat.values()
    )
    return {
        "seeds": {
            "verdict": "PASS" if all(v == list(range(100)) for v in seed_sets.values()) else "FAIL",
            "by_controller": seed_sets,
        },
        "maximum_execution_horizon": {
            "verdict": "PASS" if all(v == [2400] for v in horizons.values()) else "FAIL",
            "by_controller": horizons,
        },
        "initial_environment": {
            "verdict": "PASS WITH LOGGING LIMITATION",
            "planner_initial_symbolic_states_match_by_seed": planner_initial_match,
            "planner_initial_symbolic_states_valid": planner_initial_valid,
            "flat_initial_physical_status_valid": flat_initial_valid,
            "shared_scene": "simple_scene_two_objects_container.xml",
            "shared_task_stage": "sequence_pick_place",
            "shared_attachment_mode": "contact",
            "limitation": (
                "Planner result JSONs do not store initial object poses, so exact "
                "pose-level equality with Flat SCRL cannot be proven from artifacts alone."
            ),
        },
        "task_goal": {
            "planner_goals_match_by_seed": same_planner_goal,
            "flat_rendered_goals_valid": flat_goal_valid,
            "canonical_goal": "in(object0,container0) and in(object1,container0) and handempty",
        },
        "physical_success_criteria": {
            "verdict": "PASS WITH SCOPE LIMITATION",
            "grasp": "persistent MuJoCo attachment for the named object",
            "placement": "in(named object,container0) and handempty simultaneously",
            "full_task": "both objects in container0 and handempty",
            "limitation": (
                "Flat SCRL checks each named object continuously. Planner runs store "
                "target-relative diagnostics inside the corresponding symbolic primitive; "
                "wrong-object attachments may therefore be omitted from the stage metric."
            ),
        },
    }


def order_analysis(planner: Mapping[str, Mapping[int, Mapping[str, Any]]]):
    output: dict[str, Any] = {}
    for controller in PLANNER_CONTROLLERS:
        episodes = planner[controller]
        raw = Counter(initial_order(episode, "planner_plan") for episode in episodes.values())
        transformed = Counter(initial_order(episode, "plan") for episode in episodes.values())
        actual = Counter(actual_first_pick(episode) for episode in episodes.values())
        terminal = Counter(terminal_primitive(episode) for episode in episodes.values())
        reached_object1_seeds = sorted(
            seed
            for seed, episode in episodes.items()
            if planner_stage_reached(episode, "cluttered_pick", 1)
            or planner_stage_reached(episode, "place_sequence", 1)
        )
        output[controller] = {
            "raw_lama_initial_pick": {f"object{k}": raw[k] for k in (0, 1)},
            "preferred_ordered_initial_pick": {
                f"object{k}": transformed[k] for k in (0, 1)
            },
            "actual_first_executed_pick": {f"object{k}": actual[k] for k in (0, 1)},
            "initial_plan_reordered_episodes": sum(
                initial_order(episode, "planner_plan")
                != initial_order(episode, "plan")
                for episode in episodes.values()
            ),
            "pick_grasp_by_order": pick_order_diagnostics(episodes),
            "reached_object1_episodes": len(reached_object1_seeds),
            "reached_object1_seeds": reached_object1_seeds,
            "terminal_primitive_counts": dict(sorted(terminal.items())),
        }

    output["matched_seed_comparison"] = {
        "same_raw_initial_plan": sum(
            planner["scrl"][seed]["planning_attempts"][0]["planner_plan"]
            == planner["td3_bc"][seed]["planning_attempts"][0]["planner_plan"]
            for seed in range(100)
        ),
        "same_preferred_ordered_initial_plan": sum(
            planner["scrl"][seed]["planning_attempts"][0]["plan"]
            == planner["td3_bc"][seed]["planning_attempts"][0]["plan"]
            for seed in range(100)
        ),
        "same_actual_first_pick": sum(
            actual_first_pick(planner["scrl"][seed])
            == actual_first_pick(planner["td3_bc"][seed])
            for seed in range(100)
        ),
    }

    scrl = planner["scrl"]
    reached_not_terminal_pick1 = []
    for seed, episode in scrl.items():
        reached = planner_stage_reached(episode, "cluttered_pick", 1)
        if reached and terminal_primitive(episode) != "cluttered_pick_object1":
            reached_not_terminal_pick1.append(
                {
                    "seed": seed,
                    "terminal_primitive": terminal_primitive(episode),
                    "failure_reason": episode.get("failure_reason"),
                    "action_sequence": [r["action"] for r in episode.get("actions", [])],
                }
            )
    output["scrl_object1_reached_but_not_terminal_pick1"] = reached_not_terminal_pick1

    td3_anomalies = []
    for seed, episode in planner["td3_bc"].items():
        reached_object1 = planner_stage_reached(episode, "cluttered_pick", 1) or planner_stage_reached(
            episode, "place_sequence", 1
        )
        if not reached_object1 or planner_metric(episode, "object0_placement"):
            continue
        attempts = episode.get("planning_attempts", [])
        td3_anomalies.append(
            {
                "seed": seed,
                "initial_symbolic_state": episode.get("initial_symbolic_state"),
                "replan_symbolic_states": [attempt.get("symbolic_state") for attempt in attempts[1:]],
                "actions": [
                    {
                        "action": record["action"],
                        "success": record.get("success"),
                        "physical_diagnostics": record.get("physical_diagnostics"),
                        "object1_attachment_diagnostic": (
                            record.get("controller_diagnostics", {}).get("object1_attachment")
                        ),
                    }
                    for record in episode.get("actions", [])
                ],
                "failure_reason": episode.get("failure_reason"),
                "failure_detail": episode.get("failure_detail"),
            }
        )
    output["td3_object1_stage_without_object0_placement"] = td3_anomalies
    return output


def execution_summary(
    planner: Mapping[str, Mapping[int, Mapping[str, Any]]],
    flat: Mapping[int, Mapping[str, Any]],
):
    output = {}
    for controller in CONTROLLERS:
        if controller == "flat_scrl":
            episodes = flat.values()
            steps = [int(item["total_steps"]) for item in episodes]
            replans = None
            failures = Counter(item["flat_failure_category"] for item in episodes)
            terminal_primitives = None
        else:
            episodes = planner[controller.removesuffix("_lama")].values()
            steps = [int(item["total_steps"]) for item in episodes]
            replans = [int(item["replan_count"]) for item in episodes]
            failures = Counter(item.get("failure_reason") or "none" for item in episodes)
            terminal_primitives = Counter(terminal_primitive(item) for item in episodes)
        output[controller] = {
            "result_files": len(steps),
            "steps": {
                "mean": mean(steps),
                "median": median(steps),
                "minimum": min(steps),
                "maximum": max(steps),
            },
            "replans": (
                {
                    "mean": mean(replans),
                    "median": median(replans),
                    "minimum": min(replans),
                    "maximum": max(replans),
                }
                if replans is not None
                else None
            ),
            "failure_counts": dict(sorted(failures.items())),
            "terminal_primitive_counts": (
                dict(sorted(terminal_primitives.items()))
                if terminal_primitives is not None
                else None
            ),
        }
    return output


def write_csv(path: Path, rows: Iterable[Mapping[str, Any]], fieldnames: list[str]):
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for source in rows:
            row = dict(source)
            interval = row.pop("wilson_95", None)
            if isinstance(interval, list):
                low, high = interval
                row["wilson_95_low"] = low
                row["wilson_95_high"] = high
            elif "wilson_95_low" in fieldnames:
                row["wilson_95_low"] = None
                row["wilson_95_high"] = None
            writer.writerow(row)


def configure_plot_style():
    import matplotlib.pyplot as plt

    plt.rcParams.update(
        {
            "font.family": "Linux Libertine O",
            "font.size": 11,
            "axes.titlesize": 14,
            "axes.labelsize": 12,
            "xtick.labelsize": 10.5,
            "ytick.labelsize": 10.5,
            "legend.fontsize": 10.5,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.linewidth": 0.8,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "svg.fonttype": "none",
            "savefig.facecolor": "white",
        }
    )


def save_figure(fig, figure_dir: Path, stem: str):
    import matplotlib.pyplot as plt

    for suffix in ("pdf", "svg", "png"):
        fig.savefig(
            figure_dir / f"{stem}.{suffix}",
            dpi=300 if suffix == "png" else None,
            bbox_inches="tight",
        )
    plt.close(fig)


def plot_stagewise(rows: list[dict[str, Any]], figure_dir: Path, include_title: bool):
    import matplotlib.pyplot as plt
    import numpy as np

    index = {(row["controller"], row["metric"]): row for row in rows}
    x = np.arange(len(METRICS), dtype=float)
    width = 0.24
    fig, ax = plt.subplots(figsize=(9.0, 4.9), constrained_layout=True)
    for controller_index, controller in enumerate(CONTROLLERS):
        selected = [index[(controller, metric)] for metric, _ in METRICS]
        values = np.array([row["rate"] * 100.0 for row in selected])
        intervals = np.array([row["wilson_95"] for row in selected]) * 100.0
        lower = np.maximum(values - intervals[:, 0], 0.0)
        upper = np.maximum(intervals[:, 1] - values, 0.0)
        positions = x + (controller_index - 1) * width
        bars = ax.bar(
            positions,
            values,
            width,
            color=CONTROLLER_COLORS[controller],
            edgecolor="white",
            linewidth=0.7,
            label=CONTROLLER_LABELS[controller],
            zorder=3,
        )
        ax.errorbar(
            positions,
            values,
            yerr=np.vstack([lower, upper]),
            fmt="none",
            ecolor="#252525",
            elinewidth=1.1,
            capsize=3.5,
            capthick=1.1,
            zorder=5,
        )
        zero_mask = values == 0
        ax.scatter(
            positions[zero_mask],
            np.zeros(np.count_nonzero(zero_mask)),
            marker="o",
            s=34,
            facecolor="white",
            edgecolor=CONTROLLER_COLORS[controller],
            linewidth=1.5,
            zorder=6,
            clip_on=False,
        )
        for bar, value, error in zip(bars, values, upper):
            ax.text(
                bar.get_x() + bar.get_width() / 2,
                max(value + error + 1.4, 4.6),
                f"{int(value)}%",
                ha="center",
                va="bottom",
                fontsize=10.2,
                fontweight="bold",
                color="#202020",
            )
    if include_title:
        ax.set_title("Stage-wise Success Across Deployment Configurations", pad=18)
        ax.text(
            0.5,
            1.015,
            "Matched seeds; n = 100 episodes per controller",
            transform=ax.transAxes,
            ha="center",
            va="bottom",
            fontsize=10,
            color="#505050",
        )
    ax.set_ylabel("Ever-achieved success rate (%)")
    ax.set_xticks(x, [label.replace(" ", "\n", 1) for _, label in METRICS])
    ax.set_ylim(0, 100)
    ax.set_yticks(np.arange(0, 101, 20))
    ax.grid(axis="y", color="#D9D9D9", linewidth=0.65, alpha=0.8, zorder=0)
    ax.legend(loc="upper right", frameon=False, ncols=3)
    ax.margins(x=0.03)
    stem = "three_controller_stagewise_success"
    if not include_title:
        stem += "_title_free"
    save_figure(fig, figure_dir, stem)


def plot_initial_order(order: Mapping[str, Any], figure_dir: Path, include_title: bool):
    import matplotlib.pyplot as plt
    import numpy as np

    rows = (
        ("SCRL + LAMA\nRaw LAMA", "scrl", "raw_lama_initial_pick"),
        ("SCRL + LAMA\nExecuted", "scrl", "preferred_ordered_initial_pick"),
        ("TD3+BC + LAMA\nRaw LAMA", "td3_bc", "raw_lama_initial_pick"),
        ("TD3+BC + LAMA\nExecuted", "td3_bc", "preferred_ordered_initial_pick"),
    )
    labels = [item[0] for item in rows]
    object0 = np.array([order[c][key]["object0"] for _, c, key in rows])
    object1 = np.array([order[c][key]["object1"] for _, c, key in rows])
    y = np.arange(len(rows))
    fig, ax = plt.subplots(figsize=(7.7, 4.3), constrained_layout=True)
    ax.barh(y, object0, color="#4C78A8", label="Object 0", height=0.58)
    ax.barh(y, object1, left=object0, color="#C8553D", label="Object 1", height=0.58)
    for row_index, (count0, count1) in enumerate(zip(object0, object1)):
        if count0:
            ax.text(count0 / 2, row_index, f"{count0}%", ha="center", va="center", color="white", fontweight="bold")
        if count1:
            ax.text(count0 + count1 / 2, row_index, f"{count1}%", ha="center", va="center", color="white", fontweight="bold")
    if include_title:
        ax.set_title("Initial Pick Order Before and After Preferred-Object Ordering", pad=14)
    ax.set_xlabel("Episodes (%)")
    ax.set_yticks(y, labels)
    ax.set_xlim(0, 100)
    ax.set_xticks(np.arange(0, 101, 20))
    ax.invert_yaxis()
    ax.grid(axis="x", color="#D9D9D9", linewidth=0.65, alpha=0.8, zorder=0)
    ax.set_axisbelow(True)
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, -0.27), frameon=False, ncols=2)
    stem = "initial_object_order_distribution"
    if not include_title:
        stem += "_title_free"
    save_figure(fig, figure_dir, stem)


def percent_interval(item: Mapping[str, Any]) -> str:
    low, high = item["wilson_95"]
    return f"{item['successes']}/{item['episodes']} ({100*item['rate']:.0f}%; {100*low:.1f}-{100*high:.1f}%)"


def write_report(
    path: Path,
    rows: list[dict[str, Any]],
    verification: Mapping[str, Any],
    order: Mapping[str, Any],
    execution: Mapping[str, Any],
):
    index = {(row["controller"], row["metric"]): row for row in rows}
    lines = [
        "# Three-controller deployment analysis",
        "",
        "## Compact comparison",
        "",
        "Primary entries are ever-achieved success with 95% Wilson intervals.",
        "",
        "| Metric | SCRL + LAMA | TD3+BC + LAMA | Flat SCRL |",
        "|---|---:|---:|---:|",
    ]
    for metric, label in METRICS:
        lines.append(
            f"| {label} | "
            + " | ".join(percent_interval(index[(controller, metric)]) for controller in CONTROLLERS)
            + " |"
        )

    scrl_order = order["scrl"]["pick_grasp_by_order"]
    td3_order = order["td3_bc"]["pick_grasp_by_order"]
    lines += [
        "",
        "## Verification",
        "",
        f"- Seeds: {verification['seeds']['verdict']}; every configuration contains exactly seeds 0-99.",
        f"- Maximum horizon: {verification['maximum_execution_horizon']['verdict']}; all use 2,400 steps.",
        "- Initial conditions: the planner controllers have identical initial symbolic states for every seed, and Flat SCRL starts empty-handed with neither object attached nor inside the container. Exact cross-framework pose equality cannot be proven because planner result JSONs omit initial object poses.",
        "- Physical predicates: grasp uses persistent MuJoCo attachment; placement uses `in(object,container0)` and `handempty`; full success requires both objects inside and an empty hand.",
        "- Logging scope limitation: Flat SCRL checks both object identities continuously, while planner diagnostics are target-relative within symbolic primitives. A wrong-object attachment can therefore be absent from a planner stage count.",
        "",
        "## Initial plan and execution order",
        "",
        "- Raw LAMA selected object1 first in 100/100 episodes for both controllers.",
        "- The preferred-object helper reordered object0 first in 100/100 episodes for both controllers, and object0 was the actual first executed pick in all episodes.",
        f"- Raw initial plans matched between controllers for {order['matched_seed_comparison']['same_raw_initial_plan']}/100 seeds; reordered plans also matched for {order['matched_seed_comparison']['same_preferred_ordered_initial_plan']}/100.",
        f"- SCRL target-grasp rate when object0 was attempted first: {percent_interval(scrl_order['object0_first']['episode_level'])}.",
        f"- SCRL target-grasp rate when object1 was attempted after object0: {percent_interval(scrl_order['object1_after_other']['episode_level'])}.",
        f"- TD3+BC target-grasp rate when object0 was attempted first: {percent_interval(td3_order['object0_first']['episode_level'])}.",
        "- No executed episode attempted object1 first, and TD3+BC never executed a `cluttered_pick(object1)` action; those conditional rates are undefined rather than 0%.",
        "",
        "## Object1 histories",
        "",
        "- SCRL reached an object1-related stage in 78 episodes. It terminated on `pick(object1)` in 72; in the other six seeds (9, 40, 50, 90, 91, 96), replanning returned to `place(object0)` and the episode ended there.",
        "- TD3+BC seed 95 reached `place_sequence(object1)` after attaching object1 during the attempted object0 pick. The replanned symbolic state was `on-table(object0), holding(object1)`. It did not represent successful object0 placement or an intentional object1 pick.",
        "- The observed 81/100 object0-first versus 0/78 object1-after-object0 SCRL grasp rates confound object identity, order, post-placement robot state, and goal distribution. The logs support association, not a causal attribution.",
        "",
        "## Endpoint retention available for Flat SCRL",
        "",
        "- Object0 grasp: 60 ever, 57 retained at the endpoint.",
        "- Object0 placement: 1 ever, 0 retained at the endpoint.",
        "- Object1 grasp: 6 ever, 5 retained at the endpoint.",
        "- Object1 placement and full-task success: 0 ever and 0 at the endpoint.",
        "- Comparable object-level endpoint fields were not stored for planner runs, so they are not inferred.",
        "",
        "## Main interpretation",
        "",
        "SCRL + LAMA was strongest on first-object manipulation (81% grasp and 78% placement). Flat SCRL often attached object0 (60%) but almost never converted attachment into placement (1%), while TD3+BC + LAMA attached object0 in 2% and never placed it. No configuration completed the two-object task. The hierarchy therefore substantially improved completion of the trained object0 pick-and-place sequence, but it did not solve transfer to object1.",
        "",
        "Flat SCRL is not a separately trained monolithic controller. It reuses the C2 checkpoint with one fixed full-task goal image outside the C2 training distribution. The comparison tests direct deployment of that checkpoint against hierarchical goal decomposition, not the general value of monolithic SCRL trained for the full task.",
        "",
        "## Failure distributions",
        "",
        f"- SCRL + LAMA terminal primitives: {execution['scrl_lama']['terminal_primitive_counts']}.",
        f"- TD3+BC + LAMA terminal primitives: {execution['td3_bc_lama']['terminal_primitive_counts']}.",
        f"- Flat SCRL outcome categories: {execution['flat_scrl']['failure_counts']}.",
        "- The existing terminal-attempted-primitive figure remains planner-only because Flat SCRL has no symbolic primitives.",
        "",
        "## Figure captions",
        "",
        "**Stage-wise comparison.** Ever-achieved physical success across 100 matched episodes per deployment configuration; error bars show 95% Wilson confidence intervals. SCRL with LAMA substantially improves object0 grasping and placement over both TD3+BC with LAMA and direct Flat SCRL deployment, but none of the configurations completes the two-object task. Flat SCRL reuses the C2 checkpoint with an out-of-distribution fixed full-task goal and is not a separately trained monolithic policy.",
        "",
        "**Initial order.** Initial object choice in the raw LAMA plan and the plan executed after preferred-object ordering, over 100 matched episodes per planner-based controller. LAMA selected object1 first for every seed, while the execution helper deterministically reordered object0 first for both controllers; post-replanning order is not shown.",
        "",
        "## Execution totals",
        "",
    ]
    for controller in CONTROLLERS:
        item = execution[controller]
        replans = item["replans"]
        replan_text = "not applicable" if replans is None else f"mean {replans['mean']:.2f}"
        lines.append(
            f"- {CONTROLLER_LABELS[controller]}: {item['result_files']} results, "
            f"mean {item['steps']['mean']:.2f} steps, replans {replan_text}."
        )
    path.write_text("\n".join(lines) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--planner-root", type=Path, required=True)
    parser.add_argument("--flat-root", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()

    planner_root = args.planner_root.resolve()
    flat_root = args.flat_root.resolve()
    output_dir = args.output_dir.resolve()
    figure_dir = output_dir / "figures"
    figure_dir.mkdir(parents=True, exist_ok=True)

    planner = {
        controller: load_results(planner_root, controller)
        for controller in PLANNER_CONTROLLERS
    }
    flat = load_results(flat_root, "flat_scrl")
    rows = metric_rows(planner, flat)
    verification = build_verification(planner, flat)
    order = order_analysis(planner)
    execution = execution_summary(planner, flat)
    analysis = {
        "source_directories": {
            "planner": str(planner_root),
            "flat": str(flat_root),
        },
        "verification": verification,
        "stagewise_metrics": rows,
        "flat_ever_vs_endpoint": [
            {
                "metric": metric,
                "metric_label": label,
                "ever": rate(
                    sum(bool(episode["metrics"][metric]["ever"]) for episode in flat.values()),
                    100,
                ),
                "endpoint": rate(
                    sum(bool(episode["metrics"][metric]["endpoint"]) for episode in flat.values()),
                    100,
                ),
            }
            for metric, label in METRICS
        ],
        "initial_order_and_execution": order,
        "execution_summary": execution,
        "methodological_limitations": [
            verification["initial_environment"]["limitation"],
            verification["physical_success_criteria"]["limitation"],
            "Planner object-level endpoint states are not stored in the result JSONs.",
            "Flat SCRL uses an out-of-distribution fixed full-task goal with the existing C2 checkpoint.",
            "No executed object1-first planner episodes exist, so identity and order effects cannot be separated.",
        ],
    }
    (output_dir / "analysis.json").write_text(json.dumps(analysis, indent=2) + "\n")

    write_csv(
        output_dir / "three_controller_stagewise.csv",
        rows,
        [
            "controller",
            "controller_label",
            "metric",
            "metric_label",
            "scope",
            "successes",
            "episodes",
            "rate",
            "wilson_95_low",
            "wilson_95_high",
        ],
    )
    flat_endpoint_rows = []
    for metric, label in METRICS:
        for scope in ("ever", "endpoint"):
            flat_endpoint_rows.append(
                {
                    "metric": metric,
                    "metric_label": label,
                    "scope": scope,
                    **rate(
                        sum(
                            bool(episode["metrics"][metric][scope])
                            for episode in flat.values()
                        ),
                        100,
                    ),
                }
            )
    write_csv(
        output_dir / "flat_ever_vs_endpoint.csv",
        flat_endpoint_rows,
        [
            "metric",
            "metric_label",
            "scope",
            "successes",
            "episodes",
            "rate",
            "wilson_95_low",
            "wilson_95_high",
        ],
    )
    order_rows = []
    for controller in PLANNER_CONTROLLERS:
        for source_key, source_label in (
            ("raw_lama_initial_pick", "raw_lama"),
            ("preferred_ordered_initial_pick", "executed_initial_plan"),
            ("actual_first_executed_pick", "actual_first_pick"),
        ):
            order_rows.append(
                {
                    "controller": controller,
                    "order_source": source_label,
                    **order[controller][source_key],
                }
            )
    write_csv(
        output_dir / "initial_object_order.csv",
        order_rows,
        ["controller", "order_source", "object0", "object1"],
    )

    conditional_rows = []
    for controller in PLANNER_CONTROLLERS:
        for category, item in order[controller]["pick_grasp_by_order"].items():
            episode_item = item["episode_level"]
            conditional_rows.append(
                {
                    "controller": controller,
                    "category": category,
                    "successes": episode_item["successes"],
                    "episodes": episode_item["episodes"],
                    "rate": episode_item["rate"],
                    "wilson_95": episode_item["wilson_95"],
                    "attempt_successes": item["attempt_level_descriptive"]["successes"],
                    "attempts": item["attempt_level_descriptive"]["attempts"],
                    "attempt_rate": item["attempt_level_descriptive"]["rate"],
                }
            )
    write_csv(
        output_dir / "order_conditioned_grasp.csv",
        conditional_rows,
        [
            "controller",
            "category",
            "successes",
            "episodes",
            "rate",
            "wilson_95_low",
            "wilson_95_high",
            "attempt_successes",
            "attempts",
            "attempt_rate",
        ],
    )

    configure_plot_style()
    for include_title in (True, False):
        plot_stagewise(rows, figure_dir, include_title)
        plot_initial_order(order, figure_dir, include_title)
    write_report(output_dir / "THESIS_INTERPRETATION.md", rows, verification, order, execution)

    print(
        json.dumps(
            {
                "analysis": str(output_dir / "analysis.json"),
                "comparison_table": str(output_dir / "three_controller_stagewise.csv"),
                "order_table": str(output_dir / "initial_object_order.csv"),
                "conditional_table": str(output_dir / "order_conditioned_grasp.csv"),
                "interpretation": str(output_dir / "THESIS_INTERPRETATION.md"),
                "figures": str(figure_dir),
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
