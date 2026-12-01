#!/usr/bin/env python3
"""Create finalized Chapter 6.7 figures from completed deployment logs."""

from __future__ import annotations

import argparse
from collections import Counter
import csv
import json
import math
from pathlib import Path
from typing import Any, Mapping


PLANNER_CONTROLLERS = ("scrl", "td3_bc")
CONTROLLER_LABELS = {
    "scrl": "SCRL + LAMA",
    "td3_bc": "TD3+BC + LAMA",
    "flat_scrl": "Flat SCRL",
}
CONTROLLER_COLORS = {
    "scrl": "#167D8D",
    "td3_bc": "#D97732",
    "flat_scrl": "#7B61A8",
}
TERMINAL_PRIMITIVES = (
    ("cluttered_pick_object0", "Object 0 pick", "#C8553D"),
    ("place_sequence_object0", "Object 0 placement", "#E9A23B"),
    ("cluttered_pick_object1", "Object 1 pick", "#4C78A8"),
    ("place_sequence_object1", "Object 1 placement", "#59A14F"),
)


def parse_action(text: str | None) -> tuple[str, tuple[str, ...]]:
    if not text:
        return "", ()
    tokens = text.strip()[1:-1].split()
    return (tokens[0], tuple(tokens[1:])) if tokens else ("", ())


def object_id(text: str | None):
    _, args = parse_action(text)
    if not args or not args[0].startswith("object"):
        return None
    return int(args[0].removeprefix("object"))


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


def rate(successes: int, total: int):
    return {
        "successes": successes,
        "episodes": total,
        "rate": successes / total if total else None,
        "wilson_95": wilson(successes, total),
    }


def load_results(root: Path, controller: str):
    results = {}
    for seed in range(100):
        path = root / controller / f"seed_{seed}" / "result.json"
        if not path.is_file():
            raise FileNotFoundError(path)
        results[seed] = json.loads(path.read_text())
    return results


def terminal_primitive(episode: Mapping[str, Any]):
    """Match the existing terminal-attempted-primitive classification."""
    text = episode.get("current_action")
    source = "current_action"
    if not text and episode.get("actions"):
        text = episode["actions"][-1].get("action")
        source = "last_attempted_action"
    name, args = parse_action(text)
    return (f"{name}_{args[0]}" if name and args else name or "planning"), source


def planner_stage_success(episode: Mapping[str, Any], action_name: str, key: str):
    return any(
        parse_action(record.get("action"))[0] == action_name
        and object_id(record.get("action")) == 0
        and bool((record.get("physical_diagnostics") or {}).get(key))
        for record in episode.get("actions", [])
    )


def progression_statistics(planner, flat):
    results = {}
    for controller in ("scrl", "td3_bc"):
        episodes = planner[controller]
        grasp_seeds = {
            seed
            for seed, episode in episodes.items()
            if planner_stage_success(
                episode, "cluttered_pick", "attachment_observed"
            )
        }
        placement_seeds = {
            seed
            for seed, episode in episodes.items()
            if planner_stage_success(
                episode, "place_sequence", "placement_observed"
            )
        }
        if not placement_seeds <= grasp_seeds:
            raise ValueError(f"{controller}: placement exists without recorded grasp")
        results[controller] = {
            "grasp": rate(len(grasp_seeds), 100),
            "placement": rate(len(placement_seeds), 100),
            "placement_given_grasp": rate(len(placement_seeds), len(grasp_seeds)),
            "grasp_seeds": sorted(grasp_seeds),
            "placement_seeds": sorted(placement_seeds),
        }

    grasp_seeds = {
        seed
        for seed, episode in flat.items()
        if episode["metrics"]["object0_physical_grasp"]["ever"]
    }
    placement_seeds = {
        seed
        for seed, episode in flat.items()
        if episode["metrics"]["object0_placement"]["ever"]
    }
    if not placement_seeds <= grasp_seeds:
        raise ValueError("Flat SCRL placement exists without recorded grasp")
    results["flat_scrl"] = {
        "grasp": rate(len(grasp_seeds), 100),
        "placement": rate(len(placement_seeds), 100),
        "placement_given_grasp": rate(len(placement_seeds), len(grasp_seeds)),
        "grasp_seeds": sorted(grasp_seeds),
        "placement_seeds": sorted(placement_seeds),
    }
    return results


def wrong_object_recovery(episode: Mapping[str, Any]):
    """Find failed picks followed by a replan state holding the non-target object."""
    attempts = {
        int(attempt["attempt_index"]): attempt
        for attempt in episode.get("planning_attempts", [])
    }
    events = []
    for attempt_index in sorted(attempts):
        if attempt_index == 0:
            continue
        previous = [
            record
            for record in episode.get("actions", [])
            if int(record["planning_attempt_index"]) == attempt_index - 1
        ]
        if not previous:
            continue
        last_record = previous[-1]
        action_name, _ = parse_action(last_record.get("action"))
        target = object_id(last_record.get("action"))
        held = tuple(
            int(value)
            for value in attempts[attempt_index]
            .get("symbolic_state", {})
            .get("holding", [])
        )
        if action_name != "cluttered_pick" or target is None:
            continue
        if not held or target in held:
            continue

        current_actions = [
            record
            for record in episode.get("actions", [])
            if int(record["planning_attempt_index"]) == attempt_index
        ]
        first = current_actions[0] if current_actions else None
        first_name, _ = parse_action(first.get("action") if first else None)
        recovery_success = bool(
            first
            and first_name in {"place", "place_sequence"}
            and object_id(first.get("action")) == held[0]
            and first.get("success")
        )
        events.append(
            {
                "attempt_index": attempt_index,
                "failed_pick_target": target,
                "held_objects": list(held),
                "recovery_action": first.get("action") if first else None,
                "recovery_success": recovery_success,
            }
        )
    return events


def recovery_statistics(planner):
    output = {}
    for controller, episodes in planner.items():
        with_replan = {
            seed for seed, episode in episodes.items() if episode["replan_count"] >= 1
        }
        used_max = {
            seed for seed, episode in episodes.items() if episode["replan_count"] == 3
        }
        explicitly_exceeded = {
            seed
            for seed, episode in episodes.items()
            if episode.get("failure_reason") == "max_replans_exceeded"
        }
        post_replan_actions = {
            seed: [
                record
                for record in episode.get("actions", [])
                if int(record["planning_attempt_index"]) > 0
            ]
            for seed, episode in episodes.items()
        }
        post_replan_executed = {
            seed for seed, records in post_replan_actions.items() if records
        }
        post_replan_success = {
            seed
            for seed, records in post_replan_actions.items()
            if any(bool(record.get("success")) for record in records)
        }
        wrong_events = {
            seed: wrong_object_recovery(episode)
            for seed, episode in episodes.items()
        }
        wrong_object = {seed for seed, events in wrong_events.items() if events}
        recovered_wrong_object = {
            seed
            for seed, events in wrong_events.items()
            if any(event["recovery_success"] for event in events)
        }
        output[controller] = {
            "mean_replans": sum(e["replan_count"] for e in episodes.values()) / 100,
            "replan_count_distribution": dict(
                sorted(Counter(e["replan_count"] for e in episodes.values()).items())
            ),
            "episodes_with_replan": rate(len(with_replan), 100),
            "episodes_with_post_replan_action": rate(len(post_replan_executed), 100),
            "episodes_with_successful_post_replan_primitive": rate(
                len(post_replan_success), 100
            ),
            "post_replan_primitive_attempts": sum(
                len(records) for records in post_replan_actions.values()
            ),
            "successful_post_replan_primitive_attempts": sum(
                bool(record.get("success"))
                for records in post_replan_actions.values()
                for record in records
            ),
            "episodes_using_all_three_replans": rate(len(used_max), 100),
            "episodes_terminated_max_replans_exceeded": rate(
                len(explicitly_exceeded), 100
            ),
            "episodes_with_wrong_object_holding_state": rate(
                len(wrong_object), 100
            ),
            "wrong_object_event_count": sum(len(events) for events in wrong_events.values()),
            "episodes_with_successful_wrong_object_recovery": rate(
                len(recovered_wrong_object), 100
            ),
            "wrong_object_events": {
                str(seed): events for seed, events in wrong_events.items() if events
            },
        }
    return output


def configure_style():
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


def save_figure(fig, output_dir: Path, stem: str):
    import matplotlib.pyplot as plt

    for suffix in ("pdf", "svg", "png"):
        fig.savefig(
            output_dir / f"{stem}.{suffix}",
            dpi=300 if suffix == "png" else None,
            bbox_inches="tight",
        )
    plt.close(fig)


def annotate_small_segments(ax, small_segments):
    import numpy as np

    for controller_index, segments in small_segments.items():
        if not segments:
            continue
        segments.sort(key=lambda item: item[0])
        side = -1 if controller_index == 0 else 1
        centers = np.array([center for center, _ in segments])
        text_y = centers.copy()
        for index in range(1, len(text_y)):
            text_y[index] = max(text_y[index], text_y[index - 1] + 5.2)
        text_y -= max(text_y[-1] - 102.0, 0.0)
        for index in range(len(text_y) - 2, -1, -1):
            text_y[index] = min(text_y[index], text_y[index + 1] - 5.2)
        for (center, value), label_y in zip(segments, text_y):
            ax.annotate(
                f"{int(value)}%",
                xy=(controller_index + side * 0.285, center),
                xytext=(controller_index + side * 0.47, label_y),
                ha="right" if side < 0 else "left",
                va="center",
                fontsize=10.5,
                fontweight="bold",
                color="#303030",
                arrowprops={
                    "arrowstyle": "-",
                    "color": "#555555",
                    "linewidth": 0.8,
                    "shrinkA": 2,
                    "shrinkB": 1,
                },
                annotation_clip=False,
            )


def plot_terminal_distribution(counts, output_dir: Path):
    import matplotlib.pyplot as plt
    import numpy as np

    x = np.arange(2, dtype=float)
    bottoms = np.zeros(2, dtype=float)
    fig, ax = plt.subplots(figsize=(7.0, 5.1), constrained_layout=True)
    small_segments = {0: [], 1: []}
    for key, label, color in TERMINAL_PRIMITIVES:
        values = np.array([counts[controller][key] for controller in PLANNER_CONTROLLERS])
        bars = ax.bar(
            x,
            values,
            width=0.56,
            bottom=bottoms,
            color=color,
            edgecolor="white",
            linewidth=0.9,
            label=label,
            zorder=3,
        )
        for index, (bar, value, bottom) in enumerate(zip(bars, values, bottoms)):
            if value >= 5:
                ax.text(
                    bar.get_x() + bar.get_width() / 2,
                    bottom + value / 2,
                    f"{int(value)}%",
                    ha="center",
                    va="center",
                    fontsize=10.5,
                    fontweight="bold",
                    color="white" if color in {"#C8553D", "#4C78A8"} else "#202020",
                )
            elif value > 0:
                small_segments[index].append((bottom + value / 2, value))
        bottoms += values
    if not np.allclose(bottoms, 100):
        raise ValueError(f"Terminal bars do not total 100: {bottoms}")
    annotate_small_segments(ax, small_segments)
    ax.set_title("Terminal Primitive Distribution in Planner-Based Deployment", pad=18)
    ax.text(
        0.5,
        1.015,
        "Action active or most recently attempted at termination, after replanning",
        transform=ax.transAxes,
        ha="center",
        va="bottom",
        fontsize=10,
        color="#505050",
    )
    ax.set_ylabel("Episodes (%)")
    ax.set_xticks(x, [CONTROLLER_LABELS[c] for c in PLANNER_CONTROLLERS])
    ax.set_ylim(0, 104)
    ax.set_yticks(np.arange(0, 101, 20))
    ax.grid(axis="y", color="#D9D9D9", linewidth=0.65, alpha=0.8, zorder=0)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.13), frameon=False, ncols=2)
    ax.margins(x=0.30)
    save_figure(fig, output_dir, "terminal_primitive_distribution_planner_based")


def plot_progression(statistics, output_dir: Path):
    import matplotlib.pyplot as plt
    import numpy as np

    controllers = ("scrl", "td3_bc", "flat_scrl")
    x = np.arange(3, dtype=float)
    width = 0.33
    grasp = np.array([statistics[c]["grasp"]["rate"] * 100 for c in controllers])
    placement = np.array(
        [statistics[c]["placement"]["rate"] * 100 for c in controllers]
    )
    fig, ax = plt.subplots(figsize=(8.0, 5.2), constrained_layout=True)
    bars = []
    bars.append(
        ax.bar(
            x - width / 2,
            grasp,
            width,
            color="#4C78A8",
            edgecolor="white",
            linewidth=0.8,
            label="Object 0 physical grasp",
            zorder=3,
        )
    )
    bars.append(
        ax.bar(
            x + width / 2,
            placement,
            width,
            color="#59A14F",
            edgecolor="white",
            linewidth=0.8,
            label="Object 0 placement",
            zorder=3,
        )
    )
    for bar_group, values, key in zip(bars, (grasp, placement), ("grasp", "placement")):
        for controller, bar, value in zip(controllers, bar_group, values):
            count = statistics[controller][key]["successes"]
            ax.text(
                bar.get_x() + bar.get_width() / 2,
                max(value + 1.7, 3.6),
                f"{count}/100\n({value:.0f}%)",
                ha="center",
                va="bottom",
                fontsize=10.2,
                fontweight="bold",
            )
    for index, controller in enumerate(controllers):
        conditional = statistics[controller]["placement_given_grasp"]
        ax.text(
            index,
            -0.19,
            "Placement among grasp-success episodes:\n"
            f"{conditional['successes']}/{conditional['episodes']} "
            f"({100 * conditional['rate']:.1f}%)",
            transform=ax.get_xaxis_transform(),
            ha="center",
            va="top",
            fontsize=9.5,
            color="#3A3A3A",
        )
    ax.set_title("Object 0 Grasp-to-Placement Progression", pad=18)
    ax.text(
        0.5,
        1.015,
        "Bar heights are overall episode-level success rates, not conditional transitions",
        transform=ax.transAxes,
        ha="center",
        va="bottom",
        fontsize=10,
        color="#505050",
    )
    ax.set_ylabel("Episodes with event (%)")
    ax.set_xticks(x, [CONTROLLER_LABELS[c] for c in controllers])
    ax.set_ylim(0, 100)
    ax.set_yticks(np.arange(0, 101, 20))
    ax.grid(axis="y", color="#D9D9D9", linewidth=0.65, alpha=0.8, zorder=0)
    ax.legend(loc="upper right", frameon=False, ncols=2)
    save_figure(fig, output_dir, "object0_grasp_to_placement_progression")


def plot_recovery(statistics, output_dir: Path):
    import matplotlib.pyplot as plt
    import numpy as np

    metrics = (
        ("episodes_with_replan", "At least one\nreplan"),
        (
            "episodes_with_successful_post_replan_primitive",
            "Successful primitive\nafter replanning",
        ),
        ("episodes_using_all_three_replans", "Used all three\nallowed replans"),
        (
            "episodes_with_wrong_object_holding_state",
            "Wrong-object holding\nstate after failed pick",
        ),
        (
            "episodes_with_successful_wrong_object_recovery",
            "Successful wrong-object\nrecovery",
        ),
    )
    x = np.arange(len(metrics), dtype=float)
    width = 0.34
    fig, ax = plt.subplots(figsize=(9.1, 5.0), constrained_layout=True)
    for offset, controller in ((-width / 2, "scrl"), (width / 2, "td3_bc")):
        values = np.array([statistics[controller][key]["rate"] * 100 for key, _ in metrics])
        bars = ax.bar(
            x + offset,
            values,
            width,
            color=CONTROLLER_COLORS[controller],
            edgecolor="white",
            linewidth=0.8,
            label=CONTROLLER_LABELS[controller],
            zorder=3,
        )
        for bar, value in zip(bars, values):
            ax.text(
                bar.get_x() + bar.get_width() / 2,
                max(value + 1.5, 3.2),
                f"{int(value)}%",
                ha="center",
                va="bottom",
                fontsize=10.2,
                fontweight="bold",
            )
    ax.set_title("Replanning and Recovery Outcomes", pad=18)
    ax.text(
        0.5,
        1.015,
        "Episode-level measures from logged planning attempts and symbolic states",
        transform=ax.transAxes,
        ha="center",
        va="bottom",
        fontsize=10,
        color="#505050",
    )
    ax.set_ylabel("Episodes (%)")
    ax.set_xticks(x, [label for _, label in metrics])
    ax.set_ylim(0, 110)
    ax.set_yticks(np.arange(0, 101, 20))
    ax.grid(axis="y", color="#D9D9D9", linewidth=0.65, alpha=0.8, zorder=0)
    ax.legend(loc="upper right", frameon=False, ncols=2)
    ax.margins(x=0.03)
    save_figure(fig, output_dir, "replanning_and_recovery_outcomes")


def write_progression_csv(path: Path, progression):
    fields = [
        "controller",
        "grasp_successes",
        "grasp_episodes",
        "grasp_rate",
        "placement_successes",
        "placement_episodes",
        "placement_rate",
        "placement_given_grasp_successes",
        "placement_given_grasp_episodes",
        "placement_given_grasp_rate",
    ]
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for controller, item in progression.items():
            writer.writerow(
                {
                    "controller": controller,
                    "grasp_successes": item["grasp"]["successes"],
                    "grasp_episodes": item["grasp"]["episodes"],
                    "grasp_rate": item["grasp"]["rate"],
                    "placement_successes": item["placement"]["successes"],
                    "placement_episodes": item["placement"]["episodes"],
                    "placement_rate": item["placement"]["rate"],
                    "placement_given_grasp_successes": item["placement_given_grasp"]["successes"],
                    "placement_given_grasp_episodes": item["placement_given_grasp"]["episodes"],
                    "placement_given_grasp_rate": item["placement_given_grasp"]["rate"],
                }
            )


def write_readme(path: Path, terminal_counts, terminal_sources, progression, recovery):
    lines = [
        "# Finalized Chapter 6.7 deployment figures",
        "",
        "All figures use existing completed evaluations only. No simulation was rerun.",
        "",
        "## Verified terminal primitive percentages",
        "",
        "| Controller | Object 0 pick | Object 0 placement | Object 1 pick | Object 1 placement |",
        "|---|---:|---:|---:|---:|",
    ]
    for controller in PLANNER_CONTROLLERS:
        counts = terminal_counts[controller]
        lines.append(
            f"| {CONTROLLER_LABELS[controller]} | "
            f"{counts['cluttered_pick_object0']}% | "
            f"{counts['place_sequence_object0']}% | "
            f"{counts['cluttered_pick_object1']}% | "
            f"{counts['place_sequence_object1']}% |"
        )
    lines += [
        "",
        f"`current_action` supplied the category in {terminal_sources['current_action']} episodes; the most recently attempted action was used in {terminal_sources['last_attempted_action']} planner-error episodes where no action remained active.",
        "",
        "The terminal category is measured after all replanning. It is not the furthest successfully completed stage.",
        "",
        "## Object0 progression",
        "",
        "| Controller | Grasp | Placement | Placement among grasp-success episodes |",
        "|---|---:|---:|---:|",
    ]
    for controller in ("scrl", "td3_bc", "flat_scrl"):
        item = progression[controller]
        conditional = item["placement_given_grasp"]
        lines.append(
            f"| {CONTROLLER_LABELS[controller]} | "
            f"{item['grasp']['successes']}/100 ({100*item['grasp']['rate']:.0f}%) | "
            f"{item['placement']['successes']}/100 ({100*item['placement']['rate']:.0f}%) | "
            f"{conditional['successes']}/{conditional['episodes']} "
            f"({100*conditional['rate']:.1f}%) |"
        )
    lines += [
        "",
        "The conditional column is a descriptive episode-level ratio among episodes that ever achieved a grasp. It is not a Markov transition probability or a causal estimate.",
        "",
        "Grasp and placement use the same underlying physical definitions: named-object persistent MuJoCo attachment, and `in(object0,container0)` with `handempty`, respectively. Logging scope differs: Flat SCRL checks continuously, while planner diagnostics are target-relative within the corresponding primitive. Wrong-object events can therefore be omitted from planner stage metrics.",
        "",
        "## Replanning and recovery",
        "",
        "| Statistic | SCRL + LAMA | TD3+BC + LAMA |",
        "|---|---:|---:|",
    ]
    recovery_rows = (
        ("episodes_with_replan", "Episodes with at least one replan"),
        (
            "episodes_with_successful_post_replan_primitive",
            "Episodes with a successful primitive after replanning",
        ),
        ("episodes_using_all_three_replans", "Episodes using all three replans"),
        (
            "episodes_terminated_max_replans_exceeded",
            "Episodes explicitly terminated by `max_replans_exceeded`",
        ),
        (
            "episodes_with_wrong_object_holding_state",
            "Episodes with a wrong-object holding state",
        ),
        (
            "episodes_with_successful_wrong_object_recovery",
            "Episodes with successful wrong-object recovery",
        ),
    )
    for key, label in recovery_rows:
        lines.append(
            f"| {label} | {recovery['scrl'][key]['successes']}/100 | "
            f"{recovery['td3_bc'][key]['successes']}/100 |"
        )
    lines += [
        "",
        f"Mean replans per episode were {recovery['scrl']['mean_replans']:.2f} for SCRL + LAMA and {recovery['td3_bc']['mean_replans']:.2f} for TD3+BC + LAMA.",
        "",
        "A wrong-object event is counted only when a failed pick is immediately followed by a replanned symbolic state holding a non-target object. Successful recovery requires the first executed recovery action to place that held object successfully. This definition uses recorded event histories rather than aggregate inference.",
        "",
        "Using all three allowed replans does not necessarily mean replanning caused termination. No episode ended with `max_replans_exceeded`; horizon exhaustion or planner failure occurred first.",
        "",
        "## Thesis recommendation",
        "",
        "Use the terminal primitive and object0 progression figures in the main results section. The recovery figure is useful in the discussion or failure-analysis subsection because it explains why SCRL can recover intermediate primitives without completing the full task.",
    ]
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
    output_dir.mkdir(parents=True, exist_ok=True)

    planner = {
        controller: load_results(planner_root, controller)
        for controller in PLANNER_CONTROLLERS
    }
    flat = load_results(flat_root, "flat_scrl")

    terminal_counts = {}
    terminal_sources = Counter()
    for controller, episodes in planner.items():
        values = []
        for episode in episodes.values():
            value, source = terminal_primitive(episode)
            values.append(value)
            terminal_sources[source] += 1
        terminal_counts[controller] = dict(Counter(values))
        expected = {key for key, _, _ in TERMINAL_PRIMITIVES}
        if set(terminal_counts[controller]) - expected:
            raise ValueError(
                f"Unexpected terminal categories for {controller}: "
                f"{set(terminal_counts[controller]) - expected}"
            )
        for key in expected:
            terminal_counts[controller].setdefault(key, 0)
        if sum(terminal_counts[controller].values()) != 100:
            raise ValueError(f"Terminal counts for {controller} do not total 100")

    progression = progression_statistics(planner, flat)
    recovery = recovery_statistics(planner)
    verified = {
        "sources": {
            "planner": str(planner_root),
            "flat": str(flat_root),
        },
        "terminal_primitive_counts": terminal_counts,
        "terminal_classification_sources": dict(terminal_sources),
        "object0_progression": progression,
        "replanning_and_recovery": recovery,
        "definitions": {
            "terminal": (
                "current_action at termination, or the most recently attempted action "
                "when planner failure leaves no current action"
            ),
            "wrong_object": (
                "failed pick followed immediately by a replanned symbolic state "
                "holding a non-target object"
            ),
        },
    }
    (output_dir / "verified_statistics.json").write_text(
        json.dumps(verified, indent=2) + "\n"
    )
    write_progression_csv(output_dir / "object0_progression.csv", progression)
    write_readme(
        output_dir / "README.md",
        terminal_counts,
        terminal_sources,
        progression,
        recovery,
    )

    configure_style()
    plot_terminal_distribution(terminal_counts, output_dir)
    plot_progression(progression, output_dir)
    plot_recovery(recovery, output_dir)

    print(
        json.dumps(
            {
                "output_dir": str(output_dir),
                "terminal_counts": terminal_counts,
                "progression": {
                    controller: {
                        key: value
                        for key, value in item.items()
                        if key in {"grasp", "placement", "placement_given_grasp"}
                    }
                    for controller, item in progression.items()
                },
                "recovery": {
                    controller: {
                        "mean_replans": item["mean_replans"],
                        "episodes_with_replan": item["episodes_with_replan"],
                        "successful_post_replan": item[
                            "episodes_with_successful_post_replan_primitive"
                        ],
                        "used_all_three": item["episodes_using_all_three_replans"],
                        "wrong_object": item[
                            "episodes_with_wrong_object_holding_state"
                        ],
                        "wrong_object_recovered": item[
                            "episodes_with_successful_wrong_object_recovery"
                        ],
                    }
                    for controller, item in recovery.items()
                },
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
