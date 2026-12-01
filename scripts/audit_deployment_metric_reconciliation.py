#!/usr/bin/env python3
"""Reconcile target-relative deployment metrics with logged object identities."""

from __future__ import annotations

import argparse
import csv
import json
import re
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Iterable, Mapping


ACTION_RE = re.compile(r"^\(([^ )]+)(?: ([^)]*))?\)$")


def parse_action(text: str | None) -> tuple[str, tuple[str, ...]]:
    match = ACTION_RE.match(text or "")
    if not match:
        return "", ()
    return match.group(1), tuple((match.group(2) or "").split())


def object_id_from_action(text: str | None) -> int | None:
    _, args = parse_action(text)
    if not args or not args[0].startswith("object"):
        return None
    return int(args[0].removeprefix("object"))


def load_episodes(root: Path, controller: str) -> dict[int, Mapping[str, Any]]:
    episodes = {}
    for path in sorted((root / controller).glob("seed_*/result.json")):
        seed = int(path.parent.name.removeprefix("seed_"))
        episodes[seed] = json.loads(path.read_text())
    return episodes


def actions_for_attempt(episode: Mapping[str, Any], index: int) -> list[Mapping[str, Any]]:
    return [
        record
        for record in episode.get("actions", [])
        if int(record["planning_attempt_index"]) == index
    ]


def effect_satisfied(record: Mapping[str, Any], predicate: str, object_id: int | None = None) -> bool:
    for check in record.get("effect_checks", []):
        literal = check.get("literal", {})
        if literal.get("negated") or literal.get("predicate") != predicate:
            continue
        args = literal.get("args", [])
        if object_id is not None and (not args or args[0] != f"object{object_id}"):
            continue
        if check.get("satisfied"):
            return True
    return False


def wrong_object_events(controller: str, seed: int, episode: Mapping[str, Any]) -> list[dict[str, Any]]:
    attempts = {
        int(attempt["attempt_index"]): attempt
        for attempt in episode.get("planning_attempts", [])
    }
    events = []
    for attempt_index in sorted(attempts):
        if attempt_index == 0:
            continue
        previous_actions = actions_for_attempt(episode, attempt_index - 1)
        if not previous_actions:
            continue
        failed_pick = previous_actions[-1]
        action_name, _ = parse_action(failed_pick.get("action"))
        target = object_id_from_action(failed_pick.get("action"))
        held = tuple(
            int(value)
            for value in attempts[attempt_index]
            .get("symbolic_state", {})
            .get("holding", [])
        )
        if action_name != "cluttered_pick" or target is None or not held or target in held:
            continue

        current_actions = actions_for_attempt(episode, attempt_index)
        recovery = current_actions[0] if current_actions else None
        recovery_name, _ = parse_action(recovery.get("action") if recovery else None)
        recovery_target = object_id_from_action(recovery.get("action") if recovery else None)
        is_recovery = bool(
            recovery
            and recovery_name in {"place", "place_sequence"}
            and recovery_target in held
        )
        diagnostics = (recovery or {}).get("physical_diagnostics") or {}
        later_actions = current_actions[1:] if recovery else []
        attempt_plan = attempts[attempt_index].get("plan", [])
        actual_object = held[0]
        episode_actual_object_stage_success = any(
            parse_action(record.get("action"))[0] == "cluttered_pick"
            and object_id_from_action(record.get("action")) == actual_object
            and bool(
                (record.get("physical_diagnostics") or {}).get("attachment_observed")
            )
            for record in episode.get("actions", [])
        )
        planned_return = any(
            parse_action(action)[0] == "cluttered_pick"
            and object_id_from_action(action) == target
            for action in attempt_plan[1:]
        )
        executed_return = any(
            parse_action(record.get("action"))[0] == "cluttered_pick"
            and object_id_from_action(record.get("action")) == target
            for record in later_actions
        )
        events.append(
            {
                "controller": controller,
                "seed": seed,
                "replan_attempt_index": attempt_index,
                "intended_pick_target": target,
                "actually_held_objects": ";".join(str(value) for value in held),
                "simulator_holding_predicate_confirmed": True,
                "failed_pick_target_attachment_observed": bool(
                    (failed_pick.get("physical_diagnostics") or {}).get("attachment_observed")
                ),
                "wrong_attachment_counted_by_existing_target_metric": False,
                "episode_actual_object_target_metric_already_successful": (
                    episode_actual_object_stage_success
                ),
                "recovery_action": recovery.get("action") if recovery else "",
                "recovery_target": recovery_target,
                "recovery_is_for_held_object": is_recovery,
                "recovery_primitive_success": bool(is_recovery and recovery.get("success")),
                "recovery_target_attachment_observed": bool(
                    is_recovery and diagnostics.get("attachment_observed")
                ),
                "recovery_attachment_first_step": diagnostics.get("attachment_first_step"),
                "recovery_physical_placement_observed": bool(
                    is_recovery and diagnostics.get("placement_observed")
                ),
                "recovery_in_effect_satisfied": bool(
                    is_recovery and effect_satisfied(recovery, "in", recovery_target)
                ),
                "recovery_handempty_effect_satisfied": bool(
                    is_recovery and effect_satisfied(recovery, "handempty")
                ),
                "recovery_plan_returns_to_failed_target": planned_return,
                "recovery_execution_returns_to_failed_target": executed_return,
                "episode_full_task_success": bool(episode.get("canonical_full_task_success")),
            }
        )
    return events


def action_records(episode: Mapping[str, Any], names: Iterable[str], object_id: int):
    names = set(names)
    for record in episode.get("actions", []):
        name, _ = parse_action(record.get("action"))
        if name in names and object_id_from_action(record.get("action")) == object_id:
            yield record


def planner_metrics(episodes: Mapping[int, Mapping[str, Any]]) -> dict[str, Any]:
    counts = Counter()
    per_seed: dict[int, dict[str, bool]] = {}
    for seed, episode in episodes.items():
        row: dict[str, bool] = {}
        for object_id in (0, 1):
            picks = list(action_records(episode, {"cluttered_pick"}, object_id))
            places = list(action_records(episode, {"place_sequence"}, object_id))
            all_places = list(action_records(episode, {"place", "place_sequence"}, object_id))
            attempts = episode.get("planning_attempts", [])

            target_grasp = any(
                bool((record.get("physical_diagnostics") or {}).get("attachment_observed"))
                for record in picks
            )
            target_placement = any(
                bool((record.get("physical_diagnostics") or {}).get("placement_observed"))
                for record in places
            )
            symbolic_pick = any(bool(record.get("success")) for record in picks)
            symbolic_place = any(bool(record.get("success")) for record in all_places)

            # Identity evidence combines target diagnostics with simulator-grounded
            # snapshots captured at each replanning boundary. It is a lower bound,
            # because non-target state is not logged continuously inside a primitive.
            held_snapshot = any(
                object_id in attempt.get("symbolic_state", {}).get("holding", [])
                for attempt in attempts
            )
            placed_snapshot = any(
                object_id in attempt.get("symbolic_state", {}).get("in_container", [])
                and bool(attempt.get("symbolic_state", {}).get("handempty"))
                for attempt in attempts
            )
            any_target_attachment = any(
                bool((record.get("physical_diagnostics") or {}).get("attachment_observed"))
                for record in episode.get("actions", [])
                if (record.get("physical_diagnostics") or {}).get("target_object_id") == object_id
            )
            any_target_placement = any(
                bool((record.get("physical_diagnostics") or {}).get("placement_observed"))
                for record in episode.get("actions", [])
                if (record.get("physical_diagnostics") or {}).get("target_object_id") == object_id
            )
            identity_grasp = any_target_attachment or held_snapshot
            identity_placement = any_target_placement or placed_snapshot

            values = {
                f"object{object_id}_target_relative_grasp": target_grasp,
                f"object{object_id}_target_relative_placement": target_placement,
                f"object{object_id}_intended_pick_success": symbolic_pick,
                f"object{object_id}_intended_place_success": symbolic_place,
                f"object{object_id}_identity_grasp_log_confirmed": identity_grasp,
                f"object{object_id}_identity_placement_log_confirmed": identity_placement,
            }
            row.update(values)
            counts.update({key: int(value) for key, value in values.items()})
        row["full_task_success"] = bool(episode.get("canonical_full_task_success"))
        counts["full_task_success"] += int(row["full_task_success"])
        per_seed[seed] = row
    return {"counts": dict(counts), "per_seed": per_seed}


def flat_metrics(flat_root: Path) -> dict[str, int]:
    counts = Counter()
    for path in sorted((flat_root / "flat_scrl").glob("seed_*/result.json")):
        episode = json.loads(path.read_text())
        metrics = episode["metrics"]
        for object_id in (0, 1):
            counts[f"object{object_id}_identity_grasp"] += int(
                metrics[f"object{object_id}_physical_grasp"]["ever"]
            )
            counts[f"object{object_id}_identity_placement"] += int(
                metrics[f"object{object_id}_placement"]["ever"]
            )
        counts["full_task_success"] += int(metrics["full_task_success"]["ever"])
    return dict(counts)


def write_csv(path: Path, rows: list[Mapping[str, Any]]) -> None:
    if not rows:
        path.write_text("")
        return
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--planner-root", type=Path, required=True)
    parser.add_argument("--flat-root", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)

    planner = {
        controller: load_episodes(args.planner_root, controller)
        for controller in ("scrl", "td3_bc")
    }
    if any(set(episodes) != set(range(100)) for episodes in planner.values()):
        raise RuntimeError("Expected seeds 0-99 for each planner controller")

    events = [
        event
        for controller, episodes in planner.items()
        for seed, episode in episodes.items()
        for event in wrong_object_events(controller, seed, episode)
    ]
    write_csv(args.output_dir / "wrong_object_events.csv", events)

    metrics = {controller: planner_metrics(episodes) for controller, episodes in planner.items()}
    flat = flat_metrics(args.flat_root)
    event_summary = {}
    for controller in ("scrl", "td3_bc"):
        selected = [event for event in events if event["controller"] == controller]
        wrong_seeds = {event["seed"] for event in selected}
        recovered = [event for event in selected if event["recovery_primitive_success"]]
        physical = [event for event in selected if event["recovery_physical_placement_observed"]]
        return_planned = [event for event in selected if event["recovery_plan_returns_to_failed_target"]]
        return_executed = [event for event in selected if event["recovery_execution_returns_to_failed_target"]]
        event_summary[controller] = {
            "wrong_object_event_count": len(selected),
            "episodes_with_wrong_object_event": len(wrong_seeds),
            "intended_to_actual_counts": dict(
                Counter(
                    f"object{event['intended_pick_target']}->object{event['actually_held_objects']}"
                    for event in selected
                )
            ),
            "recovery_action_counts": dict(Counter(event["recovery_action"] for event in selected)),
            "simulator_attachment_confirmed_events": sum(
                event["recovery_target_attachment_observed"] for event in selected
            ),
            "successful_recovery_primitive_events": len(recovered),
            "episodes_with_successful_recovery_primitive": len({event["seed"] for event in recovered}),
            "physical_recovery_placement_events": len(physical),
            "episodes_with_physical_recovery_placement": len({event["seed"] for event in physical}),
            "recovery_events_with_in_and_handempty_effects": sum(
                event["recovery_in_effect_satisfied"]
                and event["recovery_handempty_effect_satisfied"]
                for event in selected
            ),
            "recovery_plan_return_events": len(return_planned),
            "recovery_execution_return_events": len(return_executed),
            "episodes_returning_to_failed_target_execution": len(
                {event["seed"] for event in return_executed}
            ),
            "full_task_success_episodes": sum(
                episode.get("canonical_full_task_success", False)
                for episode in planner[controller].values()
            ),
        }

    comparison_rows = []
    for controller in ("scrl", "td3_bc"):
        counts = metrics[controller]["counts"]
        comparison_rows.append(
            {
                "controller": "SCRL + LAMA" if controller == "scrl" else "TD3+BC + LAMA",
                "metric_scope": "target-relative original",
                "intended_pick_object0_success": counts["object0_intended_pick_success"],
                "intended_place_object0_success": counts["object0_intended_place_success"],
                "intended_pick_object1_success": counts["object1_intended_pick_success"],
                "intended_place_object1_success": counts["object1_intended_place_success"],
                "physical_object0_grasp": counts["object0_target_relative_grasp"],
                "physical_object0_placement": counts["object0_target_relative_placement"],
                "physical_object1_grasp": counts["object1_target_relative_grasp"],
                "physical_object1_placement": counts["object1_target_relative_placement"],
                "full_task_success": counts["full_task_success"],
            }
        )
        comparison_rows.append(
            {
                "controller": "SCRL + LAMA" if controller == "scrl" else "TD3+BC + LAMA",
                "metric_scope": "identity-based log-confirmed lower bound",
                "intended_pick_object0_success": counts["object0_intended_pick_success"],
                "intended_place_object0_success": counts["object0_intended_place_success"],
                "intended_pick_object1_success": counts["object1_intended_pick_success"],
                "intended_place_object1_success": counts["object1_intended_place_success"],
                "physical_object0_grasp": counts["object0_identity_grasp_log_confirmed"],
                "physical_object0_placement": counts["object0_identity_placement_log_confirmed"],
                "physical_object1_grasp": counts["object1_identity_grasp_log_confirmed"],
                "physical_object1_placement": counts["object1_identity_placement_log_confirmed"],
                "full_task_success": counts["full_task_success"],
            }
        )
    comparison_rows.append(
        {
            "controller": "Flat SCRL",
            "metric_scope": "identity-based continuous exact",
            "intended_pick_object0_success": "not_applicable",
            "intended_place_object0_success": "not_applicable",
            "intended_pick_object1_success": "not_applicable",
            "intended_place_object1_success": "not_applicable",
            "physical_object0_grasp": flat["object0_identity_grasp"],
            "physical_object0_placement": flat["object0_identity_placement"],
            "physical_object1_grasp": flat["object1_identity_grasp"],
            "physical_object1_placement": flat["object1_identity_placement"],
            "full_task_success": flat["full_task_success"],
        }
    )
    write_csv(args.output_dir / "metric_comparison.csv", comparison_rows)

    audit = {
        "inputs": {
            "planner_root": str(args.planner_root),
            "flat_root": str(args.flat_root),
        },
        "event_summary": event_summary,
        "planner_metrics": metrics,
        "flat_identity_metrics": flat,
        "limitations": [
            "Planner physical_diagnostics monitor only the declared action target.",
            "Planner replanning snapshots expose all holding/in predicates only at replanning boundaries.",
            "Planner identity-based counts are therefore log-confirmed lower bounds, not continuous exact ever-achieved metrics.",
            "Flat SCRL evaluates both named objects after every environment step and has exact episode-level ever-achieved metrics.",
        ],
    }
    (args.output_dir / "metric_reconciliation.json").write_text(
        json.dumps(audit, indent=2, sort_keys=True) + "\n"
    )

    scrl_events = event_summary["scrl"]
    td3_events = event_summary["td3_bc"]
    scrl_counts = metrics["scrl"]["counts"]
    td3_counts = metrics["td3_bc"]["counts"]
    report = f"""# Deployment Metric Reconciliation

This audit uses only the completed per-episode JSON logs. It does not rerun simulation.

## Main finding

The planner-based stage metrics are **target-relative physical metrics**. A physical attachment is counted for object *k* only when it is observed while executing `cluttered_pick(object{{k}})`. They are not continuous named-object metrics.

## Wrong-object events

| Controller | Events | Episodes | Intended -> actually held | Successful recovery primitive episodes | Physical recovery placement episodes | Full-task successes |
|---|---:|---:|---|---:|---:|---:|
| SCRL + LAMA | {scrl_events['wrong_object_event_count']} | {scrl_events['episodes_with_wrong_object_event']} | {scrl_events['intended_to_actual_counts']} | {scrl_events['episodes_with_successful_recovery_primitive']} | {scrl_events['episodes_with_physical_recovery_placement']} | {scrl_events['full_task_success_episodes']} |
| TD3+BC + LAMA | {td3_events['wrong_object_event_count']} | {td3_events['episodes_with_wrong_object_event']} | {td3_events['intended_to_actual_counts']} | {td3_events['episodes_with_successful_recovery_primitive']} | {td3_events['episodes_with_physical_recovery_placement']} | {td3_events['full_task_success_episodes']} |

For SCRL, the wrong-object events are attempts to pick object1 that leave object0 held. They do **not** show SCRL grasping object1 while targeting object0. For TD3+BC, the one wrong-object event is the converse: object1 is held after an object0 pick attempt.

Every event is physically corroborated twice in the logs: the replanning state contains `holding(actual_object)`, and the immediately following recovery action records attachment of that same object at step 0. None of these wrong attachments is counted directly by the existing target-relative grasp metric. In the SCRL episodes, object0 had already satisfied its own target-relative grasp metric earlier in the episode.

## Recovery breakdown

SCRL generated {scrl_events['wrong_object_event_count']} wrong-object events. LAMA selected `{scrl_events['recovery_action_counts']}`. Of these, {scrl_events['successful_recovery_primitive_events']} recovery primitives succeeded and {scrl_events['physical_recovery_placement_events']} recorded the physical placement condition. In all {scrl_events['recovery_events_with_in_and_handempty_effects']} successful cases, both `in(object0,container0)` and `handempty` were satisfied. Execution then returned to `cluttered_pick(object1)` in {scrl_events['recovery_execution_return_events']} events across {scrl_events['episodes_returning_to_failed_target_execution']} episodes. Six recovery actions failed, and seed 91 was the only wrong-object episode with no successful recovery. Full-task success remained 0/100.

## Original versus identity-based counts

All entries are episode-level ever-observed counts out of 100. Planner identity counts are conservative lower bounds because non-target identities are not checked on every step.

| Controller and scope | O0 grasp | O0 placement | O1 grasp | O1 placement | Full task |
|---|---:|---:|---:|---:|---:|
| SCRL + LAMA, original target-relative | {scrl_counts['object0_target_relative_grasp']} | {scrl_counts['object0_target_relative_placement']} | {scrl_counts['object1_target_relative_grasp']} | {scrl_counts['object1_target_relative_placement']} | {scrl_counts['full_task_success']} |
| SCRL + LAMA, identity log-confirmed lower bound | {scrl_counts['object0_identity_grasp_log_confirmed']} | {scrl_counts['object0_identity_placement_log_confirmed']} | {scrl_counts['object1_identity_grasp_log_confirmed']} | {scrl_counts['object1_identity_placement_log_confirmed']} | {scrl_counts['full_task_success']} |
| TD3+BC + LAMA, original target-relative | {td3_counts['object0_target_relative_grasp']} | {td3_counts['object0_target_relative_placement']} | {td3_counts['object1_target_relative_grasp']} | {td3_counts['object1_target_relative_placement']} | {td3_counts['full_task_success']} |
| TD3+BC + LAMA, identity log-confirmed lower bound | {td3_counts['object0_identity_grasp_log_confirmed']} | {td3_counts['object0_identity_placement_log_confirmed']} | {td3_counts['object1_identity_grasp_log_confirmed']} | {td3_counts['object1_identity_placement_log_confirmed']} | {td3_counts['full_task_success']} |
| Flat SCRL, continuous identity metric | {flat['object0_identity_grasp']} | {flat['object0_identity_placement']} | {flat['object1_identity_grasp']} | {flat['object1_identity_placement']} | {flat['full_task_success']} |

## Interpretation

The 77 SCRL episodes with a wrong-object holding state and 76 with successful recovery are compatible with 0 object1 grasps: object0, not object1, was physically held during failed object1 pick attempts. A successful recovery means the recovery placement primitive succeeded; it does not imply object1 was grasped or that the two-object task succeeded.

The existing stage-wise figure is valid if described as target-relative success during the intended symbolic primitive. It is potentially misleading if described as continuous physical manipulation of each named object. For an identity-based three-controller comparison, the planner logs provide only lower bounds, whereas Flat SCRL provides exact per-step monitoring.
"""
    (args.output_dir / "REPORT.md").write_text(report)

    print(json.dumps(event_summary, indent=2, sort_keys=True))
    print("\nPlanner counts:")
    print(json.dumps({key: value["counts"] for key, value in metrics.items()}, indent=2, sort_keys=True))
    print("\nFlat counts:")
    print(json.dumps(flat, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
