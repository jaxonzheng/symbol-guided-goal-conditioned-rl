"""Utilities for recording and plotting final pick-alignment errors."""

import csv
import json
import os

import numpy as np

from pddl_modules.pddl_predicates_success_conditions import (
    ALIGN_SUCCESS_FRONT_MARGIN,
    ALIGN_SUCCESS_X_TOLERANCE,
    ALIGN_SUCCESS_Z_OFFSET,
    ALIGN_SUCCESS_Z_TOLERANCE,
    relaxed_alignment_success_details,
)


CSV_FIELDS = (
    "source",
    "epoch",
    "episode",
    "dx_m",
    "dy_m",
    "dz_m",
    "z_error_m",
    "target_error_m",
    "threshold_violation_m",
    "x_aligned",
    "in_front",
    "z_aligned",
    "success",
    "relaxed_x_aligned",
    "relaxed_in_front",
    "relaxed_z_aligned",
    "relaxed_success",
    "y_failure",
)


def alignment_row(info, episode, source="policy", epoch=None):
    """Recompute alignment metrics from one rollout's final env_info."""
    if not all(key in info for key in ("dx", "dy", "dz")):
        return None

    dx = float(info["dx"])
    dy = float(info["dy"])
    dz = float(info["dz"])
    z_error = dz - ALIGN_SUCCESS_Z_OFFSET
    target_dy = ALIGN_SUCCESS_FRONT_MARGIN / 2.0

    x_violation = max(abs(dx) - ALIGN_SUCCESS_X_TOLERANCE, 0.0)
    y_violation = max(-dy, dy - ALIGN_SUCCESS_FRONT_MARGIN, 0.0)
    z_violation = max(abs(z_error) - ALIGN_SUCCESS_Z_TOLERANCE, 0.0)

    x_aligned = abs(dx) <= ALIGN_SUCCESS_X_TOLERANCE
    in_front = 0.0 < dy <= ALIGN_SUCCESS_FRONT_MARGIN
    z_aligned = abs(z_error) <= ALIGN_SUCCESS_Z_TOLERANCE
    relaxed_success, relaxed_info = relaxed_alignment_success_details(
        np.asarray([dx, dy, dz]), np.zeros(3))
    if dy <= 0.0:
        y_failure = "behind"
    elif dy > ALIGN_SUCCESS_FRONT_MARGIN:
        y_failure = "too_far_front"
    else:
        y_failure = "pass"

    return {
        "source": source,
        "epoch": "" if epoch is None else int(epoch),
        "episode": int(episode),
        "dx_m": dx,
        "dy_m": dy,
        "dz_m": dz,
        "z_error_m": z_error,
        "target_error_m": float(np.linalg.norm([dx, dy - target_dy, z_error])),
        "threshold_violation_m": float(np.linalg.norm([
            x_violation, y_violation, z_violation
        ])),
        "x_aligned": int(x_aligned),
        "in_front": int(in_front),
        "z_aligned": int(z_aligned),
        "success": int(x_aligned and in_front and z_aligned),
        "relaxed_x_aligned": int(relaxed_info["x_aligned"]),
        "relaxed_in_front": int(relaxed_info["in_front"]),
        "relaxed_z_aligned": int(relaxed_info["z_aligned"]),
        "relaxed_success": int(relaxed_success),
        "y_failure": y_failure,
    }


def rows_from_paths(paths, source="policy", epoch=None):
    rows = []
    for episode, path in enumerate(paths):
        infos = path.get("env_infos", [])
        if not infos:
            continue
        row = alignment_row(
            infos[-1], episode=episode, source=source, epoch=epoch)
        if row is not None:
            rows.append(row)
    return rows


def write_rows_csv(rows, path):
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    with open(path, "w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=CSV_FIELDS)
        writer.writeheader()
        writer.writerows(rows)


def read_rows_csv(path):
    numeric_fields = {
        "episode", "dx_m", "dy_m", "dz_m", "z_error_m",
        "target_error_m", "threshold_violation_m", "x_aligned",
        "in_front", "z_aligned", "success", "relaxed_x_aligned",
        "relaxed_in_front", "relaxed_z_aligned", "relaxed_success",
    }
    rows = []
    with open(path, newline="") as handle:
        for raw in csv.DictReader(handle):
            row = dict(raw)
            for key in numeric_fields:
                if key in row and row[key] != "":
                    row[key] = float(row[key])
            # Recompute classifications from raw coordinates so CSV files
            # remain valid if the analysis criteria are corrected later.
            if all(key in row for key in ("dx_m", "dy_m", "dz_m")):
                recomputed = alignment_row(
                    {"dx": row["dx_m"], "dy": row["dy_m"],
                     "dz": row["dz_m"]},
                    episode=int(row.get("episode", len(rows))),
                    source=row.get("source", "policy"),
                    epoch=(row.get("epoch") if row.get("epoch") != "" else None),
                )
                rows.append(recomputed)
            else:
                rows.append(row)
    return rows


def summarize_rows(rows):
    if not rows:
        return {"episodes": 0}

    summary = {"episodes": len(rows)}
    for key in (
            "dx_m", "dy_m", "z_error_m", "target_error_m",
            "threshold_violation_m"):
        values = np.asarray([float(row[key]) for row in rows])
        summary[key] = {
            "mean": float(values.mean()),
            "std": float(values.std()),
            "min": float(values.min()),
            "median": float(np.median(values)),
            "max": float(values.max()),
        }
    for key in (
            "x_aligned", "in_front", "z_aligned", "success",
            "relaxed_x_aligned", "relaxed_in_front", "relaxed_z_aligned",
            "relaxed_success"):
        summary[key + "_rate"] = float(np.mean([
            float(row[key]) for row in rows
        ]))
    summary["y_behind_rate"] = float(np.mean([
        row["y_failure"] == "behind" for row in rows
    ]))
    summary["y_too_far_front_rate"] = float(np.mean([
        row["y_failure"] == "too_far_front" for row in rows
    ]))
    return summary


def write_summary_json(rows, path):
    with open(path, "w") as handle:
        json.dump(summarize_rows(rows), handle, indent=2, sort_keys=True)


def plot_alignment_distributions(named_rows, path, bins=30):
    """Plot comparable, normalized endpoint distributions.

    Each source is normalized independently because policy and demonstration
    sets commonly contain different numbers of episodes. For large datasets,
    the displayed range covers the union of each source's central 95 percent;
    clipped outliers are reported on the corresponding panel.
    """
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    specs = (
        ("dx_m", "Final X error", (-ALIGN_SUCCESS_X_TOLERANCE,
                                     ALIGN_SUCCESS_X_TOLERANCE)),
        ("dy_m", "Final Y offset", (0.0, ALIGN_SUCCESS_FRONT_MARGIN)),
        ("z_error_m", "Final Z target error", (-ALIGN_SUCCESS_Z_TOLERANCE,
                                                 ALIGN_SUCCESS_Z_TOLERANCE)),
        ("target_error_m", "Final 3D target error", None),
    )
    fig, axes = plt.subplots(2, 2, figsize=(11, 8))
    for axis, (key, title, limits) in zip(axes.flat, specs):
        values_by_label = {
            label: np.asarray([float(row[key]) for row in rows]) * 100.0
            for label, rows in named_rows.items()
            if rows
        }
        range_candidates = []
        for values_cm in values_by_label.values():
            if values_cm.size > 100:
                range_candidates.append(np.quantile(values_cm, [0.025, 0.975]))
            elif values_cm.size:
                range_candidates.append([values_cm.min(), values_cm.max()])
        if not range_candidates:
            continue

        display_min = min(candidate[0] for candidate in range_candidates)
        display_max = max(candidate[1] for candidate in range_candidates)
        if limits is not None:
            display_min = min(display_min, limits[0] * 100.0)
            display_max = max(display_max, limits[1] * 100.0)
        else:
            display_min = min(display_min, 0.0)
        span = max(display_max - display_min, 1e-6)
        display_min -= 0.05 * span
        display_max += 0.05 * span
        bin_edges = np.linspace(display_min, display_max, bins + 1)

        clipped_labels = []
        for label, values_cm in values_by_label.items():
            visible = values_cm[
                (values_cm >= display_min) & (values_cm <= display_max)
            ]
            weights = np.full(visible.shape, 100.0 / values_cm.size)
            axis.hist(
                visible,
                bins=bin_edges,
                weights=weights,
                alpha=0.5,
                label=f"{label} (n={values_cm.size})",
            )
            clipped = values_cm.size - visible.size
            if clipped:
                clipped_labels.append(f"{label}: {clipped} outliers outside view")
        if limits is not None:
            for limit in limits:
                axis.axvline(limit * 100.0, color="black", linestyle="--",
                             linewidth=1)
        if clipped_labels:
            axis.text(
                0.02, 0.98, "\n".join(clipped_labels),
                transform=axis.transAxes, va="top", fontsize=8,
            )
        axis.set_xlim(display_min, display_max)
        axis.set_title(title)
        axis.set_xlabel("Error / offset (cm)")
        axis.set_ylabel("Episodes (%)")
        axis.grid(alpha=0.2)
        axis.legend()
    fig.suptitle(
        "Normalized final-error distributions; dashed lines are success limits",
        fontsize=11,
    )
    fig.tight_layout()
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    fig.savefig(path, dpi=180)
    plt.close(fig)


def log_rows_to_wandb(rows, epoch):
    """Log raw endpoint distributions when an active W&B run is available."""
    try:
        import wandb
        if getattr(wandb, "run", None) is None or not rows:
            return
        payload = {"epoch": epoch}
        for key in ("dx_m", "dy_m", "z_error_m", "target_error_m"):
            values_cm = np.asarray([float(row[key]) for row in rows]) * 100.0
            payload[f"eval/alignment/{key}_distribution_cm"] = wandb.Histogram(
                values_cm)
        summary = summarize_rows(rows)
        payload.update({
            "eval/alignment/y_behind_rate": summary["y_behind_rate"],
            "eval/alignment/y_too_far_front_rate": summary[
                "y_too_far_front_rate"],
            "eval/alignment/relaxed_success_rate": summary[
                "relaxed_success_rate"],
        })
        wandb.log(payload)
    except Exception as error:
        print(f"WARNING: alignment histogram W&B logging failed: {error}")


class AlignmentEndpointSaveFunction:
    """Save lightweight endpoint diagnostics before the collector is cleared."""

    def __init__(self, path_collector, logdir):
        self.path_collector = path_collector
        self.output_dir = os.path.join(logdir, "alignment_endpoints")

    def __call__(self, algorithm, epoch):
        paths = self.path_collector.get_epoch_paths()
        rows = rows_from_paths(paths, source="policy", epoch=epoch)
        if not rows:
            return

        os.makedirs(self.output_dir, exist_ok=True)
        stem = os.path.join(self.output_dir, f"epoch_{epoch}")
        write_rows_csv(rows, stem + ".csv")
        write_summary_json(rows, stem + "_summary.json")
        try:
            plot_alignment_distributions(
                {"policy": rows}, stem + "_distribution.png")
        except Exception as error:
            print(f"WARNING: alignment distribution plot failed: {error}")
        log_rows_to_wandb(rows, epoch)
        print(f"Saved {len(rows)} alignment endpoints to {stem}.csv")
