#!/usr/bin/env python3
"""Create a mixed align dataset with extra z-descent-only samples.

The z-descent samples keep the object and goal state unchanged, but replace the
initial EE pose with the goal x/y and a high reset-like z. This produces demos
where the robot starts horizontally aligned and only needs to finish the descent.
"""

import argparse
import copy
import json
from pathlib import Path

import numpy as np


DEFAULT_HIGH_EE_Z = 0.864519479


def make_z_descent_sample(sample, high_ee_z):
    z_sample = copy.deepcopy(sample)
    initial_state = z_sample["initial_state"]
    goal_state = z_sample["goal_state"]
    goal_ee = goal_state["ee_pos"]

    initial_state["ee_pos"] = [
        float(goal_ee[0]),
        float(goal_ee[1]),
        float(high_ee_z),
    ]
    initial_state["gripper_state"] = goal_state.get("gripper_state", "open")

    z_sample["descriptor_type"] = "align_z_descent"
    z_sample["z_descent_source"] = sample.get("descriptor_type", "normal_align")
    return z_sample


def main():
    parser = argparse.ArgumentParser(
        description="Mix normal align samples with x/y-aligned z-descent samples."
    )
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--z-descent-fraction",
        type=float,
        default=0.30,
        help="Fraction of output samples that should be z-descent-only.",
    )
    parser.add_argument(
        "--num-samples",
        type=int,
        default=None,
        help="Total output samples. Defaults to the input sample count.",
    )
    parser.add_argument(
        "--high-ee-z",
        type=float,
        default=DEFAULT_HIGH_EE_Z,
        help="Initial EE z for z-descent samples.",
    )
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    if not 0.0 <= args.z_descent_fraction <= 1.0:
        raise ValueError("--z-descent-fraction must be in [0, 1]")

    with args.input.open() as f:
        data = json.load(f)

    samples = data.get("samples", [])
    if not samples:
        raise ValueError(f"No samples found in {args.input}")

    rng = np.random.default_rng(args.seed)
    num_output = args.num_samples or len(samples)
    num_z = int(round(num_output * args.z_descent_fraction))
    num_normal = num_output - num_z

    normal_indices = rng.integers(0, len(samples), size=num_normal)
    z_indices = rng.integers(0, len(samples), size=num_z)

    mixed_samples = []
    for idx in normal_indices:
        normal = copy.deepcopy(samples[int(idx)])
        normal.setdefault("descriptor_type", "normal_align")
        mixed_samples.append(normal)
    for idx in z_indices:
        mixed_samples.append(make_z_descent_sample(samples[int(idx)], args.high_ee_z))

    rng.shuffle(mixed_samples)

    output_data = copy.deepcopy(data)
    output_data["samples"] = mixed_samples
    output_data["num_samples"] = len(mixed_samples)
    output_data["mixing"] = {
        "source": str(args.input),
        "num_normal": int(num_normal),
        "num_z_descent": int(num_z),
        "z_descent_fraction": float(args.z_descent_fraction),
        "high_ee_z": float(args.high_ee_z),
        "seed": int(args.seed),
    }

    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w") as f:
        json.dump(output_data, f, indent=2)

    print(f"Wrote {len(mixed_samples)} mixed samples to {args.output}")
    print(
        f"  normal={num_normal}, z_descent={num_z}, "
        f"fraction={num_z / max(len(mixed_samples), 1):.3f}"
    )


if __name__ == "__main__":
    main()
