"""RL/evaluation success conditions for PDDL-inspired tasks.

Primary success uses the same thresholds as symbolic state extraction. Looser
thresholds are retained only as explicitly named near-success diagnostics.
"""

from __future__ import annotations

from typing import Dict, Tuple

import numpy as np

from pddl_modules.pddl_predicates import (
    ALIGNMENT_FRONT_MARGIN,
    ALIGNMENT_X_TOLERANCE,
    ALIGNMENT_Z_OFFSET,
    ALIGNMENT_Z_TOLERANCE,
    check_holding,
    check_on_table,
)

# Canonical RL success must match the symbolic PDDL predicate exactly.
ALIGN_SUCCESS_X_TOLERANCE = ALIGNMENT_X_TOLERANCE
ALIGN_SUCCESS_FRONT_MARGIN = ALIGNMENT_FRONT_MARGIN
ALIGN_SUCCESS_Z_OFFSET = ALIGNMENT_Z_OFFSET
ALIGN_SUCCESS_Z_TOLERANCE = ALIGNMENT_Z_TOLERANCE

# Historical relaxed thresholds are diagnostic only and never define success.
RELAXED_ALIGN_SUCCESS_X_TOLERANCE = 0.03
RELAXED_ALIGN_SUCCESS_FRONT_MARGIN = 0.03
RELAXED_ALIGN_SUCCESS_Z_OFFSET = ALIGNMENT_Z_OFFSET
RELAXED_ALIGN_SUCCESS_Z_TOLERANCE = 0.02


def alignment_success_details(
    ee_pos: np.ndarray,
    obj_pos: np.ndarray,
    x_tol: float = ALIGN_SUCCESS_X_TOLERANCE,
    front_margin: float = ALIGN_SUCCESS_FRONT_MARGIN,
    z_offset: float = ALIGN_SUCCESS_Z_OFFSET,
    z_tol: float = ALIGN_SUCCESS_Z_TOLERANCE,
) -> Tuple[bool, Dict[str, object]]:
    """Return canonical alignment success and component diagnostics."""
    dx = float(ee_pos[0] - obj_pos[0])
    dy = float(ee_pos[1] - obj_pos[1])
    dz = float(ee_pos[2] - obj_pos[2])

    x_aligned = abs(dx) <= x_tol
    in_front = (dy >= 0.0) and (dy <= front_margin)
    z_aligned = abs(dz - z_offset) <= z_tol
    success = bool(x_aligned and in_front and z_aligned)

    return success, {
        "dx": dx,
        "dy": dy,
        "dz": dz,
        "x_aligned": bool(x_aligned),
        "in_front": bool(in_front),
        "z_aligned": bool(z_aligned),
        "align_success_x_tol": float(x_tol),
        "align_success_front_margin": float(front_margin),
        "align_success_z_offset": float(z_offset),
        "align_success_z_tol": float(z_tol),
    }


def check_alignment_success(ee_pos: np.ndarray, obj_pos: np.ndarray, **kwargs) -> bool:
    """Canonical alignment success used for RL reward/evaluation."""
    success, _ = alignment_success_details(ee_pos, obj_pos, **kwargs)
    return success


def relaxed_alignment_success_details(
    ee_pos: np.ndarray,
    obj_pos: np.ndarray,
) -> Tuple[bool, Dict[str, object]]:
    """Return the historical looser criterion as a near-success diagnostic."""
    return alignment_success_details(
        ee_pos,
        obj_pos,
        x_tol=RELAXED_ALIGN_SUCCESS_X_TOLERANCE,
        front_margin=RELAXED_ALIGN_SUCCESS_FRONT_MARGIN,
        z_offset=RELAXED_ALIGN_SUCCESS_Z_OFFSET,
        z_tol=RELAXED_ALIGN_SUCCESS_Z_TOLERANCE,
    )


def check_on_table_success(*args, **kwargs) -> bool:
    """On-table success currently matches the strict PDDL predicate."""
    return check_on_table(*args, **kwargs)


def check_holding_success(*args, **kwargs) -> bool:
    """Holding success currently matches the strict PDDL predicate."""
    return check_holding(*args, **kwargs)
