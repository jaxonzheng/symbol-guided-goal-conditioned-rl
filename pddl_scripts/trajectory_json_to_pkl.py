#!/usr/bin/env python3
"""
Convert planned trajectory JSON waypoints into repo-compatible demonstration PKL.

The output format matches scripts/collect_stretch_trajectories.py:
[
    {
        "observations": list[dict],
        "next_observations": list[dict],
        "actions": list[np.ndarray],
        "rewards": list[float],
        "terminals": list[bool],
        "agent_infos": list[dict],
        "env_infos": list[dict],
    },
    ...
]

Each observation dict contains:
    {"image_observation": flat CWH float32 image in [0, 1]}

For real point-cloud datasets, each observation dict instead contains:
    {"pointcloud_observation": float32 array with shape (N, 6)}
where columns are camera-frame XYZ in meters plus RGB in [0, 1].
"""

import argparse
import json
import os
import pickle
import sys
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from typing import Dict, List, Optional, Tuple

# Pick a headless rendering backend before anything imports mujoco.
os.environ.setdefault("MUJOCO_GL", "egl")

import numpy as np
import mujoco

repo_root = Path(__file__).parent.parent
sys.path.insert(0, str(repo_root))

from stretch_env.stretch_pick_env import StretchPickEnv
from pddl_modules.pddl_predicates import check_alignment
from stretch_env.stretch_pick_env import (
    IDX_ARM_L0,
    IDX_ARM_L1,
    IDX_ARM_L2,
    IDX_ARM_L3,
    IDX_BASE_X,
    IDX_GRIPPER,
    IDX_LIFT,
    IDX_OBJ_X,
)


def load_trajectory_json(input_file: Path) -> dict:
    with open(input_file, "r") as f:
        return json.load(f)


def resize_image_nearest(image: np.ndarray, imsize: int) -> np.ndarray:
    """Resize HWC image to imsize x imsize without adding heavy dependencies."""
    height, width = image.shape[:2]
    y_idx = np.linspace(0, height - 1, imsize).astype(np.int64)
    x_idx = np.linspace(0, width - 1, imsize).astype(np.int64)
    return image[y_idx][:, x_idx]


def resize_image_nearest_hw(image: np.ndarray, out_height: int, out_width: int) -> np.ndarray:
    """Resize HWC/HW image to arbitrary height/width using nearest neighbors."""
    height, width = image.shape[:2]
    y_idx = np.linspace(0, height - 1, out_height).astype(np.int64)
    x_idx = np.linspace(0, width - 1, out_width).astype(np.int64)
    return image[y_idx][:, x_idx]


def resize_image(image: np.ndarray, imsize: int) -> np.ndarray:
    """Resize image to square HWC, preferring PIL if available."""
    try:
        from PIL import Image

        pil_image = Image.fromarray(image.astype(np.uint8))
        pil_image = pil_image.resize((imsize, imsize), Image.BILINEAR)
        return np.asarray(pil_image)
    except Exception:
        return resize_image_nearest(image, imsize)


def depth_to_uint8_hwc(
    depth: np.ndarray,
    imsize: int,
    depth_min: float = 0.5,
    depth_max: float = 3.0,
) -> np.ndarray:
    """Convert MuJoCo depth_array output to a 3-channel uint8 image."""
    if depth_max <= depth_min:
        raise ValueError(f"depth_max must be greater than depth_min, got {depth_min}, {depth_max}")

    depth = np.asarray(depth, dtype=np.float32)
    finite = np.isfinite(depth)
    if not np.any(finite):
        normalized = np.zeros_like(depth, dtype=np.float32)
    else:
        depth = np.where(finite, depth, depth_max)
        depth = np.clip(depth, depth_min, depth_max)
        normalized = 1.0 - (depth - depth_min) / max(depth_max - depth_min, 1e-6)

    depth_u8 = np.clip(normalized * 255.0, 0.0, 255.0).astype(np.uint8)
    if depth_u8.shape[:2] != (imsize, imsize):
        try:
            from PIL import Image
            depth_u8 = np.asarray(
                Image.fromarray(depth_u8).resize((imsize, imsize), Image.NEAREST)
            )
        except Exception:
            depth_u8 = resize_image_nearest(depth_u8, imsize)
    return np.repeat(depth_u8[:, :, None], 3, axis=2)


def _camera_fovy_degrees(env: StretchPickEnv) -> float:
    camera_name = getattr(env, "camera_name", None)
    camera_id = -1
    if camera_name:
        camera_id = mujoco.mj_name2id(
            env.model,
            mujoco.mjtObj.mjOBJ_CAMERA,
            camera_name,
        )
    if camera_id >= 0:
        fovy = float(env.model.cam_fovy[camera_id])
        if fovy > 0.0:
            return fovy
    return 45.0


def pointcloud_to_uint8_hwc(
    env: StretchPickEnv,
    depth: np.ndarray,
    imsize: int,
    depth_min: float = 0.5,
    depth_max: float = 3.0,
) -> np.ndarray:
    """
    Encode the camera-frame point cloud as an XYZ image.

    Channels are normalized camera-frame x, camera-frame y, and z/depth. This
    keeps the existing CNN-compatible 3-channel image interface while replacing
    RGB appearance with geometry.
    """
    if depth_max <= depth_min:
        raise ValueError(f"depth_max must be greater than depth_min, got {depth_min}, {depth_max}")

    depth = np.asarray(depth, dtype=np.float32)
    finite = np.isfinite(depth)
    depth = np.where(finite, depth, depth_max)
    depth = np.clip(depth, depth_min, depth_max)

    height, width = depth.shape[:2]
    fovy = np.deg2rad(_camera_fovy_degrees(env))
    fy = 0.5 * height / max(np.tan(fovy / 2.0), 1e-6)
    fx = fy
    cx = (width - 1) / 2.0
    cy = (height - 1) / 2.0

    u, v = np.meshgrid(np.arange(width, dtype=np.float32), np.arange(height, dtype=np.float32))
    x = (u - cx) * depth / fx
    y = (v - cy) * depth / fy
    z = depth

    max_x = max(depth_max * np.tan(fovy / 2.0) * (width / max(height, 1)), 1e-6)
    max_y = max(depth_max * np.tan(fovy / 2.0), 1e-6)
    x_u8 = np.clip((x / max_x + 1.0) * 127.5, 0.0, 255.0).astype(np.uint8)
    y_u8 = np.clip((y / max_y + 1.0) * 127.5, 0.0, 255.0).astype(np.uint8)
    # Brighter means closer, matching the depth image convention.
    z_u8 = np.clip((1.0 - (z - depth_min) / max(depth_max - depth_min, 1e-6)) * 255.0, 0.0, 255.0).astype(np.uint8)

    image = np.stack([x_u8, y_u8, z_u8], axis=-1)
    if image.shape[:2] != (imsize, imsize):
        image = resize_image_nearest(image, imsize)
    return image


def depth_rgb_to_pointcloud_array(
    env: StretchPickEnv,
    depth: np.ndarray,
    rgb: np.ndarray,
    depth_min: float,
    depth_max: float,
    num_points: int,
    include_rgb: bool = True,
) -> np.ndarray:
    """Back-project depth/RGB into a fixed-size real point cloud array."""
    if num_points <= 0:
        raise ValueError(f"num_points must be positive, got {num_points}")
    if depth_max <= depth_min:
        raise ValueError(f"depth_max must be greater than depth_min, got {depth_min}, {depth_max}")

    depth = np.asarray(depth, dtype=np.float32)
    rgb = np.asarray(rgb, dtype=np.float32)
    if rgb.max(initial=0.0) > 1.0:
        rgb = rgb / 255.0

    finite = np.isfinite(depth)
    valid = finite & (depth >= depth_min) & (depth <= depth_max)
    if not np.any(valid):
        channels = 6 if include_rgb else 3
        return np.zeros((num_points, channels), dtype=np.float32)

    height, width = depth.shape[:2]
    fovy = np.deg2rad(_camera_fovy_degrees(env))
    fy = 0.5 * height / max(np.tan(fovy / 2.0), 1e-6)
    fx = fy
    cx = (width - 1) / 2.0
    cy = (height - 1) / 2.0

    u, v = np.meshgrid(np.arange(width, dtype=np.float32), np.arange(height, dtype=np.float32))
    z = depth
    x = (u - cx) * z / fx
    y = (v - cy) * z / fy
    xyz = np.stack([x, y, z], axis=-1)[valid].astype(np.float32)

    if include_rgb:
        features = np.concatenate([xyz, rgb[valid].reshape(-1, 3).astype(np.float32)], axis=1)
    else:
        features = xyz

    count = features.shape[0]
    if count >= num_points:
        # Deterministic uniform subsampling keeps conversion reproducible.
        idxs = np.linspace(0, count - 1, num_points).astype(np.int64)
        return features[idxs].astype(np.float32)

    # Fixed-size batches are convenient for PointNet. Repeat valid points if a
    # tight depth window returns fewer than requested.
    repeats = int(np.ceil(num_points / max(count, 1)))
    tiled = np.tile(features, (repeats, 1))[:num_points]
    return tiled.astype(np.float32)


def farthest_point_sample(points: np.ndarray, num_points: int) -> np.ndarray:
    """Deterministically select spatially well-distributed points using XYZ."""
    points = np.asarray(points, dtype=np.float32)
    if points.ndim != 2 or points.shape[1] < 3:
        raise ValueError(f"Expected point cloud shape (N, C>=3), got {points.shape}")
    if not 0 < num_points <= points.shape[0]:
        raise ValueError(
            f"num_points must be in [1, {points.shape[0]}], got {num_points}"
        )

    xyz = points[:, :3]
    selected = np.empty(num_points, dtype=np.int64)
    min_distances = np.full(points.shape[0], np.inf, dtype=np.float32)
    centroid = xyz.mean(axis=0, keepdims=True)
    next_index = int(np.argmax(np.sum((xyz - centroid) ** 2, axis=1)))

    for sample_index in range(num_points):
        selected[sample_index] = next_index
        distances = np.sum((xyz - xyz[next_index]) ** 2, axis=1)
        np.minimum(min_distances, distances, out=min_distances)
        next_index = int(np.argmax(min_distances))
    return points[selected].astype(np.float32)


def fixed_size_pointcloud(
    points: np.ndarray,
    num_points: int,
    sampling_method: str = "uniform",
) -> np.ndarray:
    """Deterministically downsample/tile a point cloud to a fixed point count."""
    points = np.asarray(points, dtype=np.float32)
    if points.ndim != 2:
        raise ValueError(f"Expected point cloud rank 2, got shape {points.shape}")
    if num_points <= 0:
        raise ValueError(f"num_points must be positive, got {num_points}")
    if sampling_method not in {"uniform", "farthest"}:
        raise ValueError(
            f"Unsupported sampling_method={sampling_method!r}; "
            "expected 'uniform' or 'farthest'"
        )
    if points.shape[0] == 0:
        return np.zeros((num_points, points.shape[1]), dtype=np.float32)
    if points.shape[0] >= num_points:
        if sampling_method == "farthest":
            return farthest_point_sample(points, num_points)
        idxs = np.linspace(0, points.shape[0] - 1, num_points).astype(np.int64)
        return points[idxs].astype(np.float32)
    repeats = int(np.ceil(num_points / points.shape[0]))
    return np.tile(points, (repeats, 1))[:num_points].astype(np.float32)


def site_pose(env: StretchPickEnv, site_name: str) -> Tuple[np.ndarray, np.ndarray]:
    site_id = mujoco.mj_name2id(env.model, mujoco.mjtObj.mjOBJ_SITE, site_name)
    if site_id < 0:
        raise ValueError(f"Site {site_name!r} not found in MuJoCo model")
    pos = np.asarray(env.data.site_xpos[site_id], dtype=np.float64).copy()
    rot = np.asarray(env.data.site_xmat[site_id], dtype=np.float64).reshape(3, 3).copy()
    return pos, rot


def radar_ray_directions(ray_rows: int, ray_cols: int, fovy_degrees: float) -> np.ndarray:
    """Create camera-like ray directions in a local frame looking along -Z."""
    if ray_rows <= 0 or ray_cols <= 0:
        raise ValueError(f"ray_rows and ray_cols must be positive, got {ray_rows}, {ray_cols}")
    fovy = np.deg2rad(float(fovy_degrees))
    y_extent = np.tan(fovy / 2.0)
    x_extent = y_extent * (ray_cols / max(ray_rows, 1))
    xs = np.linspace(-x_extent, x_extent, ray_cols, dtype=np.float64)
    ys = np.linspace(y_extent, -y_extent, ray_rows, dtype=np.float64)
    x_grid, y_grid = np.meshgrid(xs, ys)
    dirs = np.stack([x_grid, y_grid, -np.ones_like(x_grid)], axis=-1).reshape(-1, 3)
    dirs /= np.linalg.norm(dirs, axis=1, keepdims=True)
    return dirs


def cast_radar_pointcloud_array(
    env: StretchPickEnv,
    site_name: str,
    fovy_degrees: float,
    ray_rows: int,
    ray_cols: int,
    depth_min: float,
    depth_max: float,
    num_points: int,
    include_rgb: bool = True,
    return_geom_ids: bool = False,
    color_source: str = "geom",
):
    """Cast MuJoCo rays from a site and return a fixed-size XYZ/RGB point cloud."""
    if depth_max <= depth_min:
        raise ValueError(f"depth_max must be greater than depth_min, got {depth_min}, {depth_max}")

    origin, site_rot = site_pose(env, site_name)
    local_dirs = radar_ray_directions(ray_rows, ray_cols, fovy_degrees)
    world_dirs = local_dirs @ site_rot.T

    if color_source not in {"geom", "renderer"}:
        raise ValueError(
            f"Unsupported color_source={color_source!r}; expected 'geom' or 'renderer'"
        )

    rgb_flat = None
    if include_rgb and color_source == "renderer":
        if env.mujoco_renderer is None:
            _ = env.render()
        rgb = env.mujoco_renderer.render("rgb_array")
        rgb = resize_image_nearest_hw(np.asarray(rgb), ray_rows, ray_cols)
        rgb_flat = rgb.reshape(-1, 3).astype(np.float32)
        if rgb_flat.max(initial=0.0) > 1.0:
            rgb_flat /= 255.0

    geomgroup = np.ones(6, dtype=np.uint8)
    geomid = np.array([-1], dtype=np.int32)
    hits = []
    hit_geom_ids = []
    for ray_idx, direction in enumerate(world_dirs):
        geomid[0] = -1
        dist = mujoco.mj_ray(
            env.model,
            env.data,
            origin,
            direction,
            geomgroup,
            1,
            -1,
            geomid,
        )
        if dist < 0 or dist < depth_min or dist > depth_max:
            continue
        xyz = (origin + dist * direction).astype(np.float32)
        if include_rgb:
            if color_source == "geom":
                hit_rgb = _geom_rgb(env.model, int(geomid[0]))
            else:
                hit_rgb = rgb_flat[ray_idx]
            hits.append(np.concatenate([xyz, hit_rgb], axis=0))
        else:
            hits.append(xyz)
        hit_geom_ids.append(geomid[0])

    channels = 6 if include_rgb else 3
    if not hits:
        empty_points = np.zeros((0, channels), dtype=np.float32)
        if return_geom_ids:
            return empty_points, np.zeros(0, dtype=np.int32)
        return np.zeros((num_points, channels), dtype=np.float32)
    hits = np.asarray(hits, dtype=np.float32)
    if return_geom_ids:
        return hits, np.asarray(hit_geom_ids, dtype=np.int32)
    return fixed_size_pointcloud(hits, num_points)


def _body_or_site_position(env: StretchPickEnv, name: str) -> Optional[np.ndarray]:
    body_id = mujoco.mj_name2id(env.model, mujoco.mjtObj.mjOBJ_BODY, name)
    if body_id >= 0:
        return np.asarray(env.data.xpos[body_id], dtype=np.float32).copy()
    site_id = mujoco.mj_name2id(env.model, mujoco.mjtObj.mjOBJ_SITE, name)
    if site_id >= 0:
        return np.asarray(env.data.site_xpos[site_id], dtype=np.float32).copy()
    return None


def object_slot_centers(
    env: StretchPickEnv,
    include_gripper: bool = True,
    include_container: bool = True,
    num_slots: Optional[int] = None,
) -> List[Tuple[str, Optional[np.ndarray], float]]:
    """Return named slot centers and crop radii for object-centric point clouds."""
    reserved_slots = int(include_container) + int(include_gripper)
    if num_slots is None:
        object_capacity = int(getattr(env, "num_objects", 1))
    else:
        object_capacity = int(num_slots) - reserved_slots
        if object_capacity < 0:
            raise ValueError(
                f"num_slots={num_slots} is smaller than {reserved_slots} reserved slots"
            )
        num_objects = int(getattr(env, "num_objects", 1))
        if object_capacity < num_objects:
            raise ValueError(
                f"num_slots={num_slots} only leaves room for {object_capacity} "
                f"object slot(s), but the environment has {num_objects}; use at "
                f"least {num_objects + reserved_slots} slots"
            )

    slots: List[Tuple[str, Optional[np.ndarray], float]] = []
    for obj_id in range(object_capacity):
        pos = _body_or_site_position(env, f"object{obj_id}")
        slots.append((f"object{obj_id}", pos, 0.09))
    if include_container:
        pos = _body_or_site_position(env, "container0")
        slots.append(("container0", pos, 0.22))
    if include_gripper:
        pos = _body_or_site_position(env, "ee_site")
        slots.append(("gripper", pos, 0.11))
    return slots


def _descendant_body_ids(model, root_body_name: str) -> np.ndarray:
    """Return a body and all descendants for instance-level ray segmentation."""
    root_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, root_body_name)
    if root_id < 0:
        return np.zeros(0, dtype=np.int32)

    descendants = []
    for body_id in range(model.nbody):
        current_id = body_id
        while current_id > 0 and current_id != root_id:
            current_id = int(model.body_parentid[current_id])
        if current_id == root_id:
            descendants.append(body_id)
    return np.asarray(descendants, dtype=np.int32)


def _slot_geom_ids(env: StretchPickEnv, slot_name: str) -> np.ndarray:
    """Resolve the MuJoCo geometry IDs belonging to one semantic slot."""
    root_body_name = (
        "link_SG3_gripper_body" if slot_name == "gripper" else slot_name
    )
    body_ids = _descendant_body_ids(env.model, root_body_name)
    if body_ids.size == 0:
        return np.zeros(0, dtype=np.int32)
    return np.flatnonzero(np.isin(env.model.geom_bodyid, body_ids)).astype(np.int32)


def _geom_rgb(model, geom_id: int) -> np.ndarray:
    """Return the resolved material/geometry RGB for a MuJoCo ray hit."""
    material_id = int(model.geom_matid[geom_id])
    if material_id >= 0:
        return np.asarray(model.mat_rgba[material_id, :3], dtype=np.float32)
    return np.asarray(model.geom_rgba[geom_id, :3], dtype=np.float32)


def _slot_default_rgb(env: StretchPickEnv, slot_name: str) -> np.ndarray:
    geom_ids = _slot_geom_ids(env, slot_name)
    if geom_ids.size == 0:
        return np.full(3, 0.5, dtype=np.float32)
    return np.mean([_geom_rgb(env.model, int(geom_id)) for geom_id in geom_ids], axis=0)


def object_centric_pointcloud_array(
    env: StretchPickEnv,
    depth_min: float,
    depth_max: float,
    points_per_slot: int,
    include_rgb: bool = False,
    pointcloud_source: str = "radar",
    radar_site: str = "left_front_radar",
    radar_rows: int = 128,
    radar_cols: int = 128,
    radar_fovy: Optional[float] = None,
    include_gripper: bool = True,
    include_container: bool = True,
    num_slots: Optional[int] = None,
    fallback_jitter: float = 0.002,
    sampling_method: str = "farthest",
    radar_color_source: str = "geom",
) -> np.ndarray:
    """Build object slots using ray-hit instances, with camera crop fallback."""
    slots = object_slot_centers(
        env,
        include_gripper=include_gripper,
        include_container=include_container,
        num_slots=num_slots,
    )
    channels = 6 if include_rgb else 3
    if not slots:
        return np.zeros((0, points_per_slot, channels), dtype=np.float32)

    scene_geom_ids = None
    if pointcloud_source == "radar":
        scene_cloud, scene_geom_ids = cast_radar_pointcloud_array(
            env,
            site_name=radar_site,
            fovy_degrees=_camera_fovy_degrees(env) if radar_fovy is None else radar_fovy,
            ray_rows=radar_rows,
            ray_cols=radar_cols,
            depth_min=depth_min,
            depth_max=depth_max,
            num_points=points_per_slot,
            include_rgb=include_rgb,
            return_geom_ids=True,
            color_source=radar_color_source,
        )
    elif pointcloud_source == "camera":
        candidate_points = max(points_per_slot * len(slots) * 4, points_per_slot)
        if env.mujoco_renderer is None:
            _ = env.render()
        scene_cloud = depth_rgb_to_pointcloud_array(
            env,
            depth=env.mujoco_renderer.render("depth_array"),
            rgb=env.mujoco_renderer.render("rgb_array"),
            depth_min=depth_min,
            depth_max=depth_max,
            num_points=candidate_points,
            include_rgb=include_rgb,
        )
    else:
        raise ValueError(f"Unsupported pointcloud_source={pointcloud_source!r}")

    slot_clouds = []
    xyz = scene_cloud[:, :3]
    for slot_name, center, radius in slots:
        if center is None:
            slot_clouds.append(np.zeros(
                (points_per_slot, channels), dtype=np.float32))
            continue
        if scene_geom_ids is not None:
            slot_geom_ids = _slot_geom_ids(env, slot_name)
            cropped = scene_cloud[np.isin(scene_geom_ids, slot_geom_ids)]
        else:
            dists = np.linalg.norm(xyz - center[None, :], axis=1)
            cropped = scene_cloud[dists <= radius]
        if cropped.shape[0] == 0:
            fallback = np.repeat(center.reshape(1, 3), points_per_slot, axis=0)
            if fallback_jitter > 0:
                noise = np.linspace(
                    -fallback_jitter,
                    fallback_jitter,
                    points_per_slot,
                    dtype=np.float32,
                )
                fallback += np.stack(
                    [noise, np.roll(noise, 1), np.roll(noise, 2)], axis=1)
            if include_rgb:
                fallback = np.concatenate(
                    [fallback, np.tile(
                        _slot_default_rgb(env, slot_name),
                        (points_per_slot, 1),
                    )],
                    axis=1,
                )
            cropped = fallback.astype(np.float32)
        slot_clouds.append(fixed_size_pointcloud(
            cropped[:, :channels],
            points_per_slot,
            sampling_method=sampling_method,
        ))
    return np.stack(slot_clouds, axis=0).astype(np.float32)


def render_image_observation(
    env: StretchPickEnv,
    imsize: int,
    image_mode: str = "rgb",
    depth_min: float = 0.5,
    depth_max: float = 3.0,
) -> Dict[str, np.ndarray]:
    """
    Render an image observation in the same flattened CWH float32 format used by
    collect_stretch_trajectories.py.
    """
    if env.mujoco_renderer is None:
        _ = env.render()

    if image_mode == "depth":
        image = depth_to_uint8_hwc(
            env.mujoco_renderer.render("depth_array"),
            imsize,
            depth_min=depth_min,
            depth_max=depth_max,
        )
    elif image_mode == "pointcloud":
        image = pointcloud_to_uint8_hwc(
            env,
            env.mujoco_renderer.render("depth_array"),
            imsize,
            depth_min=depth_min,
            depth_max=depth_max,
        )
    elif image_mode == "rgb":
        image = env.render()
        if image is None:
            raise RuntimeError("env.render() returned None. Did you set render_mode='rgb_array'?")
    else:
        raise ValueError(f"Unsupported image_mode={image_mode!r}; expected 'rgb', 'depth', or 'pointcloud'")

    image = np.asarray(image)
    if image.ndim != 3 or image.shape[-1] != 3:
        raise ValueError(f"Expected HWC 3-channel image, got shape {image.shape}")

    image = resize_image(image, imsize)
    if image.dtype == np.uint8:
        image = image.astype(np.float32) / 255.0
    else:
        image = image.astype(np.float32)
        if image.max(initial=0.0) > 1.0:
            image = image / 255.0

    # Saved convention: CWH flattened, matching collect_stretch_trajectories.py.
    image_cwh = image.transpose(2, 1, 0)
    return {"image_observation": image_cwh.flatten().astype(np.float32)}


def render_pointcloud_observation(
    env: StretchPickEnv,
    depth_min: float,
    depth_max: float,
    num_points: int,
    include_rgb: bool = True,
    pointcloud_source: str = "camera",
    radar_site: str = "left_front_radar",
    radar_rows: int = 128,
    radar_cols: int = 128,
    radar_fovy: Optional[float] = None,
    radar_color_source: str = "geom",
) -> Dict[str, np.ndarray]:
    """Render a true point cloud observation for PointNet-style encoders."""
    if env.mujoco_renderer is None:
        _ = env.render()
    if pointcloud_source == "camera":
        depth = env.mujoco_renderer.render("depth_array")
        rgb = env.mujoco_renderer.render("rgb_array")
        pointcloud = depth_rgb_to_pointcloud_array(
            env,
            depth,
            rgb,
            depth_min=depth_min,
            depth_max=depth_max,
            num_points=num_points,
            include_rgb=include_rgb,
            color_source=radar_color_source,
        )
    elif pointcloud_source == "radar":
        pointcloud = cast_radar_pointcloud_array(
            env,
            site_name=radar_site,
            fovy_degrees=_camera_fovy_degrees(env) if radar_fovy is None else radar_fovy,
            ray_rows=radar_rows,
            ray_cols=radar_cols,
            depth_min=depth_min,
            depth_max=depth_max,
            num_points=num_points,
            include_rgb=include_rgb,
        )
    else:
        raise ValueError(f"Unsupported pointcloud_source={pointcloud_source!r}")
    return {"pointcloud_observation": pointcloud}


def render_object_pointcloud_observation(
    env: StretchPickEnv,
    depth_min: float,
    depth_max: float,
    points_per_slot: int,
    include_rgb: bool = False,
    pointcloud_source: str = "radar",
    radar_site: str = "left_front_radar",
    radar_rows: int = 128,
    radar_cols: int = 128,
    radar_fovy: Optional[float] = None,
    sampling_method: str = "farthest",
    radar_color_source: str = "geom",
) -> Dict[str, np.ndarray]:
    pointcloud = object_centric_pointcloud_array(
        env,
        depth_min=depth_min,
        depth_max=depth_max,
        points_per_slot=points_per_slot,
        include_rgb=include_rgb,
        pointcloud_source=pointcloud_source,
        radar_site=radar_site,
        radar_rows=radar_rows,
        radar_cols=radar_cols,
        radar_fovy=radar_fovy,
        sampling_method=sampling_method,
        radar_color_source=radar_color_source,
        num_slots=getattr(env, "object_pointcloud_num_slots", None),
    )
    return {"pointcloud_observation": pointcloud}


def render_observation(
    env: StretchPickEnv,
    imsize: int,
    image_mode: str,
    depth_min: float,
    depth_max: float,
    observation_format: str,
    pointcloud_num_points: int,
    pointcloud_include_rgb: bool,
    pointcloud_source: str,
    radar_site: str,
    radar_rows: int,
    radar_cols: int,
    radar_fovy: Optional[float],
    object_pointcloud_sampling: str,
    radar_color_source: str,
) -> Dict[str, np.ndarray]:
    if observation_format == "state":
        state = env._normalize_obs(env._get_obs_internal())
        return {"state_observation": state.astype(np.float32)}
    if observation_format == "image":
        return render_image_observation(
            env,
            imsize,
            image_mode=image_mode,
            depth_min=depth_min,
            depth_max=depth_max,
        )
    if observation_format == "pointcloud":
        return render_pointcloud_observation(
            env,
            depth_min=depth_min,
            depth_max=depth_max,
            num_points=pointcloud_num_points,
            include_rgb=pointcloud_include_rgb,
            pointcloud_source=pointcloud_source,
            radar_site=radar_site,
            radar_rows=radar_rows,
            radar_cols=radar_cols,
            radar_fovy=radar_fovy,
            radar_color_source=radar_color_source,
        )
    if observation_format == "object_pointcloud":
        return render_object_pointcloud_observation(
            env,
            depth_min=depth_min,
            depth_max=depth_max,
            points_per_slot=pointcloud_num_points,
            include_rgb=pointcloud_include_rgb,
            pointcloud_source=pointcloud_source,
            radar_site=radar_site,
            radar_rows=radar_rows,
            radar_cols=radar_cols,
            radar_fovy=radar_fovy,
            sampling_method=object_pointcloud_sampling,
            radar_color_source=radar_color_source,
        )
    if observation_format == "fused_object_pointcloud":
        image = render_image_observation(
            env,
            imsize,
            image_mode=image_mode,
            depth_min=depth_min,
            depth_max=depth_max,
        )["image_observation"]
        pointcloud = render_object_pointcloud_observation(
            env,
            depth_min=depth_min,
            depth_max=depth_max,
            points_per_slot=pointcloud_num_points,
            include_rgb=pointcloud_include_rgb,
            pointcloud_source=pointcloud_source,
            radar_site=radar_site,
            radar_rows=radar_rows,
            radar_cols=radar_cols,
            radar_fovy=radar_fovy,
            sampling_method=object_pointcloud_sampling,
            radar_color_source=radar_color_source,
        )["pointcloud_observation"]
        return {"fused_observation": np.concatenate([
            image.reshape(-1), pointcloud.reshape(-1)
        ]).astype(np.float32)}
    raise ValueError(
        f"Unsupported observation_format={observation_format!r}; "
        "expected 'state', 'image', 'pointcloud', 'object_pointcloud', or "
        "'fused_object_pointcloud'"
    )


def clone_observation(obs: Dict[str, np.ndarray]) -> Dict[str, np.ndarray]:
    """Store independent observation arrays, matching collect_stretch_trajectories.py."""
    return {key: np.asarray(value).copy() for key, value in obs.items()}


def set_qpos(env: StretchPickEnv, qpos: np.ndarray) -> None:
    qpos = np.asarray(qpos, dtype=np.float64)

    if qpos.shape == (env.model.nq,):
        full_qpos = qpos
    elif qpos.ndim == 1 and qpos.size > env.model.nq:
        extra_dim = qpos.size - env.model.nq
        if extra_dim % 7 != 0:
            raise ValueError(
                f"qpos length mismatch: got {qpos.shape}, env expects {(env.model.nq,)}; "
                f"extra dimension {extra_dim} is not a whole number of free joints"
            )

        # Some trajectory files include extra trailing free-joint objects, such
        # as container0, that are not present in this env instance. The qpos
        # layout is robot first, then scene free joints, so keeping the env-sized
        # prefix preserves all joints this simulator actually has.
        full_qpos = qpos[: env.model.nq]
    elif qpos.ndim == 1 and qpos.size < env.model.nq and qpos.size >= IDX_OBJ_X:
        compact_object_dim = qpos.size - IDX_OBJ_X
        if compact_object_dim % 7 != 0:
            raise ValueError(
                f"Compact qpos length {qpos.size} is incompatible with object free-joint size 7"
            )

        # Trajectory files may store only the planned objects, while the MuJoCo
        # XML has qpos slots for the full MAX_OBJECTS scene. Expand compact
        # qpos into the simulator-sized qpos and leave unused objects at their
        # current/default positions.
        full_qpos = env.data.qpos.copy()
        full_qpos[:IDX_OBJ_X] = qpos[:IDX_OBJ_X]
        full_qpos[IDX_OBJ_X : IDX_OBJ_X + compact_object_dim] = qpos[IDX_OBJ_X:]
    else:
        raise ValueError(
            f"qpos length mismatch: got {qpos.shape}, env expects {(env.model.nq,)}"
        )

    env.set_state(full_qpos, np.zeros(env.model.nv))


def equality_id(env: StretchPickEnv, weld_name: str) -> int:
    """Return a MuJoCo equality constraint id, or -1 if it does not exist."""
    return mujoco.mj_name2id(env.model, mujoco.mjtObj.mjOBJ_EQUALITY, weld_name)


def set_weld_active(env: StretchPickEnv, weld_id: int, active: bool) -> bool:
    """Enable/disable a MuJoCo equality weld if available."""
    if weld_id < 0:
        return False
    env.data.eq_active[weld_id] = 1 if active else 0
    mujoco.mj_forward(env.model, env.data)
    return True


def set_qpos_with_optional_weld(
    env: StretchPickEnv,
    qpos: np.ndarray,
    weld_id: int,
    weld_active: bool,
) -> bool:
    """
    Apply a waypoint and then set the weld state.

    The waypoint still provides the planned qpos for rendering; activating the
    weld records the correct MuJoCo attachment mode from that frame onward.
    """
    set_qpos(env, qpos)
    return set_weld_active(env, weld_id, weld_active)


def qpos_to_ctrl_state(qpos: np.ndarray) -> np.ndarray:
    """Map full qpos to the 4-D action-control state used by StretchPickEnv."""
    arm_ext = qpos[IDX_ARM_L0] + qpos[IDX_ARM_L1] + qpos[IDX_ARM_L2] + qpos[IDX_ARM_L3]
    return np.array(
        [
            qpos[IDX_BASE_X],
            qpos[IDX_LIFT],
            arm_ext,
            qpos[IDX_GRIPPER],
        ],
        dtype=np.float64,
    )


def action_from_qpos_pair(env: StretchPickEnv, qpos: np.ndarray, next_qpos: np.ndarray) -> np.ndarray:
    """
    Reconstruct the normalized env action that would move from qpos to next_qpos
    under StretchPickEnv's delta-control convention.
    """
    delta = qpos_to_ctrl_state(next_qpos) - qpos_to_ctrl_state(qpos)
    return np.clip(delta / (env._delta_scale + 1e-8), -1.0, 1.0).astype(np.float32)


def parse_force_action_dims(bindings: List[str]) -> Dict[int, float]:
    """
    Parse generic action-dimension overrides from CLI strings.

    Example:
        --force-action-dim 3=-1.0

    Action dimension convention is StretchPickEnv's 4-D action:
        0=base, 1=lift, 2=arm, 3=gripper.
    """
    overrides: Dict[int, float] = {}
    for binding in bindings:
        if "=" not in binding:
            raise ValueError(
                f"Invalid --force-action-dim value {binding!r}; expected INDEX=VALUE, e.g. 3=-1.0"
            )
        idx_str, value_str = binding.split("=", 1)
        try:
            idx = int(idx_str)
            value = float(value_str)
        except ValueError as exc:
            raise ValueError(
                f"Invalid --force-action-dim value {binding!r}; expected integer index and float value"
            ) from exc
        if idx < 0 or idx >= 4:
            raise ValueError(f"Action dimension index must be in [0, 3], got {idx}")
        if value < -1.0 or value > 1.0:
            raise ValueError(f"Forced action value must be in [-1, 1], got {value}")
        overrides[idx] = value
    return overrides


def parse_force_action_dims_from_step(bindings: List[str]) -> List[Tuple[int, int, float]]:
    """
    Parse step-gated action overrides from CLI strings.

    Example:
        --force-action-dim-from-step 3=-0.1:25

    This forces action dimension 3 to -0.1 for transition indices t >= 25.
    Action dimension convention is StretchPickEnv's 4-D action:
        0=base, 1=lift, 2=arm, 3=gripper.
    """
    overrides: List[Tuple[int, int, float]] = []
    for binding in bindings:
        if "=" not in binding or ":" not in binding:
            raise ValueError(
                "Invalid --force-action-dim-from-step value "
                f"{binding!r}; expected INDEX=VALUE:START_STEP, e.g. 3=-0.1:25"
            )
        idx_str, rhs = binding.split("=", 1)
        value_str, start_step_str = rhs.rsplit(":", 1)
        try:
            idx = int(idx_str)
            value = float(value_str)
            start_step = int(start_step_str)
        except ValueError as exc:
            raise ValueError(
                "Invalid --force-action-dim-from-step value "
                f"{binding!r}; expected integer index/start_step and float value"
            ) from exc
        if idx < 0 or idx >= 4:
            raise ValueError(f"Action dimension index must be in [0, 3], got {idx}")
        if value < -1.0 or value > 1.0:
            raise ValueError(f"Forced action value must be in [-1, 1], got {value}")
        if start_step < 0:
            raise ValueError(f"START_STEP must be non-negative, got {start_step}")
        overrides.append((idx, start_step, value))
    return overrides


def apply_force_action_dims(action: np.ndarray, force_action_dims: Dict[int, float]) -> np.ndarray:
    """Return a copy of action with selected dimensions forced to fixed values."""
    if not force_action_dims:
        return action
    action = np.asarray(action, dtype=np.float32).copy()
    for idx, value in force_action_dims.items():
        action[idx] = np.float32(value)
    return action


def apply_force_action_dims_from_step(
    action: np.ndarray,
    transition_idx: int,
    force_action_dims_from_step: List[Tuple[int, int, float]],
) -> np.ndarray:
    """Return a copy of action with selected dimensions forced after configured steps."""
    if not force_action_dims_from_step:
        return action
    action = np.asarray(action, dtype=np.float32).copy()
    for idx, start_step, value in force_action_dims_from_step:
        if transition_idx >= start_step:
            action[idx] = np.float32(value)
    return action


def parse_force_action_dims_from_attachment(bindings: List[str]) -> List[Tuple[int, int, float]]:
    """
    Parse attachment-step-gated action overrides from CLI strings.

    Example:
        --force-action-dim-from-attachment 3=-0.1:0

    This forces action dimension 3 to -0.1 for transition indices
    t >= attachment_step + OFFSET. OFFSET can be negative if the gripper should
    start closing shortly before the recorded attach step.
    """
    overrides: List[Tuple[int, int, float]] = []
    for binding in bindings:
        if "=" not in binding or ":" not in binding:
            raise ValueError(
                "Invalid --force-action-dim-from-attachment value "
                f"{binding!r}; expected INDEX=VALUE:OFFSET, e.g. 3=-0.1:0"
            )
        idx_str, rhs = binding.split("=", 1)
        value_str, offset_str = rhs.rsplit(":", 1)
        try:
            idx = int(idx_str)
            value = float(value_str)
            offset = int(offset_str)
        except ValueError as exc:
            raise ValueError(
                "Invalid --force-action-dim-from-attachment value "
                f"{binding!r}; expected integer index/offset and float value"
            ) from exc
        if idx < 0 or idx >= 4:
            raise ValueError(f"Action dimension index must be in [0, 3], got {idx}")
        if value < -1.0 or value > 1.0:
            raise ValueError(f"Forced action value must be in [-1, 1], got {value}")
        overrides.append((idx, offset, value))
    return overrides


def apply_force_action_dims_from_attachment(
    action: np.ndarray,
    transition_idx: int,
    attach_step: Optional[int],
    force_action_dims_from_attachment: List[Tuple[int, int, float]],
) -> np.ndarray:
    """Return a copy of action with selected dimensions forced near attach_step."""
    if not force_action_dims_from_attachment or attach_step is None:
        return action
    action = np.asarray(action, dtype=np.float32).copy()
    for idx, offset, value in force_action_dims_from_attachment:
        start_step = max(0, attach_step + offset)
        if transition_idx >= start_step:
            action[idx] = np.float32(value)
    return action


def object_pos_from_qpos(qpos: np.ndarray, obj_id: int) -> Optional[np.ndarray]:
    """Return object world position from a qpos vector, or None if unavailable."""
    obj_start = IDX_OBJ_X + obj_id * 7
    if obj_start + 3 > len(qpos):
        return None
    return np.asarray(qpos[obj_start : obj_start + 3], dtype=np.float64)


def container_pos_from_qpos_or_env(
    env: StretchPickEnv,
    qpos: np.ndarray,
) -> Optional[np.ndarray]:
    """Return container position from MuJoCo if available, otherwise from qpos."""
    try:
        return np.asarray(env._container_pos(0), dtype=np.float64)
    except Exception:
        pass

    qpos = np.asarray(qpos, dtype=np.float64)
    free_joint_dim = qpos.size - IDX_OBJ_X
    if free_joint_dim < 14 or free_joint_dim % 7 != 0:
        return None

    # Place trajectory JSONs store container0 as the final free-joint block
    # after the object blocks. This lets conversion work even if the active XML
    # has container0 commented out while testing pick-stage datasets.
    container_start = qpos.size - 7
    return np.asarray(qpos[container_start : container_start + 3], dtype=np.float64)


def find_first_pick_aligned_step(
    env: StretchPickEnv,
    waypoints: List[np.ndarray],
    moving_objects: List[int],
) -> Optional[int]:
    """Find the first waypoint where the gripper is aligned with the picked object."""
    target_obj_id = int(moving_objects[0]) if moving_objects else int(env.target_obj_id)
    ee_site_id = env.model.site("ee_site").id

    for step, qpos in enumerate(waypoints):
        obj_pos = object_pos_from_qpos(qpos, target_obj_id)
        if obj_pos is None:
            continue
        set_qpos(env, qpos)
        ee_pos = env.data.site_xpos[ee_site_id].copy()
        if check_alignment(ee_pos, obj_pos):
            return step
    return None


def find_first_place_ready_step(
    env: StretchPickEnv,
    waypoints: List[np.ndarray],
    moving_objects: List[int],
) -> Optional[int]:
    """Find the first waypoint where the held object is placed in the container."""
    target_obj_id = int(moving_objects[0]) if moving_objects else int(env.target_obj_id)

    for step, qpos in enumerate(waypoints):
        obj_pos = object_pos_from_qpos(qpos, target_obj_id)
        if obj_pos is None:
            continue

        set_qpos(env, qpos)
        container_pos = container_pos_from_qpos_or_env(env, qpos)
        if container_pos is None:
            continue
        rel = obj_pos - container_pos
        safe_half_x = env.CONTAINER_INNER_HALF_X - env.CONTAINER_OBJECT_WALL_CLEARANCE
        safe_half_y = env.CONTAINER_INNER_HALF_Y - env.CONTAINER_OBJECT_WALL_CLEARANCE
        container_xy_aligned = (
            abs(float(rel[0])) <= safe_half_x
            and abs(float(rel[1])) <= safe_half_y
        )
        placed_height = (
            abs(float(obj_pos[2]) - env.PLACE_RELEASE_OBJECT_Z)
            <= env.PLACE_RELEASE_OBJECT_Z_TOLERANCE
        )
        if container_xy_aligned and placed_height:
            return step
    return None


def apply_force_gripper_after_alignment(
    action: np.ndarray,
    transition_idx: int,
    aligned_step: Optional[int],
    gripper_value: Optional[float],
    offset: int = 0,
) -> np.ndarray:
    """Force gripper action after the first aligned waypoint, if configured."""
    if gripper_value is None or aligned_step is None:
        return action
    start_step = max(0, aligned_step + offset)
    if transition_idx < start_step:
        return action
    action = np.asarray(action, dtype=np.float32).copy()
    action[3] = np.float32(gripper_value)
    return action


def apply_sequence_gripper_schedule(
    action: np.ndarray,
    transition_idx: int,
    primitive_records: List[dict],
    close_value: Optional[float],
    open_value: Optional[float],
) -> np.ndarray:
    """Apply primitive-specific gripper supervision to a sequence action."""
    if not primitive_records:
        return action

    primitive_record = next(
        (
            record
            for record in primitive_records
            if int(record.get("transition_start", -1))
            <= transition_idx
            < int(record.get("transition_end", -1))
        ),
        None,
    )
    if primitive_record is None:
        return action

    primitive_action = str(primitive_record.get("action", "")).lower()
    gripper_value = None
    if primitive_action == "align":
        gripper_value = 1.0
    elif primitive_action in {"pick", "cluttered_pick", "move_align"}:
        gripper_value = close_value
    elif primitive_action in {"place", "place_sequence"}:
        attachment_phase = primitive_record.get("attachment_phase") or {}
        local_release_step = attachment_phase.get("release_step")
        if local_release_step is not None:
            release_transition = (
                int(primitive_record["transition_start"])
                + int(local_release_step)
            )
            gripper_value = (
                open_value if transition_idx >= release_transition else close_value
            )

    if gripper_value is None:
        return action
    action = np.asarray(action, dtype=np.float32).copy()
    action[3] = np.float32(gripper_value)
    return action




def compute_align_info(env: StretchPickEnv) -> Tuple[float, Dict[str, object]]:
    """Compute reward and diagnostics using the same align rule as env.step()."""
    obj_pos = env.get_body_com(f"object{env.target_obj_id}").copy()
    ee_site_id = env.model.site("ee_site").id
    ee_pos = env.data.site_xpos[ee_site_id].copy()

    dx = float(ee_pos[0] - obj_pos[0])
    dy = float(ee_pos[1] - obj_pos[1])
    dz = float(ee_pos[2] - obj_pos[2])

    success = bool(check_alignment(ee_pos, obj_pos))

    info = {
        "success": success,
        "task_success": success,
        "task_type": "align",
        "dx": dx,
        "dy": dy,
        "dz": dz,
    }
    return float(success), info


def compute_pick_info(
    env: StretchPickEnv,
    qpos: np.ndarray,
    attachment_active: bool,
    pick_height_threshold: float,
) -> Tuple[float, Dict[str, object]]:
    """Compute pick/lift reward and diagnostics."""
    obj_start = IDX_OBJ_X + env.target_obj_id * 7
    obj_pos = np.asarray(qpos[obj_start : obj_start + 3], dtype=np.float64)
    gripper = float(qpos[IDX_GRIPPER])

    object_lifted = bool(obj_pos[2] >= pick_height_threshold)
    gripper_closed = bool(gripper <= 0.0)
    # Attachment/contact is the meaningful grasp signal here. Keep
    # gripper_closed as a diagnostic, but do not require actuator qpos to be
    # closed if the object is already held by the gripper.
    success = bool(object_lifted and attachment_active)

    info = {
        "success": success,
        "task_success": success,
        "task_type": "pick",
        "object_height": float(obj_pos[2]),
        "pick_height_threshold": float(pick_height_threshold),
        "object_lifted": object_lifted,
        "gripper": gripper,
        "gripper_closed": gripper_closed,
    }
    return float(success), info


def compute_task_info(
    env: StretchPickEnv,
    action_name: str,
    qpos: np.ndarray,
    attachment_active: bool,
    pick_height_threshold: float,
) -> Tuple[float, Dict[str, object]]:
    """Select an action-compatible success rule."""
    if "pick" in action_name:
        return compute_pick_info(
            env,
            qpos=qpos,
            attachment_active=attachment_active,
            pick_height_threshold=pick_height_threshold,
        )
    return compute_align_info(env)


def trajectory_record_to_path(
    env: StretchPickEnv,
    trajectory_record: dict,
    action_name: str,
    imsize: int,
    image_mode: str,
    depth_min: float,
    depth_max: float,
    observation_format: str,
    pointcloud_num_points: int,
    pointcloud_include_rgb: bool,
    pointcloud_source: str,
    radar_site: str,
    radar_rows: int,
    radar_cols: int,
    radar_fovy: Optional[float],
    object_pointcloud_sampling: str,
    radar_color_source: str,
    append_final_hold: bool,
    extend_final_hold_to: Optional[int],
    activate_weld: bool,
    weld_name: str,
    pick_height_threshold: float,
    force_action_dims: Dict[int, float],
    force_action_dims_from_step: List[Tuple[int, int, float]],
    force_action_dims_from_attachment: List[Tuple[int, int, float]],
    force_gripper_after_pick_aligned: Optional[float],
    pick_aligned_action_offset: int,
    force_gripper_after_place_ready: Optional[float],
    place_ready_action_offset: int,
) -> dict:
    waypoints = [np.asarray(q, dtype=np.float64) for q in trajectory_record["waypoints"]]
    if len(waypoints) < 2:
        raise ValueError("Need at least 2 waypoints to create transitions")

    if append_final_hold:
        waypoints.append(waypoints[-1].copy())
    if extend_final_hold_to is not None:
        if extend_final_hold_to < 1:
            raise ValueError(
                f"extend_final_hold_to must be positive, got {extend_final_hold_to}"
            )
        while len(waypoints) - 1 < extend_final_hold_to:
            waypoints.append(waypoints[-1].copy())

    attachment_phase = trajectory_record.get("attachment_phase") or {}
    attach_step = attachment_phase.get("attach_step")
    attach_step = int(attach_step) if attach_step is not None else None
    release_step = attachment_phase.get("release_step")
    release_step = int(release_step) if release_step is not None else None
    sequence_primitive_records = trajectory_record.get("sequence_primitive_records") or []
    moving_objects = [
        int(obj_id) for obj_id in trajectory_record.get("moving_objects", [])
    ]
    first_pick_aligned_step = (
        find_first_pick_aligned_step(env, waypoints, moving_objects)
        if force_gripper_after_pick_aligned is not None
        else None
    )
    first_place_ready_step = None
    if force_gripper_after_place_ready is not None:
        first_place_ready_step = (
            release_step
            if release_step is not None
            else find_first_place_ready_step(env, waypoints, moving_objects)
        )
    weld_id = equality_id(env, weld_name) if activate_weld and attach_step is not None else -1
    if activate_weld and attach_step is not None and weld_id < 0:
        print(f"  ⚠ Weld '{weld_name}' not found; replay will continue without weld activation")
    set_weld_active(env, weld_id, False)

    observations = []
    next_observations = []
    actions = []
    rewards = []
    terminals = []
    agent_infos = []
    env_infos = []

    rendered_observations = []
    for step, qpos in enumerate(waypoints):
        weld_active = (
            attach_step is not None
            and step >= attach_step
            and (release_step is None or step < release_step)
        )
        set_qpos_with_optional_weld(env, qpos, weld_id, weld_active)
        rendered_observations.append(
            render_observation(
                env,
                imsize,
                image_mode,
                depth_min,
                depth_max,
                observation_format,
                pointcloud_num_points,
                pointcloud_include_rgb,
                pointcloud_source,
                radar_site,
                radar_rows,
                radar_cols,
                radar_fovy,
                object_pointcloud_sampling,
                radar_color_source,
            )
        )

    num_transitions = len(waypoints) - 1
    for t in range(num_transitions):
        qpos = waypoints[t]
        next_qpos = waypoints[t + 1]

        observations.append(clone_observation(rendered_observations[t]))
        next_observations.append(clone_observation(rendered_observations[t + 1]))
        action = action_from_qpos_pair(env, qpos, next_qpos)
        action = apply_force_action_dims(action, force_action_dims)
        action = apply_force_action_dims_from_step(action, t, force_action_dims_from_step)
        action = apply_force_action_dims_from_attachment(
            action,
            t,
            attach_step,
            force_action_dims_from_attachment,
        )
        action = apply_force_gripper_after_alignment(
            action,
            t,
            first_pick_aligned_step,
            force_gripper_after_pick_aligned,
            offset=pick_aligned_action_offset,
        )
        action = apply_force_gripper_after_alignment(
            action,
            t,
            first_place_ready_step,
            force_gripper_after_place_ready,
            offset=place_ready_action_offset,
        )
        action = apply_sequence_gripper_schedule(
            action,
            t,
            sequence_primitive_records,
            close_value=force_gripper_after_pick_aligned,
            open_value=force_gripper_after_place_ready,
        )
        actions.append(action)

        next_step = t + 1
        next_weld_active = (
            attach_step is not None
            and next_step >= attach_step
            and (release_step is None or next_step < release_step)
        )
        weld_applied = set_qpos_with_optional_weld(env, next_qpos, weld_id, next_weld_active)
        attachment_active = bool(next_weld_active and weld_applied)
        reward, info = compute_task_info(
            env,
            action_name=action_name,
            qpos=next_qpos,
            attachment_active=attachment_active,
            pick_height_threshold=pick_height_threshold,
        )
        info.update(
            {
                "attachment_active": attachment_active,
                "attachment_step": attach_step,
                "release_step": release_step,
                "weld_name": weld_name if weld_id >= 0 else None,
                "weld_id": int(weld_id),
                "first_pick_aligned_step": first_pick_aligned_step,
                "pick_aligned_action_offset": int(pick_aligned_action_offset),
                "first_place_ready_step": first_place_ready_step,
                "place_ready_action_offset": int(place_ready_action_offset),
            }
        )
        rewards.append(reward)
        terminals.append(t == num_transitions - 1)
        agent_infos.append({})
        env_infos.append(info)

    # Keep the same sentinel convention as scripts/collect_stretch_trajectories.py:
    # observations and next_observations have one extra final frame.
    observations.append(clone_observation(rendered_observations[-1]))
    next_observations.append(clone_observation(rendered_observations[-1]))

    return {
        "observations": observations,
        "next_observations": next_observations,
        "actions": actions,
        "rewards": rewards,
        "terminals": terminals,
        "agent_infos": agent_infos,
        "env_infos": env_infos,
    }


def _worker_process_trajectories(
    trajectory_records: List[dict],
    action_name: str,
    scene_xml: str,
    num_objects: int,
    imsize: int,
    camera_name: str,
    image_mode: str,
    depth_min: float,
    depth_max: float,
    observation_format: str,
    pointcloud_num_points: int,
    pointcloud_num_slots: Optional[int],
    pointcloud_include_rgb: bool,
    pointcloud_source: str,
    radar_site: str,
    radar_rows: int,
    radar_cols: int,
    radar_fovy: Optional[float],
    object_pointcloud_sampling: str,
    radar_color_source: str,
    append_final_hold: bool,
    extend_final_hold_to: Optional[int],
    activate_weld: bool,
    weld_name: str,
    pick_height_threshold: float,
    force_action_dims: Dict[int, float],
    force_action_dims_from_step: List[Tuple[int, int, float]],
    force_action_dims_from_attachment: List[Tuple[int, int, float]],
    force_gripper_after_pick_aligned: Optional[float],
    pick_aligned_action_offset: int,
    force_gripper_after_place_ready: Optional[float],
    place_ready_action_offset: int,
    worker_id: int,
) -> Tuple[int, List[dict]]:
    """
    Worker function to process a batch of trajectories in a separate process.
    Returns (worker_id, list of paths).
    """
    env = StretchPickEnv(
        num_objects=num_objects,
        render_mode="rgb_array",
        camera_name=camera_name,
        scene_xml=scene_xml,
    )
    env.object_pointcloud_num_slots = pointcloud_num_slots
    paths = []

    try:
        for idx, trajectory_record in enumerate(trajectory_records):
            path = trajectory_record_to_path(
                env,
                trajectory_record,
                action_name=action_name,
                imsize=imsize,
                image_mode=image_mode,
                depth_min=depth_min,
                depth_max=depth_max,
                observation_format=observation_format,
                pointcloud_num_points=pointcloud_num_points,
                pointcloud_include_rgb=pointcloud_include_rgb,
                pointcloud_source=pointcloud_source,
                radar_site=radar_site,
                radar_rows=radar_rows,
                radar_cols=radar_cols,
                radar_fovy=radar_fovy,
                object_pointcloud_sampling=object_pointcloud_sampling,
                radar_color_source=radar_color_source,
                append_final_hold=append_final_hold,
                extend_final_hold_to=extend_final_hold_to,
                activate_weld=activate_weld,
                weld_name=weld_name,
                pick_height_threshold=pick_height_threshold,
                force_action_dims=force_action_dims,
                force_action_dims_from_step=force_action_dims_from_step,
                force_action_dims_from_attachment=force_action_dims_from_attachment,
                force_gripper_after_pick_aligned=force_gripper_after_pick_aligned,
                pick_aligned_action_offset=pick_aligned_action_offset,
                force_gripper_after_place_ready=force_gripper_after_place_ready,
                place_ready_action_offset=place_ready_action_offset,
            )
            paths.append(path)
            print(
                f"  Worker {worker_id}, Trajectory {idx}: "
                f"frames={len(path['observations'])}, "
                f"transitions={len(path['actions'])}, "
                f"success_steps={int(np.sum(path['rewards']))} "
                f"task={action_name or 'unknown'}"
            )
        return (worker_id, paths)
    finally:
        env.close()


def convert_json_to_pkl(
    input_file: Path,
    output_file: Path,
    scene_xml: str,
    num_objects: int,
    imsize: int,
    camera_name: str,
    image_mode: str,
    depth_min: float,
    depth_max: float,
    observation_format: str,
    pointcloud_num_points: int,
    pointcloud_num_slots: Optional[int],
    pointcloud_include_rgb: bool,
    pointcloud_source: str,
    radar_site: str,
    radar_rows: int,
    radar_cols: int,
    radar_fovy: Optional[float],
    object_pointcloud_sampling: str,
    radar_color_source: str,
    append_final_hold: bool,
    extend_final_hold_to: Optional[int],
    activate_weld: bool,
    weld_name: str,
    pick_height_threshold: float,
    force_action_dims: Dict[int, float],
    force_action_dims_from_step: List[Tuple[int, int, float]],
    force_action_dims_from_attachment: List[Tuple[int, int, float]],
    force_gripper_after_pick_aligned: Optional[float],
    pick_aligned_action_offset: int,
    force_gripper_after_place_ready: Optional[float],
    place_ready_action_offset: int,
    max_trajectories: Optional[int] = None,
    num_workers: int = 1,
) -> List[dict]:
    if pointcloud_num_slots is None:
        pointcloud_num_slots = int(num_objects) + 2
    if pointcloud_num_slots < 2:
        raise ValueError("pointcloud_num_slots must reserve container and gripper slots")

    data = load_trajectory_json(input_file)
    action_name = str(data.get("action", "")).lower()
    sequence_actions = data.get("sequence_actions", [])
    if not sequence_actions and data.get("trajectories"):
        sequence_actions = data["trajectories"][0].get("sequence_actions", []) or []
    sequence_action_names = {
        str(action).strip().lstrip("(").split()[0].rstrip(")").lower()
        for action in sequence_actions
        if str(action).strip()
    }
    if sequence_action_names == {"align"}:
        action_name = "align"
    trajectory_records = data.get("trajectories", [])
    if not trajectory_records:
        raise ValueError(f"No trajectories found in {input_file}")

    print(f"Loaded {len(trajectory_records)} trajectory record(s) from {input_file}")
    if max_trajectories is not None:
        if max_trajectories < 1:
            raise ValueError(f"max_trajectories must be >= 1, got {max_trajectories}")
        original_count = len(trajectory_records)
        trajectory_records = trajectory_records[:max_trajectories]
        print(
            f"Limiting conversion to first {len(trajectory_records)} "
            f"of {original_count} trajectory record(s)"
        )
    print(f"Scene XML: {scene_xml}")
    print(f"Observation format: {observation_format}")
    if extend_final_hold_to is not None:
        print(f"Extending final hold to {extend_final_hold_to} transition(s)")
    if observation_format in (
            "pointcloud", "object_pointcloud", "fused_object_pointcloud"):
        channels = 6 if pointcloud_include_rgb else 3
        if observation_format in ("object_pointcloud", "fused_object_pointcloud"):
            print(
                "Object point cloud slot shape: "
                f"({pointcloud_num_slots}, {pointcloud_num_points}, {channels})"
            )
            print(f"Object point sampling: {object_pointcloud_sampling}")
        else:
            print(
                f"Point cloud observation shape: "
                f"({pointcloud_num_points}, {channels})"
            )
        print(f"Point cloud source: {pointcloud_source}")
        if pointcloud_source == "radar":
            if pointcloud_include_rgb:
                print(f"Radar color source: {radar_color_source}")
            print(
                f"Radar site={radar_site}, grid={radar_rows}x{radar_cols}, "
                f"fovy={radar_fovy if radar_fovy is not None else 'camera'}"
            )
    if force_action_dims:
        print(f"Forcing action dimensions: {force_action_dims}")
    if force_action_dims_from_step:
        print(f"Forcing action dimensions from steps: {force_action_dims_from_step}")
    if force_action_dims_from_attachment:
        print(
            "Forcing action dimensions from attachment steps: "
            f"{force_action_dims_from_attachment}"
        )
    if force_gripper_after_pick_aligned is not None:
        print(
            "Forcing gripper after pick alignment: "
            f"value={force_gripper_after_pick_aligned}, "
            f"offset={pick_aligned_action_offset}"
        )
    if force_gripper_after_place_ready is not None:
        print(
            "Forcing gripper after place-ready state: "
            f"value={force_gripper_after_place_ready}, "
            f"offset={place_ready_action_offset}"
        )

    if num_workers <= 1:
        # Single-threaded path (original behavior)
        env = StretchPickEnv(
            num_objects=num_objects,
            render_mode="rgb_array",
            camera_name=camera_name,
            scene_xml=scene_xml,
        )
        env.object_pointcloud_num_slots = pointcloud_num_slots
        paths = []
        try:
            for idx, trajectory_record in enumerate(trajectory_records):
                path = trajectory_record_to_path(
                    env,
                    trajectory_record,
                    action_name=action_name,
                    imsize=imsize,
                    image_mode=image_mode,
                    depth_min=depth_min,
                    depth_max=depth_max,
                    observation_format=observation_format,
                    pointcloud_num_points=pointcloud_num_points,
                    pointcloud_include_rgb=pointcloud_include_rgb,
                    pointcloud_source=pointcloud_source,
                    radar_site=radar_site,
                    radar_rows=radar_rows,
                    radar_cols=radar_cols,
                    radar_fovy=radar_fovy,
                    object_pointcloud_sampling=object_pointcloud_sampling,
                    radar_color_source=radar_color_source,
                    append_final_hold=append_final_hold,
                    extend_final_hold_to=extend_final_hold_to,
                    activate_weld=activate_weld,
                    weld_name=weld_name,
                    pick_height_threshold=pick_height_threshold,
                    force_action_dims=force_action_dims,
                    force_action_dims_from_step=force_action_dims_from_step,
                    force_action_dims_from_attachment=force_action_dims_from_attachment,
                    force_gripper_after_pick_aligned=force_gripper_after_pick_aligned,
                    pick_aligned_action_offset=pick_aligned_action_offset,
                    force_gripper_after_place_ready=force_gripper_after_place_ready,
                    place_ready_action_offset=place_ready_action_offset,
                )
                paths.append(path)
                print(
                    f"  Trajectory {idx}: "
                    f"frames={len(path['observations'])}, "
                    f"transitions={len(path['actions'])}, "
                    f"success_steps={int(np.sum(path['rewards']))} "
                    f"task={action_name or 'unknown'}"
                )
        finally:
            env.close()
    else:
        # Multi-process path
        print(f"Using {num_workers} workers for parallel processing")
        
        # Distribute trajectories across workers
        chunk_size = max(1, len(trajectory_records) // num_workers)
        chunks = [
            trajectory_records[i : i + chunk_size]
            for i in range(0, len(trajectory_records), chunk_size)
        ]
        
        paths_by_worker = {}
        with ProcessPoolExecutor(max_workers=num_workers) as executor:
            futures = {}
            for worker_id, chunk in enumerate(chunks):
                future = executor.submit(
                    _worker_process_trajectories,
                    chunk,
                    action_name,
                    scene_xml,
                    num_objects,
                    imsize,
                    camera_name,
                    image_mode,
                    depth_min,
                    depth_max,
                    observation_format,
                    pointcloud_num_points,
                    pointcloud_num_slots,
                    pointcloud_include_rgb,
                    pointcloud_source,
                    radar_site,
                    radar_rows,
                    radar_cols,
                    radar_fovy,
                    object_pointcloud_sampling,
                    radar_color_source,
                    append_final_hold,
                    extend_final_hold_to,
                    activate_weld,
                    weld_name,
                    pick_height_threshold,
                    force_action_dims,
                    force_action_dims_from_step,
                    force_action_dims_from_attachment,
                    force_gripper_after_pick_aligned,
                    pick_aligned_action_offset,
                    force_gripper_after_place_ready,
                    place_ready_action_offset,
                    worker_id,
                )
                futures[future] = worker_id
            
            for future in as_completed(futures):
                worker_id, worker_paths = future.result()
                paths_by_worker[worker_id] = worker_paths
                print(f"Worker {worker_id} completed with {len(worker_paths)} path(s)")
        
        # Reconstruct paths in original order
        paths = []
        for worker_id in sorted(paths_by_worker.keys()):
            paths.extend(paths_by_worker[worker_id])

    output_file.parent.mkdir(parents=True, exist_ok=True)
    print(f"Writing {len(paths)} path(s) to {output_file} ...", flush=True)
    with open(output_file, "wb") as f:
        pickle.dump(paths, f)

    print(f"Saved {len(paths)} path(s) to {output_file}", flush=True)
    return paths


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Convert planned trajectory JSON into image-observation demonstration PKL"
    )
    parser.add_argument(
        "--input",
        type=Path,
        default=repo_root / "json_samples" / "trajectories_align_1trajs.json",
        help="Input trajectory JSON produced by trajectory_motion_planner.py",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=repo_root / "data" / "pddl_align_demos.pkl",
        help="Output PKL path",
    )
    parser.add_argument(
        "--imsize",
        type=int,
        default=48,
        help="Rendered square image size. 48 gives image_observation shape 6912.",
    )
    parser.add_argument(
        "--camera-name",
        type=str,
        default="left_front_view",
        help="MuJoCo camera name to render",
    )
    parser.add_argument(
        "--scene-xml",
        type=str,
        default="simple_scene.xml",
        help="MuJoCo scene XML under stretch_env/assets, or an absolute/relative XML path.",
    )
    parser.add_argument(
        "--num-objects",
        type=int,
        default=1,
        help="Number of object free joints to expose to StretchPickEnv and object-centric pointcloud slots.",
    )
    parser.add_argument(
        "--image-mode",
        type=str,
        choices=["rgb", "depth", "pointcloud"],
        default="rgb",
        help=(
            "Observation image type to save. Depth is normalized and repeated "
            "to 3 channels; pointcloud stores normalized camera-frame XYZ."
        ),
    )
    parser.add_argument(
        "--observation-format",
        type=str,
        choices=[
            "state", "image", "pointcloud", "object_pointcloud",
            "fused_object_pointcloud",
        ],
        default="image",
        help=(
            "Saved observation format. 'state' stores normalized simulator "
            "state vectors. 'image' keeps the existing "
            "image_observation key. 'pointcloud' saves real "
            "pointcloud_observation arrays with shape (N, 6) or (N, 3). "
            "'object_pointcloud' saves object slots as "
            "pointcloud_observation with shape (S, N, C). "
            "'fused_object_pointcloud' concatenates flattened RGB and object "
            "slots into fused_observation."
        ),
    )
    parser.add_argument(
        "--pointcloud-num-points",
        type=int,
        default=None,
        help=(
            "Scene points or points per object slot. Defaults to 2048 for "
            "scene clouds and 128 for object-centric clouds."
        ),
    )
    parser.add_argument(
        "--pointcloud-num-slots",
        type=int,
        default=None,
        help=(
            "Fixed object-centric slot cap, including reserved container and "
            "gripper slots. Missing slots are zero padded."
        ),
    )
    parser.add_argument(
        "--object-pointcloud-sampling",
        choices=["uniform", "farthest"],
        default="farthest",
        help=(
            "Downsampling method for each object slot. Farthest-point sampling "
            "is the object-centric default; uniform preserves the old behavior."
        ),
    )
    parser.add_argument(
        "--pointcloud-no-rgb",
        action="store_true",
        help="Save XYZ-only point clouds instead of XYZRGB when --observation-format pointcloud.",
    )
    parser.add_argument(
        "--pointcloud-source",
        type=str,
        choices=["camera", "radar"],
        default="camera",
        help=(
            "Real point-cloud source when --observation-format pointcloud. "
            "'camera' back-projects the camera depth image; 'radar' ray-casts "
            "from a MuJoCo site such as left_front_radar."
        ),
    )
    parser.add_argument(
        "--radar-site",
        type=str,
        default="left_front_radar",
        help="MuJoCo site used when --pointcloud-source radar.",
    )
    parser.add_argument(
        "--radar-rows",
        type=int,
        default=128,
        help="Radar/LiDAR ray grid rows when --pointcloud-source radar.",
    )
    parser.add_argument(
        "--radar-cols",
        type=int,
        default=128,
        help="Radar/LiDAR ray grid columns when --pointcloud-source radar.",
    )
    parser.add_argument(
        "--radar-fovy",
        type=float,
        default=None,
        help="Radar vertical FOV in degrees. Defaults to the render camera FOV.",
    )
    parser.add_argument(
        "--radar-color-source",
        choices=["geom", "renderer"],
        default="geom",
        help=(
            "RGB source for radar points. 'geom' assigns the exact hit geometry's "
            "MuJoCo color; 'renderer' samples the co-located rendered image."
        ),
    )
    parser.add_argument(
        "--depth-min",
        type=float,
        default=0.5,
        help="Near depth clipping value used when --image-mode depth.",
    )
    parser.add_argument(
        "--depth-max",
        type=float,
        default=3.0,
        help="Far depth clipping value used when --image-mode depth.",
    )
    parser.add_argument(
        "--num-workers",
        type=int,
        default=1,
        help="Number of worker processes for parallel trajectory processing. Use 1 for single-threaded (default).",
    )
    parser.add_argument(
        "--max-trajectories",
        type=int,
        default=None,
        help=(
            "Convert only the first N trajectories from the input JSON. "
            "Useful for making small debug PKLs from large trajectory files."
        ),
    )
    parser.add_argument(
        "--no-final-hold",
        action="store_true",
        help="Disable the final duplicate-goal transition. By default this makes N waypoints produce N actions and N+1 frames.",
    )
    parser.add_argument(
        "--extend-final-hold-to",
        type=int,
        default=None,
        metavar="NUM_TRANSITIONS",
        help=(
            "Pad each trajectory by repeating its final waypoint until it has "
            "NUM_TRANSITIONS actions. Useful for teaching post-success hold "
            "behavior, e.g. place release staying open until 110 steps."
        ),
    )
    parser.add_argument(
        "--no-weld-activation",
        action="store_true",
        help="Disable gripper-object weld activation at trajectory attachment_step.",
    )
    parser.add_argument(
        "--weld-name",
        type=str,
        default="gripper_object_weld",
        help="MuJoCo equality weld to activate at attachment_step.",
    )
    parser.add_argument(
        "--pick-height-threshold",
        type=float,
        default=0.85,
        help="Object z height required for pick success reward (default: 0.85).",
    )
    parser.add_argument(
        "--force-action-dim",
        action="append",
        default=[],
        metavar="INDEX=VALUE",
        help=(
            "Force one normalized action dimension to a fixed value for every transition. "
            "Can be repeated. Action dims: 0=base, 1=lift, 2=arm, 3=gripper. "
            "Example for pick_grasp force-close: --force-action-dim 3=-1.0"
        ),
    )
    parser.add_argument(
        "--force-action-dim-from-step",
        action="append",
        default=[],
        metavar="INDEX=VALUE:START_STEP",
        help=(
            "Force one normalized action dimension to a fixed value only from "
            "START_STEP onward. Can be repeated. Action dims: 0=base, 1=lift, "
            "2=arm, 3=gripper. Example: --force-action-dim-from-step 3=-0.1:25"
        ),
    )
    parser.add_argument(
        "--force-action-dim-from-attachment",
        action="append",
        default=[],
        metavar="INDEX=VALUE:OFFSET",
        help=(
            "Force one normalized action dimension from each trajectory's "
            "attachment_step plus OFFSET onward. Can be repeated. Action dims: "
            "0=base, 1=lift, 2=arm, 3=gripper. Example: "
            "--force-action-dim-from-attachment 3=-0.1:0 starts closing at "
            "the recorded attach step; use 3=-0.1:-2 to start two transitions earlier."
        ),
    )
    parser.add_argument(
        "--force-gripper-action",
        type=float,
        default=None,
        help=(
            "Convenience alias for --force-action-dim 3=VALUE. "
            "For pick_grasp force-close, use --force-gripper-action -1.0."
        ),
    )
    parser.add_argument(
        "--force-gripper-after-pick-aligned",
        type=float,
        default=None,
        help=(
            "Force gripper action to VALUE from the first transition whose "
            "start waypoint is aligned with the picked object. This is useful "
            "for pick trajectories where the close timing should follow actual "
            "x/y/z alignment instead of a fixed step. Example: "
            "--force-gripper-after-pick-aligned -0.1"
        ),
    )
    parser.add_argument(
        "--pick-aligned-action-offset",
        type=int,
        default=0,
        help=(
            "Step offset for --force-gripper-after-pick-aligned. Default 0 "
            "starts closing on the action taken from the first aligned waypoint; "
            "1 starts one transition later."
        ),
    )
    parser.add_argument(
        "--force-gripper-after-place-ready",
        type=float,
        default=None,
        help=(
            "Force gripper action to VALUE from the first transition whose "
            "start waypoint has the object placed inside the container at the "
            "release height. Example for place release: "
            "--force-gripper-after-place-ready 0.1"
        ),
    )
    parser.add_argument(
        "--place-ready-action-offset",
        type=int,
        default=0,
        help=(
            "Step offset for --force-gripper-after-place-ready. Default 0 "
            "starts opening on the action taken from the first place-ready waypoint; "
            "1 starts one transition later."
        ),
    )
    args = parser.parse_args()
    if args.pointcloud_num_points is None:
        args.pointcloud_num_points = (
            128 if args.observation_format in (
                "object_pointcloud", "fused_object_pointcloud") else 2048
        )
    force_action_dim_bindings = list(args.force_action_dim)
    if args.force_gripper_action is not None:
        force_action_dim_bindings.append(f"3={args.force_gripper_action}")
    force_action_dims = parse_force_action_dims(force_action_dim_bindings)
    force_action_dims_from_step = parse_force_action_dims_from_step(
        list(args.force_action_dim_from_step)
    )
    force_action_dims_from_attachment = parse_force_action_dims_from_attachment(
        list(args.force_action_dim_from_attachment)
    )
    if (
        args.force_gripper_after_pick_aligned is not None
        and not -1.0 <= args.force_gripper_after_pick_aligned <= 1.0
    ):
        raise ValueError(
            "--force-gripper-after-pick-aligned must be in [-1, 1], got "
            f"{args.force_gripper_after_pick_aligned}"
        )
    if (
        args.force_gripper_after_place_ready is not None
        and not -1.0 <= args.force_gripper_after_place_ready <= 1.0
    ):
        raise ValueError(
            "--force-gripper-after-place-ready must be in [-1, 1], got "
            f"{args.force_gripper_after_place_ready}"
        )

    convert_json_to_pkl(
        input_file=args.input,
        output_file=args.output,
        scene_xml=args.scene_xml,
        num_objects=args.num_objects,
        imsize=args.imsize,
        camera_name=args.camera_name,
        image_mode=args.image_mode,
        depth_min=args.depth_min,
        depth_max=args.depth_max,
        observation_format=args.observation_format,
        pointcloud_num_points=args.pointcloud_num_points,
        pointcloud_num_slots=args.pointcloud_num_slots,
        pointcloud_include_rgb=not args.pointcloud_no_rgb,
        pointcloud_source=args.pointcloud_source,
        radar_site=args.radar_site,
        radar_rows=args.radar_rows,
        radar_cols=args.radar_cols,
        radar_fovy=args.radar_fovy,
        object_pointcloud_sampling=args.object_pointcloud_sampling,
        radar_color_source=args.radar_color_source,
        append_final_hold=not args.no_final_hold,
        extend_final_hold_to=args.extend_final_hold_to,
        activate_weld=not args.no_weld_activation,
        weld_name=args.weld_name,
        pick_height_threshold=args.pick_height_threshold,
        force_action_dims=force_action_dims,
        force_action_dims_from_step=force_action_dims_from_step,
        force_action_dims_from_attachment=force_action_dims_from_attachment,
        force_gripper_after_pick_aligned=args.force_gripper_after_pick_aligned,
        pick_aligned_action_offset=args.pick_aligned_action_offset,
        force_gripper_after_place_ready=args.force_gripper_after_place_ready,
        place_ready_action_offset=args.place_ready_action_offset,
        max_trajectories=args.max_trajectories,
        num_workers=args.num_workers,
    )


if __name__ == "__main__":
    main()
