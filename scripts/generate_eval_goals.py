#!/usr/bin/env python3
"""
Generate eval_goals.pkl for Stable Contrastive RL with StretchPickEnv.

PresampledPathDistribution expects a dict:
  {
    'image_desired_goal': np.array of shape (N, flat_image_size),  # CWH flattened
    'object_xyz': np.array of shape (N, 3),                        # goal object position in world frame
    'reset_object_xyz': np.array of shape (N, 3),                  # reset object position in world frame
    'container_xyz': np.array of shape (N, 3),                     # optional container position
  }

where flat_image_size = C * W * H = 3 * 48 * 48 = 6912 (float32, values in [0, 1]).

Usage:
  conda run -p ${VIRTUAL_ENV} \
    python scripts/generate_eval_goals.py \
    --num-goals 500 \
    --save-path data/stretch_align/eval_goals.pkl \
    --goal-image-input-format CHW \
    --camera-name left_front_view
"""
import argparse
import importlib
import inspect
import json
import os
import pickle
import sys

import numpy as np

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)


def _to_cwh_image(img, input_format, image_size):
    """
    Convert image to CWH layout (channels, width, height).

    Supported input formats:
      - CHW: (C, H, W) or flattened CHW
      - CWH: (C, W, H) or flattened CWH
      - HWC: (H, W, C) or flattened HWC
    """
    arr = np.asarray(img)

    if arr.ndim == 1:
        if arr.size != 3 * image_size * image_size:
            raise ValueError(
                f"Flat image size mismatch: got {arr.size}, expected {3 * image_size * image_size}"
            )
        if input_format == 'CHW':
            arr = arr.reshape(3, image_size, image_size).transpose(0, 2, 1)
        elif input_format == 'CWH':
            arr = arr.reshape(3, image_size, image_size)
        elif input_format == 'HWC':
            arr = arr.reshape(image_size, image_size, 3).transpose(2, 1, 0)
        else:
            raise ValueError(f"Unsupported input format: {input_format}")
        return arr

    if arr.ndim == 3:
        if input_format == 'CHW':
            return arr.transpose(0, 2, 1)
        if input_format == 'CWH':
            return arr
        if input_format == 'HWC':
            return arr.transpose(2, 1, 0)
        raise ValueError(f"Unsupported input format: {input_format}")

    raise ValueError(f"Unsupported image rank {arr.ndim}; expected 1-D or 3-D image array.")


def _configure_mujoco_gl(mujoco_gl_arg: str) -> str:
    """
    Configure MUJOCO_GL before importing MuJoCo/Gym env modules.
    Priority:
      1) Existing MUJOCO_GL env var
      2) --mujoco-gl CLI arg (if not auto)
      3) Auto-select ('glfw' with display, else 'egl')
    """
    existing = os.environ.get('MUJOCO_GL')
    if existing:
        print(f'[RenderConfig] Using existing MUJOCO_GL={existing}')
        return existing

    if mujoco_gl_arg != 'auto':
        selected = mujoco_gl_arg
    else:
        has_display = bool(os.environ.get('DISPLAY') or os.environ.get('WAYLAND_DISPLAY'))
        selected = 'glfw' if has_display else 'egl'

    os.environ['MUJOCO_GL'] = selected

    if selected in ('egl', 'osmesa') and 'PYOPENGL_PLATFORM' not in os.environ:
        os.environ['PYOPENGL_PLATFORM'] = selected

    print(f'[RenderConfig] Set MUJOCO_GL={selected}')
    if 'PYOPENGL_PLATFORM' in os.environ:
        print(f"[RenderConfig] PYOPENGL_PLATFORM={os.environ['PYOPENGL_PLATFORM']}")
    return selected


def _make_env(
    env_factory: str,
    camera_name: str,
    image_size: int,
    num_objects: int,
    task_stage: str,
    image_mode: str,
    depth_min: float,
    depth_max: float,
    scene_xml: str,
):
    print(f'Creating environment via {env_factory} ...')
    module_name, factory_name = env_factory.split(':', 1)
    module = importlib.import_module(module_name)
    factory = getattr(module, factory_name)

    factory_sig = inspect.signature(factory)
    factory_kwargs = {}
    if 'camera_name' in factory_sig.parameters:
        factory_kwargs['camera_name'] = camera_name
    if 'image_width' in factory_sig.parameters:
        factory_kwargs['image_width'] = image_size
    if 'image_height' in factory_sig.parameters:
        factory_kwargs['image_height'] = image_size
    if 'num_objects' in factory_sig.parameters:
        factory_kwargs['num_objects'] = num_objects
    if 'task_stage' in factory_sig.parameters:
        factory_kwargs['task_stage'] = task_stage
    if 'image_mode' in factory_sig.parameters:
        factory_kwargs['image_mode'] = image_mode
    if 'depth_min' in factory_sig.parameters:
        factory_kwargs['depth_min'] = depth_min
    if 'depth_max' in factory_sig.parameters:
        factory_kwargs['depth_max'] = depth_max
    if 'scene_xml' in factory_sig.parameters:
        factory_kwargs['scene_xml'] = scene_xml

    env = factory(**factory_kwargs)
    print(f'Factory kwargs: {factory_kwargs}')
    return env


def _image_to_flat_float_cwh(img, input_format: str, image_size: int) -> np.ndarray:
    img_cwh = _to_cwh_image(img, input_format=input_format, image_size=image_size)
    img_flat = img_cwh.flatten()
    if img_flat.dtype == np.uint8:
        img_flat = img_flat.astype(np.float32) / 255.0
    return img_flat.astype(np.float32)


def _depth_to_uint8_hwc(
    depth,
    image_size: int,
    depth_min: float = 0.5,
    depth_max: float = 3.0,
) -> np.ndarray:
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
    if depth_u8.shape[:2] != (image_size, image_size):
        from PIL import Image as PILImage

        depth_u8 = np.asarray(
            PILImage.fromarray(depth_u8).resize((image_size, image_size), PILImage.NEAREST)
        )
    return np.repeat(depth_u8[:, :, None], 3, axis=2)


def _camera_fovy_degrees(base_env) -> float:
    import mujoco

    camera_name = getattr(base_env, 'camera_name', None)
    camera_id = -1
    if camera_name:
        camera_id = mujoco.mj_name2id(
            base_env.model,
            mujoco.mjtObj.mjOBJ_CAMERA,
            camera_name,
        )
    if camera_id >= 0:
        fovy = float(base_env.model.cam_fovy[camera_id])
        if fovy > 0.0:
            return fovy
    return 45.0


def _pointcloud_to_uint8_hwc(
    base_env,
    depth,
    image_size: int,
    depth_min: float = 0.5,
    depth_max: float = 3.0,
) -> np.ndarray:
    if depth_max <= depth_min:
        raise ValueError(f"depth_max must be greater than depth_min, got {depth_min}, {depth_max}")

    depth = np.asarray(depth, dtype=np.float32)
    finite = np.isfinite(depth)
    depth = np.where(finite, depth, depth_max)
    depth = np.clip(depth, depth_min, depth_max)

    height, width = depth.shape[:2]
    fovy = np.deg2rad(_camera_fovy_degrees(base_env))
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
    z_u8 = np.clip((1.0 - (z - depth_min) / max(depth_max - depth_min, 1e-6)) * 255.0, 0.0, 255.0).astype(np.uint8)

    image = np.stack([x_u8, y_u8, z_u8], axis=-1)
    if image.shape[:2] != (image_size, image_size):
        from PIL import Image as PILImage

        image = np.asarray(
            PILImage.fromarray(image).resize((image_size, image_size), PILImage.NEAREST)
        )
    return image


def _render_current_state_flat(
    base_env,
    image_size: int,
    image_mode: str = 'rgb',
    depth_min: float = 0.5,
    depth_max: float = 3.0,
) -> np.ndarray:
    if base_env.mujoco_renderer is None:
        _ = base_env.render()

    if image_mode == 'depth':
        image = _depth_to_uint8_hwc(
            base_env.mujoco_renderer.render('depth_array'),
            image_size,
            depth_min=depth_min,
            depth_max=depth_max,
        )
    elif image_mode == 'pointcloud':
        image = _pointcloud_to_uint8_hwc(
            base_env,
            base_env.mujoco_renderer.render('depth_array'),
            image_size,
            depth_min=depth_min,
            depth_max=depth_max,
        )
    elif image_mode == 'rgb':
        image = base_env.mujoco_renderer.render('rgb_array')
    else:
        raise ValueError(f"Unsupported image_mode={image_mode!r}; expected 'rgb', 'depth', or 'pointcloud'")

    if image.shape[:2] != (image_size, image_size):
        from PIL import Image as PILImage

        image = np.asarray(
            PILImage.fromarray(image).resize((image_size, image_size), PILImage.BILINEAR)
        )
    return _image_to_flat_float_cwh(image, input_format='HWC', image_size=image_size)


def _depth_rgb_to_pointcloud_array(
    base_env,
    depth,
    rgb,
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

    valid = np.isfinite(depth) & (depth >= depth_min) & (depth <= depth_max)
    channels = 6 if include_rgb else 3
    if not np.any(valid):
        return np.zeros((num_points, channels), dtype=np.float32)

    height, width = depth.shape[:2]
    fovy = np.deg2rad(_camera_fovy_degrees(base_env))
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
        points = np.concatenate([xyz, rgb[valid].reshape(-1, 3).astype(np.float32)], axis=1)
    else:
        points = xyz

    count = points.shape[0]
    if count >= num_points:
        idxs = np.linspace(0, count - 1, num_points).astype(np.int64)
        return points[idxs].astype(np.float32)

    repeats = int(np.ceil(num_points / max(count, 1)))
    return np.tile(points, (repeats, 1))[:num_points].astype(np.float32)


def _render_current_state_pointcloud(
    base_env,
    depth_min: float,
    depth_max: float,
    num_points: int,
    include_rgb: bool = True,
    pointcloud_source: str = 'camera',
    radar_site: str = 'left_front_radar',
    radar_rows: int = 128,
    radar_cols: int = 128,
    radar_fovy: float = None,
    radar_color_source: str = 'geom',
) -> np.ndarray:
    if base_env.mujoco_renderer is None:
        _ = base_env.render()
    if pointcloud_source == 'radar':
        from pddl_scripts.trajectory_json_to_pkl import cast_radar_pointcloud_array

        return cast_radar_pointcloud_array(
            base_env,
            site_name=radar_site,
            fovy_degrees=_camera_fovy_degrees(base_env) if radar_fovy is None else radar_fovy,
            ray_rows=radar_rows,
            ray_cols=radar_cols,
            depth_min=depth_min,
            depth_max=depth_max,
            num_points=num_points,
            include_rgb=include_rgb,
            color_source=radar_color_source,
        )
    if pointcloud_source != 'camera':
        raise ValueError(f"Unsupported pointcloud_source={pointcloud_source!r}")
    return _depth_rgb_to_pointcloud_array(
        base_env,
        base_env.mujoco_renderer.render('depth_array'),
        base_env.mujoco_renderer.render('rgb_array'),
        depth_min=depth_min,
        depth_max=depth_max,
        num_points=num_points,
        include_rgb=include_rgb,
    )


def _render_current_state_object_pointcloud(
    base_env,
    depth_min: float,
    depth_max: float,
    points_per_slot: int,
    num_slots: int = None,
    include_rgb: bool = False,
    pointcloud_source: str = 'radar',
    radar_site: str = 'left_front_radar',
    radar_rows: int = 128,
    radar_cols: int = 128,
    radar_fovy: float = None,
    sampling_method: str = 'farthest',
    radar_color_source: str = 'geom',
) -> np.ndarray:
    from pddl_scripts.trajectory_json_to_pkl import object_centric_pointcloud_array

    return object_centric_pointcloud_array(
        base_env,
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
        num_slots=num_slots,
    )


def _render_current_goal(args, base_env):
    if args.observation_format == 'state':
        state = base_env._normalize_obs(base_env._get_obs_internal())
        return state.astype(np.float32)
    if args.observation_format == 'image':
        return _render_current_state_flat(
            base_env,
            args.image_size,
            args.image_mode,
            depth_min=args.depth_min,
            depth_max=args.depth_max,
        )
    if args.observation_format == 'pointcloud':
        return _render_current_state_pointcloud(
            base_env,
            depth_min=args.depth_min,
            depth_max=args.depth_max,
            num_points=args.pointcloud_num_points,
            include_rgb=not args.pointcloud_no_rgb,
            pointcloud_source=args.pointcloud_source,
            radar_site=args.radar_site,
            radar_rows=args.radar_rows,
            radar_cols=args.radar_cols,
            radar_fovy=args.radar_fovy,
            radar_color_source=args.radar_color_source,
        )
    if args.observation_format == 'object_pointcloud':
        return _render_current_state_object_pointcloud(
            base_env,
            depth_min=args.depth_min,
            depth_max=args.depth_max,
            points_per_slot=args.pointcloud_num_points,
            num_slots=args.pointcloud_num_slots,
            include_rgb=not args.pointcloud_no_rgb,
            pointcloud_source=args.pointcloud_source,
            radar_site=args.radar_site,
            radar_rows=args.radar_rows,
            radar_cols=args.radar_cols,
            radar_fovy=args.radar_fovy,
            sampling_method=args.object_pointcloud_sampling,
            radar_color_source=args.radar_color_source,
        )
    if args.observation_format == 'fused_object_pointcloud':
        image = _render_current_state_flat(
            base_env,
            args.image_size,
            args.image_mode,
            depth_min=args.depth_min,
            depth_max=args.depth_max,
        )
        pointcloud = _render_current_state_object_pointcloud(
            base_env,
            depth_min=args.depth_min,
            depth_max=args.depth_max,
            points_per_slot=args.pointcloud_num_points,
            num_slots=args.pointcloud_num_slots,
            include_rgb=not args.pointcloud_no_rgb,
            pointcloud_source=args.pointcloud_source,
            radar_site=args.radar_site,
            radar_rows=args.radar_rows,
            radar_cols=args.radar_cols,
            radar_fovy=args.radar_fovy,
            sampling_method=args.object_pointcloud_sampling,
            radar_color_source=args.radar_color_source,
        )
        return np.concatenate([image.reshape(-1), pointcloud.reshape(-1)]).astype(
            np.float32)
    raise ValueError(
        f"Unsupported observation_format={args.observation_format!r}; "
        "expected 'state', 'image', 'pointcloud', 'object_pointcloud', or "
        "'fused_object_pointcloud'"
    )


def _object_qpos_slice(base_env, obj_id: int) -> slice:
    import mujoco

    joint_name = f'object{obj_id}:joint'
    joint_id = mujoco.mj_name2id(base_env.model, mujoco.mjtObj.mjOBJ_JOINT, joint_name)
    if joint_id >= 0:
        start = int(base_env.model.jnt_qposadr[joint_id])
        return slice(start, start + 7)

    start = 21 + obj_id * 7
    return slice(start, start + 7)


def _container_qpos_slice(base_env, container_id: int = 0):
    import mujoco

    joint_name = f'container{container_id}:joint'
    joint_id = mujoco.mj_name2id(base_env.model, mujoco.mjtObj.mjOBJ_JOINT, joint_name)
    if joint_id < 0:
        return None
    start = int(base_env.model.jnt_qposadr[joint_id])
    return slice(start, start + 7)


def _current_container_xyz(base_env, container_id: int = 0):
    import mujoco

    qpos_slice = _container_qpos_slice(base_env, container_id)
    if qpos_slice is not None:
        return np.asarray(
            base_env.data.qpos[qpos_slice.start:qpos_slice.start + 3],
            dtype=np.float32,
        )

    body_name = f'container{container_id}'
    body_id = mujoco.mj_name2id(base_env.model, mujoco.mjtObj.mjOBJ_BODY, body_name)
    if body_id >= 0 and hasattr(base_env, '_container_pos'):
        return np.asarray(base_env._container_pos(container_id), dtype=np.float32)

    return np.zeros(3, dtype=np.float32)


def _sample_table_xyz_outside_container(
    num_samples: int,
    container_xyz: np.ndarray,
    table_z: float,
    seed: int,
) -> np.ndarray:
    """Sample deterministic random table object poses outside container0."""
    table_x_center = 0.0
    table_y_center = -0.55
    # These are object-center bounds, not table-edge bounds. Keep a margin so
    # reset objects do not spawn partly off the tabletop.
    table_x_half = 0.24
    table_y_half = 0.07
    container_inner_half_x = 0.15
    container_inner_half_y = 0.11
    container_margin = 0.035

    rng = np.random.default_rng(seed)
    reset_xyz = np.zeros((num_samples, 3), dtype=np.float32)
    for i in range(num_samples):
        container = np.asarray(container_xyz[i], dtype=np.float32)
        for _attempt in range(10000):
            xy = rng.uniform(
                low=np.array([
                    table_x_center - table_x_half,
                    table_y_center - table_y_half,
                ], dtype=np.float32),
                high=np.array([
                    table_x_center + table_x_half,
                    table_y_center + table_y_half,
                ], dtype=np.float32),
            )
            inside_container = (
                abs(float(xy[0] - container[0])) <= container_inner_half_x + container_margin
                and abs(float(xy[1] - container[1])) <= container_inner_half_y + container_margin
            )
            if not inside_container:
                reset_xyz[i] = np.array([xy[0], xy[1], table_z], dtype=np.float32)
                break
        else:
            raise RuntimeError(
                "Could not sample reset_object_xyz outside the container. "
                "The table/container bounds may leave no valid space."
            )
    return reset_xyz


def _reset_object_xyz_from_goal(
    args,
    goal_object_xyz: np.ndarray,
    goal_container_xyz: np.ndarray,
) -> np.ndarray:
    """
    Build the object pose used at environment reset.

    For lifted pick goals, the desired image/state has the object in the air,
    but evaluation should start with the same x/y object pose on the table.
    ContextualEnv prefers reset_object_xyz over object_xyz when resetting.
    """
    reset_object_xyz = np.asarray(goal_object_xyz, dtype=np.float32).copy()

    policy = args.reset_object_z_policy
    if policy == 'auto':
        action_name = args.action.strip().split()[0].lstrip('(') if args.action else ''
        is_pick_goal = (
            args.task_stage in ('pick_grasp', 'pick_stage2', 'pick_stage3', 'cluttered_pick')
            or action_name in ('cluttered_pick', 'pick')
        )
        policy = 'table' if is_pick_goal else 'goal'

    if policy == 'random-table-outside-container':
        return _sample_table_xyz_outside_container(
            len(goal_object_xyz),
            goal_container_xyz,
            table_z=args.reset_object_table_z,
            seed=args.seed,
        )

    if policy == 'table':
        reset_object_xyz[:, 2] = np.float32(args.reset_object_table_z)
    elif policy != 'goal':
        raise ValueError(f"Unsupported reset object z policy: {args.reset_object_z_policy!r}")

    return reset_object_xyz


def _target_object_id_from_sample(sample: dict, state: dict, fallback: int) -> int:
    for key in ('target_object_id', 'object_id'):
        if key in sample:
            return int(sample[key])

    for key in ('target_object', 'object'):
        if key in sample:
            value = str(sample[key])
            if value.startswith('object'):
                return int(value[len('object'):])

    object_ids = sorted(
        int(key[len('object'):key.index('_pos')])
        for key in state
        if key.startswith('object') and '_pos' in key
    )
    return object_ids[0] if object_ids else fallback


def _infer_num_objects_from_json(data, default: int) -> int:
    max_obj_id = -1

    def visit_state(state):
        nonlocal max_obj_id
        if not isinstance(state, dict):
            return
        for key in state:
            if key.startswith('object') and '_pos' in key:
                max_obj_id = max(max_obj_id, int(key[len('object'):key.index('_pos')]))

    samples = data.get('samples', []) if isinstance(data, dict) else []
    for sample in samples:
        visit_state(sample.get('initial_state'))
        visit_state(sample.get('goal_state'))

    return max(default, max_obj_id + 1)


def _load_json_records(input_json: str, source: str):
    if not input_json:
        raise ValueError(f'--input-json is required when --source {source}')

    with open(input_json, 'r') as f:
        data = json.load(f)

    if source == 'sampled-states':
        records = data.get('samples') if isinstance(data, dict) else data
    elif source == 'trajectories':
        records = data.get('trajectories') if isinstance(data, dict) else data
    else:
        raise ValueError(f'Unsupported JSON source: {source}')

    if not isinstance(records, list) or not records:
        raise ValueError(f'No {source} records found in {input_json}')

    return data, records


def _make_serializable(val):
    if isinstance(val, np.ndarray):
        return [_make_serializable(v) for v in val.tolist()]
    if isinstance(val, np.generic):
        return val.item()
    if isinstance(val, (list, tuple)):
        return [_make_serializable(v) for v in val]
    if isinstance(val, dict):
        return {k: _make_serializable(v) for k, v in val.items()}
    if isinstance(val, set):
        return [_make_serializable(v) for v in sorted(val)]
    return val


def _sample_records_with_sampler(args):
    """
    Generate random eval states in-process, then render them as eval goals.

    This is the one-command path. training_descriptor_sampler.main still writes
    its normal JSON as a helpful debug artifact, but the eval-goal script does
    not require the user to pass that JSON as a second manual step.
    """
    from pddl_scripts.training_descriptor_sampler import main as sampler_main
    from pddl_scripts.training_descriptor_sampler import unpack_sample_pair

    result = sampler_main(
        num_samples=args.num_goals,
        symbolic_action_text=args.action,
        problem_file=args.problem_file,
        domain_file=args.domain_file,
        num_objects=None if args.num_objects < 1 else args.num_objects,
        target_policy=args.target_policy,
    )
    if result is None:
        raise RuntimeError('training_descriptor_sampler.main returned None')

    _initial_config, default_goal_config, sampled_pairs = result
    records = []
    for pair in sampled_pairs:
        initial_state, goal_state, metadata, _sample_goal_config = unpack_sample_pair(
            pair,
            default_goal_config,
        )
        record = {
            'initial_state': _make_serializable(initial_state),
            'goal_state': _make_serializable(goal_state),
        }
        record.update(_make_serializable(metadata))
        records.append(record)

    action_name = args.action.strip().split()[0].lstrip('(')
    data = {
        'action': action_name,
        'num_samples': len(records),
        'samples': records,
    }
    return data, records


def _apply_sampled_goal_state(base_env, sample: dict, goal_state_key: str):
    import mujoco
    from pddl_scripts.trajectory_motion_planner import (
        IDX_GRIPPER,
        _set_gripper_value,
        apply_sampled_state_to_mujoco,
        build_contact_aware_close_phase,
        ik_solve,
    )

    goal_state = sample.get(goal_state_key)
    if goal_state is None:
        raise KeyError(f"Sample does not contain '{goal_state_key}'")

    qpos = apply_sampled_state_to_mujoco(base_env, goal_state)
    target_obj_id = _target_object_id_from_sample(sample, goal_state, fallback=0)
    ee_pos = goal_state.get('ee_pos')
    if ee_pos is not None:
        q_ik = ik_solve(base_env, np.asarray(ee_pos, dtype=np.float64), initial_qpos=qpos)
        if q_ik is not None:
            qpos = q_ik
        else:
            print('  ⚠ IK failed for sampled goal; rendering object/container state without EE IK')

    if goal_state.get('gripper_state') == 'closed':
        # Descriptor-level "closed" can fully close the simplified gripper
        # through the object. For eval-goal images, use the same contact-aware
        # aperture as the trajectory planner so held-object goals look physical.
        q_open = qpos.copy()
        q_closed = qpos.copy()
        gripper_open = float(getattr(base_env, '_obs_robot_high', [0, 0, 0, 0.04])[3])
        _set_gripper_value(q_open, gripper_open)
        _phase, q_attach, contact_found = build_contact_aware_close_phase(
            base_env,
            q_open,
            q_closed,
            [target_obj_id],
            num_steps=2,
        )
        qpos = q_attach
        if contact_found:
            print(
                f"  ✓ Eval holding goal object{target_obj_id}: "
                f"contact-aware gripper={qpos[IDX_GRIPPER]:+.4f}"
            )
        else:
            fallback_gripper = 0.002
            _set_gripper_value(qpos, fallback_gripper)
            print(
                f"  ⚠ Eval holding goal object{target_obj_id}: contact not found; "
                f"using fallback gripper={fallback_gripper:+.4f}"
            )

    base_env.set_state(qpos, np.zeros(base_env.model.nv))
    mujoco.mj_forward(base_env.model, base_env.data)
    return goal_state


def _apply_trajectory_goal_state(base_env, trajectory: dict):
    import mujoco

    waypoints = trajectory.get('waypoints')
    if not waypoints:
        raise KeyError("Trajectory record does not contain non-empty 'waypoints'")

    qpos = np.asarray(waypoints[-1], dtype=np.float64)
    if len(qpos) != base_env.model.nq:
        raise ValueError(
            f'Final waypoint qpos length {len(qpos)} does not match env.model.nq {base_env.model.nq}. '
            'Try passing the matching --num-objects for this trajectory file.'
        )

    base_env.set_state(qpos, np.zeros(base_env.model.nv))
    mujoco.mj_forward(base_env.model, base_env.data)
    return qpos


def _current_objects_xyz(base_env, num_objects: int) -> np.ndarray:
    xyz = np.zeros((num_objects, 3), dtype=np.float32)
    for obj_id in range(num_objects):
        obj_slice = _object_qpos_slice(base_env, obj_id)
        xyz[obj_id] = np.asarray(
            base_env.data.qpos[obj_slice.start:obj_slice.start + 3],
            dtype=np.float32,
        )
    return xyz


def _reset_objects_from_state(
    state: dict,
    num_objects: int,
    fallback: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Return paired reset poses and a mask for poses present in initial_state."""
    xyz = np.asarray(fallback, dtype=np.float32).copy()
    mask = np.zeros(num_objects, dtype=np.float32)
    if not isinstance(state, dict):
        return xyz, mask

    for obj_id in range(num_objects):
        key = f"object{obj_id}_pos"
        if key not in state:
            continue
        arr = np.asarray(state[key], dtype=np.float32).reshape(-1)
        if arr.size >= 3:
            xyz[obj_id] = arr[:3]
            mask[obj_id] = 1.0
    return xyz, mask


def _collect_goals_from_env(
    args,
    env,
    base_env,
    goal_images,
    goal_object_xyz,
    goal_objects_xyz,
    reset_objects_xyz,
    reset_objects_mask,
    goal_container_xyz,
    target_obj_id: int,
    num_objects: int,
):
    print(f'Sampling {args.num_goals} goal images from env.reset()...')
    for i in range(args.num_goals):
        obs, _info = env.reset()
        if args.observation_format == 'image':
            goal_images[i] = _image_to_flat_float_cwh(
                obs['image_desired_goal'],
                input_format=args.goal_image_input_format,
                image_size=args.image_size,
            )
        else:
            goal_images[i] = _render_current_goal(args, base_env)

        obj_slice = _object_qpos_slice(base_env, target_obj_id)
        goal_object_xyz[i] = np.asarray(
            base_env.data.qpos[obj_slice.start:obj_slice.start + 3],
            dtype=np.float32,
        )
        goal_objects_xyz[i] = _current_objects_xyz(base_env, num_objects)
        reset_objects_xyz[i] = goal_objects_xyz[i]
        reset_objects_mask[i] = 1.0
        goal_container_xyz[i] = _current_container_xyz(base_env, 0)

        if (i + 1) % 50 == 0:
            print(f'  sampled {i + 1}/{args.num_goals}')


def _record_index(i: int, num_records: int, rng, sample_order: str) -> int:
    if sample_order == 'random':
        return int(rng.integers(0, num_records))
    return i % num_records


def _filter_unaligned_place_resets(
    records,
    container_half_x: float = 0.13,
    container_half_y: float = 0.09,
):
    """Keep place contexts whose held object starts outside alignment bounds."""
    filtered = []
    for sample in records:
        initial = sample.get('initial_state', {})
        obj_id = _target_object_id_from_sample(sample, initial, 0)
        container_id = int(sample.get('target_container_id', 0))
        object_xyz = np.asarray(
            initial.get(f'object{obj_id}_pos', []), dtype=np.float32
        ).reshape(-1)
        container_xyz = np.asarray(
            initial.get(f'container{container_id}_pos', []), dtype=np.float32
        ).reshape(-1)
        if object_xyz.size < 2 or container_xyz.size < 2:
            raise ValueError(
                'Cannot enforce an unaligned place reset because an initial '
                'object or container pose is missing.'
            )
        dx, dy = object_xyz[:2] - container_xyz[:2]
        aligned = abs(float(dx)) <= container_half_x and abs(float(dy)) <= container_half_y
        if not aligned:
            filtered.append(sample)
    return filtered


def _collect_goals_from_sampled_states(
    args,
    base_env,
    records,
    goal_images,
    goal_object_xyz,
    goal_objects_xyz,
    reset_objects_xyz,
    reset_objects_mask,
    goal_container_xyz,
    target_obj_id: int,
    num_objects: int,
):
    print(f'Rendering {args.num_goals} goal images from sampled states...')
    rng = np.random.default_rng(args.seed)
    for i in range(args.num_goals):
        sample = records[_record_index(i, len(records), rng, args.sample_order)]
        goal_state = _apply_sampled_goal_state(base_env, sample, args.goal_state_key)
        sample_obj_id = _target_object_id_from_sample(sample, goal_state, target_obj_id)

        goal_images[i] = _render_current_goal(args, base_env)

        obj_slice = _object_qpos_slice(base_env, sample_obj_id)
        goal_object_xyz[i] = np.asarray(
            base_env.data.qpos[obj_slice.start:obj_slice.start + 3],
            dtype=np.float32,
        )
        goal_objects_xyz[i] = _current_objects_xyz(base_env, num_objects)
        reset_objects_xyz[i], reset_objects_mask[i] = _reset_objects_from_state(
            sample.get('initial_state', {}),
            num_objects,
            goal_objects_xyz[i],
        )
        goal_container_xyz[i] = _current_container_xyz(base_env, 0)

        if (i + 1) % 50 == 0:
            print(f'  rendered {i + 1}/{args.num_goals}')


def _collect_goals_from_trajectories(
    args,
    base_env,
    records,
    goal_images,
    goal_object_xyz,
    goal_objects_xyz,
    reset_objects_xyz,
    reset_objects_mask,
    goal_container_xyz,
    target_obj_id: int,
    num_objects: int,
):
    print(f'Rendering {args.num_goals} goal images from final trajectory states...')
    rng = np.random.default_rng(args.seed)
    for i in range(args.num_goals):
        trajectory = records[_record_index(i, len(records), rng, args.sample_order)]
        _apply_trajectory_goal_state(base_env, trajectory)
        sample_obj_id = int(trajectory.get('target_object_id', target_obj_id))

        goal_images[i] = _render_current_goal(args, base_env)

        obj_slice = _object_qpos_slice(base_env, sample_obj_id)
        goal_object_xyz[i] = np.asarray(
            base_env.data.qpos[obj_slice.start:obj_slice.start + 3],
            dtype=np.float32,
        )
        goal_objects_xyz[i] = _current_objects_xyz(base_env, num_objects)
        reset_objects_xyz[i] = goal_objects_xyz[i]
        reset_objects_mask[i] = 1.0
        goal_container_xyz[i] = _current_container_xyz(base_env, 0)

        if (i + 1) % 50 == 0:
            print(f'  rendered {i + 1}/{args.num_goals}')


def main():
    parser = argparse.ArgumentParser(description='Generate presampled eval goals for SCRL')
    parser.add_argument(
        '--source',
        type=str,
        choices=['env', 'sampled-states', 'trajectories', 'sampler'],
        default='env',
        help='Goal source: old env.reset behavior, sampled-state JSON, trajectory JSON, or in-process sampler.',
    )
    parser.add_argument('--input-json', type=str, default=None,
                        help='JSON file for --source sampled-states or --source trajectories')
    parser.add_argument('--goal-state-key', type=str, default='goal_state',
                        help='State key to render from sampled-state records (default: goal_state)')
    parser.add_argument(
        '--sample-order',
        type=str,
        choices=['sequential', 'random'],
        default='sequential',
        help='How to choose records when rendering fewer goals than records (default: sequential).',
    )
    parser.add_argument('--seed', type=int, default=0,
                        help='Random seed used when --sample-order random')
    parser.add_argument('--action', type=str, default='(align object0)',
                        help='Symbolic action for --source sampler, e.g. "(align object0)"')
    parser.add_argument('--problem-file', type=str, default=None,
                        help='PDDL problem file for --source sampler')
    parser.add_argument('--domain-file', type=str, default=None,
                        help='PDDL domain file for --source sampler')
    parser.add_argument(
        '--target-policy',
        type=str,
        choices=['fixed', 'random', 'highest-y'],
        default='fixed',
        help='Target policy for --source sampler when using auto targets.',
    )
    parser.add_argument('--num-goals', type=int, default=500,
                        help='Number of goal images to sample (default: 500)')
    parser.add_argument('--save-path', type=str, default='data/stretch_goals/eval_goals.pkl',
                        help='Where to save the goals pkl')
    parser.add_argument('--image-size', type=int, default=48,
                        help='Image width/height in pixels (default: 48)')
    parser.add_argument(
        '--goal-image-input-format',
        type=str,
        choices=['CHW', 'CWH', 'HWC'],
        default='CHW',
        help='Layout of env-provided goal images before conversion to saved CWH format (default: CHW).',
    )
    parser.add_argument('--camera-name', type=str, default='left_front_view',
                        help='Camera to render from')
    parser.add_argument('--scene-xml', type=str, default='simple_scene.xml',
                        help='MuJoCo scene XML under stretch_env/assets, or an absolute/relative XML path.')
    parser.add_argument(
        '--image-mode',
        type=str,
        choices=['rgb', 'depth', 'pointcloud'],
        default='rgb',
        help=(
            'Goal image type. Depth is normalized and repeated to 3 channels; '
            'pointcloud stores normalized camera-frame XYZ.'
        ),
    )
    parser.add_argument(
        '--observation-format',
        type=str,
        choices=[
            'state', 'image', 'pointcloud', 'object_pointcloud',
            'fused_object_pointcloud',
        ],
        default='image',
        help=(
            "Saved goal observation format. 'state' writes normalized "
            "state_desired_goal vectors. 'image' writes image_desired_goal. "
            "'pointcloud' writes real pointcloud_desired_goal arrays with "
            "shape (N, num_points, 6) or (N, num_points, 3). "
            "'object_pointcloud' writes object slots as shape "
            "(N, num_slots, points_per_slot, C). "
            "'fused_object_pointcloud' concatenates flattened RGB and object "
            "slots into fused_desired_goal."
        ),
    )
    parser.add_argument(
        '--pointcloud-num-points',
        type=int,
        default=None,
        help=(
            'Scene points or points per object slot. Defaults to 2048 for '
            'scene clouds and 128 for object-centric clouds.'
        ),
    )
    parser.add_argument(
        '--pointcloud-num-slots',
        type=int,
        default=None,
        help=(
            'Fixed slot cap including reserved container and gripper slots. '
            'Missing slots are zero padded.'
        ),
    )
    parser.add_argument(
        '--object-pointcloud-sampling',
        choices=['uniform', 'farthest'],
        default='farthest',
        help=(
            'Downsampling method for each object slot. Farthest-point sampling '
            'is the object-centric default; uniform preserves the old behavior.'
        ),
    )
    parser.add_argument(
        '--pointcloud-no-rgb',
        action='store_true',
        help='Save XYZ-only point clouds instead of XYZRGB when using pointcloud observations.',
    )
    parser.add_argument(
        '--pointcloud-source',
        type=str,
        choices=['camera', 'radar'],
        default='camera',
        help=(
            "Real point-cloud source when using pointcloud observations. "
            "'camera' back-projects camera depth; 'radar' ray-casts from "
            "a MuJoCo site such as left_front_radar."
        ),
    )
    parser.add_argument(
        '--radar-site',
        type=str,
        default='left_front_radar',
        help='MuJoCo site used when --pointcloud-source radar.',
    )
    parser.add_argument(
        '--radar-rows',
        type=int,
        default=128,
        help='Radar/LiDAR ray grid rows when --pointcloud-source radar.',
    )
    parser.add_argument(
        '--radar-cols',
        type=int,
        default=128,
        help='Radar/LiDAR ray grid columns when --pointcloud-source radar.',
    )
    parser.add_argument(
        '--radar-fovy',
        type=float,
        default=None,
        help='Radar vertical FOV in degrees. Defaults to the render camera FOV.',
    )
    parser.add_argument(
        '--radar-color-source',
        choices=['geom', 'renderer'],
        default='geom',
        help=(
            "RGB source for radar points: exact MuJoCo geometry color or the "
            "co-located rendered image."
        ),
    )
    parser.add_argument(
        '--depth-min',
        type=float,
        default=0.5,
        help='Near depth clipping value used when --image-mode depth.',
    )
    parser.add_argument(
        '--depth-max',
        type=float,
        default=3.0,
        help='Far depth clipping value used when --image-mode depth.',
    )
    parser.add_argument('--task-stage', type=str, default='pick_align',
                        help='StretchPickEnv task stage, e.g. pick_align or place_move_align')
    parser.add_argument(
        '--require-unaligned-place-reset',
        action='store_true',
        help=(
            'Reject sampled place contexts whose initial held object is already '
            'inside the evaluator alignment bounds. Intended for Place Stage 3.'
        ),
    )
    parser.add_argument(
        '--reset-object-z-policy',
        type=str,
        choices=['auto', 'goal', 'table', 'random-table-outside-container'],
        default='auto',
        help=(
            'How to save reset_object_xyz z values. auto keeps pick/grasp-style '
            'goals on the table at reset while preserving airborne object_xyz goals. '
            'random-table-outside-container samples reset x/y on the table outside container0.'
        ),
    )
    parser.add_argument(
        '--reset-object-table-z',
        type=float,
        default=0.76,
        help='Object center z used for reset_object_xyz when --reset-object-z-policy table/auto pick.',
    )
    parser.add_argument('--env-factory', type=str,
                        default='scripts.stretch_env_factory:make_stretch_pick_env_with_images',
                        help='module:factory to instantiate the env')
    parser.add_argument('--num-objects', type=int, default=0,
                        help='Number of objects to pass to the env factory. 0 means infer when possible.')
    parser.add_argument(
        '--mujoco-gl',
        type=str,
        choices=['auto', 'egl', 'osmesa', 'glfw'],
        default='auto',
        help='MuJoCo OpenGL backend. Default auto picks glfw with display, else egl.',
    )
    args = parser.parse_args()
    if args.pointcloud_num_points is None:
        args.pointcloud_num_points = (
            128 if args.observation_format in (
                'object_pointcloud', 'fused_object_pointcloud') else 2048
        )
    _configure_mujoco_gl(args.mujoco_gl)

    records = None
    inferred_num_objects = max(args.num_objects, 1)
    if args.source in ('sampled-states', 'trajectories'):
        data, records = _load_json_records(args.input_json, args.source)
        if args.source == 'sampled-states':
            inferred_num_objects = _infer_num_objects_from_json(data, inferred_num_objects)
        print(f'Loaded {len(records)} {args.source} record(s) from {args.input_json}')
        if inferred_num_objects != args.num_objects:
            print(f'Inferred num_objects={inferred_num_objects} from sampled states')
    elif args.source == 'sampler':
        data, records = _sample_records_with_sampler(args)
        inferred_num_objects = _infer_num_objects_from_json(data, inferred_num_objects)
        print(f'Sampled {len(records)} random eval state record(s) with action {args.action}')
        if inferred_num_objects != args.num_objects:
            print(f'Inferred num_objects={inferred_num_objects} from sampled eval states')

    if args.require_unaligned_place_reset:
        if records is None:
            raise ValueError(
                '--require-unaligned-place-reset requires sampled records.'
            )
        original_count = len(records)
        records = _filter_unaligned_place_resets(records)
        print(
            'Filtered already-aligned place resets: '
            f'{original_count} -> {len(records)} records'
        )
        if len(records) < args.num_goals:
            raise ValueError(
                f'Only {len(records)} unaligned place resets remain, but '
                f'--num-goals={args.num_goals}.'
            )

    if args.pointcloud_num_slots is None:
        args.pointcloud_num_slots = int(inferred_num_objects) + 2

    if (args.observation_format == 'state' and
            args.env_factory ==
            'scripts.stretch_env_factory:make_stretch_pick_env_with_images'):
        args.env_factory = (
            'scripts.stretch_env_factory:make_stretch_pick_env_with_states'
        )

    env = _make_env(
        args.env_factory,
        camera_name=args.camera_name,
        image_size=args.image_size,
        num_objects=inferred_num_objects,
        task_stage=args.task_stage,
        image_mode=args.image_mode,
        depth_min=args.depth_min,
        depth_max=args.depth_max,
        scene_xml=args.scene_xml,
    )

    base_env = getattr(env, 'unwrapped', env)
    target_obj_id = int(getattr(base_env, 'target_obj_id', 0))
    num_objects = int(getattr(base_env, 'num_objects', inferred_num_objects))

    if args.observation_format == 'state':
        probe = _render_current_goal(args, base_env)
        goal_observations = np.zeros((args.num_goals, probe.size), dtype=np.float32)
    elif args.observation_format == 'image':
        flat_size = 3 * args.image_size * args.image_size  # CWH
        goal_observations = np.zeros((args.num_goals, flat_size), dtype=np.float32)
    elif args.observation_format == 'pointcloud':
        channels = 3 if args.pointcloud_no_rgb else 6
        goal_observations = np.zeros(
            (args.num_goals, args.pointcloud_num_points, channels),
            dtype=np.float32,
        )
    elif args.observation_format == 'object_pointcloud':
        probe = _render_current_goal(args, base_env)
        goal_observations = np.zeros((args.num_goals, *probe.shape), dtype=np.float32)
    elif args.observation_format == 'fused_object_pointcloud':
        probe = _render_current_goal(args, base_env)
        goal_observations = np.zeros((args.num_goals, probe.size), dtype=np.float32)
    else:
        raise ValueError(f"Unsupported observation format: {args.observation_format}")
    goal_object_xyz = np.zeros((args.num_goals, 3), dtype=np.float32)
    goal_container_xyz = np.zeros((args.num_goals, 3), dtype=np.float32)
    goal_objects_xyz = np.zeros((args.num_goals, num_objects, 3), dtype=np.float32)
    reset_objects_xyz = np.zeros((args.num_goals, num_objects, 3), dtype=np.float32)
    reset_objects_mask = np.ones((args.num_goals, num_objects), dtype=np.float32)

    if args.source == 'env':
        _collect_goals_from_env(
            args, env, base_env, goal_observations, goal_object_xyz, goal_objects_xyz,
            reset_objects_xyz, reset_objects_mask, goal_container_xyz, target_obj_id, num_objects
        )
    elif args.source == 'sampled-states':
        _collect_goals_from_sampled_states(
            args, base_env, records, goal_observations, goal_object_xyz, goal_objects_xyz,
            reset_objects_xyz, reset_objects_mask, goal_container_xyz, target_obj_id, num_objects
        )
    elif args.source == 'trajectories':
        _collect_goals_from_trajectories(
            args, base_env, records, goal_observations, goal_object_xyz, goal_objects_xyz,
            reset_objects_xyz, reset_objects_mask, goal_container_xyz, target_obj_id, num_objects
        )
    elif args.source == 'sampler':
        _collect_goals_from_sampled_states(
            args, base_env, records, goal_observations, goal_object_xyz, goal_objects_xyz,
            reset_objects_xyz, reset_objects_mask, goal_container_xyz, target_obj_id, num_objects
        )
    else:
        raise ValueError(f'Unsupported source: {args.source}')

    reset_object_xyz = _reset_object_xyz_from_goal(args, goal_object_xyz, goal_container_xyz)

    if args.observation_format == 'state':
        goal_key = 'state_desired_goal'
    elif args.observation_format == 'image':
        goal_key = 'image_desired_goal'
    elif args.observation_format == 'fused_object_pointcloud':
        goal_key = 'fused_desired_goal'
    else:
        goal_key = 'pointcloud_desired_goal'

    goals_dict = {
        goal_key: goal_observations,
        'object_xyz': goal_object_xyz,      # (N, 3) float32 goal object world coordinates
        'reset_object_xyz': reset_object_xyz, # (N, 3) float32 reset object world coordinates
        'objects_xyz': goal_objects_xyz,    # (N, num_objects, 3) all goal object world coordinates
        'reset_objects_xyz': reset_objects_xyz, # (N, num_objects, 3) all reset object world coordinates
        'reset_objects_mask': reset_objects_mask, # (N, num_objects) 1=force reset pose, 0=randomize
        'container_xyz': goal_container_xyz, # (N, 3) float32 world coordinates
        'observation_format': args.observation_format,
    }

    # Save
    save_path = args.save_path
    os.makedirs(os.path.dirname(os.path.abspath(save_path)), exist_ok=True)
    with open(save_path, 'wb') as f:
        pickle.dump(goals_dict, f)

    print(f'\nSaved {args.num_goals} goals to: {save_path}')
    print(f'  {goal_key} shape: {goal_observations.shape}')
    print(f'  object_xyz shape: {goal_object_xyz.shape}')
    print(f'  reset_object_xyz shape: {reset_object_xyz.shape}')
    print(f'  objects_xyz shape: {goal_objects_xyz.shape}')
    print(f'  reset_objects_xyz shape: {reset_objects_xyz.shape}')
    print(f'  reset_objects_mask shape: {reset_objects_mask.shape}')
    print(f'  reset_object_z_policy: {args.reset_object_z_policy}')
    print(f'  container_xyz shape: {goal_container_xyz.shape}')
    print(f'  dtype: {goal_observations.dtype}')


if __name__ == '__main__':
    main()
