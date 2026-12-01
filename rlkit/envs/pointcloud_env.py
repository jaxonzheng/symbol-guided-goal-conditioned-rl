import gym
import numpy as np
from gym.spaces import Box, Dict

from pddl_scripts.trajectory_json_to_pkl import (
    cast_radar_pointcloud_array,
    depth_rgb_to_pointcloud_array,
    object_centric_pointcloud_array,
)


def _unwrap_mujoco_env(env):
    current = env
    seen = set()
    while hasattr(current, 'env') and id(current) not in seen:
        seen.add(id(current))
        if hasattr(current, 'model') and hasattr(current, 'data'):
            return current
        current = current.env
    return getattr(current, 'unwrapped', current)


class InsertPointCloudEnv(gym.Wrapper):
    """Add a fixed-size point cloud to observation dicts.

    This mirrors InsertImageEnv, but the observation is a real point cloud with
    shape (num_points, 3) for XYZ or (num_points, 6) for XYZRGB.
    """

    def __init__(
            self,
            wrapped_env,
            pointcloud_key='pointcloud_observation',
            num_points=2048,
            point_dim=3,
            pointcloud_source='radar',
            camera_name='left_front_view',
            depth_min=0.2,
            depth_max=2.0,
            radar_site='left_front_radar',
            radar_rows=128,
            radar_cols=128,
            radar_fovy=45.0,
            object_centric=False,
            num_slots=None,
            points_per_slot=None,
            object_pointcloud_sampling='farthest',
            radar_color_source='geom',
    ):
        super().__init__(wrapped_env)
        self.pointcloud_key = pointcloud_key
        self.num_points = int(num_points)
        self.point_dim = int(point_dim)
        self.pointcloud_source = pointcloud_source
        self.camera_name = camera_name
        self.depth_min = float(depth_min)
        self.depth_max = float(depth_max)
        self.radar_site = radar_site
        self.radar_rows = int(radar_rows)
        self.radar_cols = int(radar_cols)
        self.radar_fovy = float(radar_fovy)
        self.object_centric = bool(object_centric)
        self.points_per_slot = int(points_per_slot or num_points)
        self.object_pointcloud_sampling = object_pointcloud_sampling
        self.radar_color_source = radar_color_source

        base_env = _unwrap_mujoco_env(self.env)
        if num_slots is None:
            # Keep semantic indices stable even when a scene omits container0:
            # object slots, then one reserved container slot, then gripper.
            inferred_slots = int(getattr(base_env, 'num_objects', 1)) + 2
            self.num_slots = inferred_slots
        else:
            self.num_slots = int(num_slots)

        spaces = self.env.observation_space.spaces.copy()
        pointcloud_shape = (
            (self.num_slots, self.points_per_slot, self.point_dim)
            if self.object_centric else
            (self.num_points, self.point_dim)
        )
        spaces[pointcloud_key] = Box(
            low=-np.inf,
            high=np.inf,
            shape=pointcloud_shape,
            dtype=np.float32,
        )
        self.observation_space = Dict(spaces)
        self.action_space = self.env.action_space

    def step(self, action):
        obs, reward, done, info = self.env.step(action)
        self._update_obs(obs)
        return obs, reward, done, info

    def reset(self):
        obs = self.env.reset()
        self._update_obs(obs)
        return obs

    def get_observation(self):
        obs = self.env.get_observation()
        self._update_obs(obs)
        return obs

    def _update_obs(self, obs):
        obs[self.pointcloud_key] = self._render_pointcloud()

    @staticmethod
    def _has_body_or_site(base_env, name):
        import mujoco

        return (
            mujoco.mj_name2id(base_env.model, mujoco.mjtObj.mjOBJ_BODY, name) >= 0
            or mujoco.mj_name2id(base_env.model, mujoco.mjtObj.mjOBJ_SITE, name) >= 0
        )

    def _render_pointcloud(self):
        base_env = _unwrap_mujoco_env(self.env)
        include_rgb = self.point_dim >= 6
        if self.object_centric:
            pointcloud = object_centric_pointcloud_array(
                base_env,
                depth_min=self.depth_min,
                depth_max=self.depth_max,
                points_per_slot=self.points_per_slot,
                include_rgb=include_rgb,
                pointcloud_source=self.pointcloud_source,
                radar_site=self.radar_site,
                radar_rows=self.radar_rows,
                radar_cols=self.radar_cols,
                radar_fovy=self.radar_fovy,
                sampling_method=self.object_pointcloud_sampling,
                radar_color_source=self.radar_color_source,
                num_slots=self.num_slots,
            ).astype(np.float32)
            if pointcloud.shape[0] != self.num_slots:
                fixed = np.zeros(
                    (self.num_slots, self.points_per_slot, self.point_dim),
                    dtype=np.float32,
                )
                count = min(self.num_slots, pointcloud.shape[0])
                fixed[:count] = pointcloud[:count, :, :self.point_dim]
                return fixed
            return pointcloud[:, :, :self.point_dim]

        if self.pointcloud_source == 'radar':
            return cast_radar_pointcloud_array(
                base_env,
                site_name=self.radar_site,
                fovy_degrees=self.radar_fovy,
                ray_rows=self.radar_rows,
                ray_cols=self.radar_cols,
                depth_min=self.depth_min,
                depth_max=self.depth_max,
                num_points=self.num_points,
                include_rgb=include_rgb,
                color_source=self.radar_color_source,
            ).astype(np.float32)

        if self.pointcloud_source == 'camera':
            if base_env.mujoco_renderer is None:
                _ = base_env.render()
            rgb = base_env.mujoco_renderer.render('rgb_array')
            depth = base_env.mujoco_renderer.render('depth_array')
            return depth_rgb_to_pointcloud_array(
                base_env,
                depth=depth,
                rgb=rgb,
                depth_min=self.depth_min,
                depth_max=self.depth_max,
                num_points=self.num_points,
                include_rgb=include_rgb,
            ).astype(np.float32)

        raise ValueError(f"Unsupported pointcloud_source={self.pointcloud_source!r}")


class InsertFusedObservationEnv(gym.Wrapper):
    """Flatten RGB and object-point-cloud observations into one RLKit key."""

    def __init__(
            self,
            wrapped_env,
            image_key='image_observation',
            pointcloud_key='pointcloud_observation',
            fused_key='fused_observation',
    ):
        super().__init__(wrapped_env)
        self.image_key = image_key
        self.pointcloud_key = pointcloud_key
        self.fused_key = fused_key
        spaces = self.env.observation_space.spaces.copy()
        image_size = int(np.prod(spaces[image_key].shape))
        pointcloud_size = int(np.prod(spaces[pointcloud_key].shape))
        spaces[fused_key] = Box(
            low=-np.inf,
            high=np.inf,
            shape=(image_size + pointcloud_size,),
            dtype=np.float32,
        )
        self.observation_space = Dict(spaces)
        self.action_space = self.env.action_space

    def step(self, action):
        obs, reward, done, info = self.env.step(action)
        self._update_obs(obs)
        return obs, reward, done, info

    def reset(self):
        obs = self.env.reset()
        self._update_obs(obs)
        return obs

    def get_observation(self):
        obs = self.env.get_observation()
        self._update_obs(obs)
        return obs

    def _update_obs(self, obs):
        image = np.asarray(obs[self.image_key], dtype=np.float32).reshape(-1)
        pointcloud = np.asarray(
            obs[self.pointcloud_key], dtype=np.float32).reshape(-1)
        obs[self.fused_key] = np.concatenate([image, pointcloud]).astype(
            np.float32, copy=False)
