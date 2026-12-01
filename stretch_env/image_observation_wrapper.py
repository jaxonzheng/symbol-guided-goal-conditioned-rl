"""
Image Observation Wrapper for Stretch Pick Environment

This wrapper converts state-based observations to image-based observations
required by Stabilizing Contrastive Reinforcement Learning training code.

Original format: Box(shape=(290,), dtype=float32) - concatenated [state, goal]
Wrapped format: Dict with keys:
    - 'image_observation': (3, 48, 48) uint8 - current state rendered as RGB image
    - 'image_desired_goal': (3, 48, 48) uint8 - goal state rendered as RGB image
"""

import numpy as np
import gymnasium as gym
from gymnasium import spaces
from pddl_modules.pddl_predicates import ALIGNMENT_FRONT_MARGIN, ALIGNMENT_Z_OFFSET


class ImageObservationWrapper(gym.ObservationWrapper):
    """
    Wrapper that converts state vector observations to image-based observations.
    
    The base environment returns concatenated [current_state, goal_state] as a flat vector.
    This wrapper:
    1. Renders the current state as an RGB image
    2. Renders the goal state as an RGB image (by temporarily setting qpos to goal_qpos)
    3. Returns a dictionary with both images in CWH format (channels first)
    
    Args:
        env: Base StretchPickEnv environment
        image_width: Width of rendered images (default: 48)
        image_height: Height of rendered images (default: 48)
        camera_name: Name of camera to render from (default: 'head_camera')
    """
    
    def __init__(
        self,
        env,
        image_width=48,
        image_height=48,
        camera_name='head_camera',
        image_mode='rgb',
        depth_min=0.5,
        depth_max=3.0,
    ):
        super().__init__(env)
        
        self.image_width = image_width
        self.image_height = image_height
        self.camera_name = camera_name
        self.image_mode = image_mode
        self.depth_min = float(depth_min)
        self.depth_max = float(depth_max)
        if self.depth_max <= self.depth_min:
            raise ValueError(
                f"depth_max must be greater than depth_min, got "
                f"depth_min={self.depth_min}, depth_max={self.depth_max}"
            )
        if self.image_mode not in ('rgb', 'depth', 'pointcloud'):
            raise ValueError(
                f"Unsupported image_mode={self.image_mode!r}; "
                "expected 'rgb', 'depth', or 'pointcloud'"
            )
        
        # Set camera on base environment BEFORE renderer initialization
        # The renderer picks up the camera during first render() call
        self.env.camera_name = camera_name
        self.env.camera_id = None  # Use name, not ID
        
        # Close any existing renderer to force reinitialization with new camera
        if hasattr(self.env, 'mujoco_renderer') and self.env.mujoco_renderer is not None:
            self.env.mujoco_renderer.close()
            self.env.mujoco_renderer = None
        
        # Define new observation space - dict with two image keys
        self.observation_space = spaces.Dict({
            'image_observation': spaces.Box(
                low=0, high=255,
                shape=(3, image_height, image_width),  # CWH format (channels first)
                dtype=np.uint8
            ),
            'image_desired_goal': spaces.Box(
                low=0, high=255,
                shape=(3, image_height, image_width),  # CWH format (channels first)
                dtype=np.uint8
            ),
        })
        
        print(
            f"[ImageObservationWrapper] Initialized with image size {image_width}x{image_height}, "
            f"camera '{camera_name}', image_mode='{self.image_mode}'"
        )
        print(f"[ImageObservationWrapper] New observation space: {self.observation_space}")

    def _resize_hwc(self, image):
        if image.shape[:2] == (self.image_height, self.image_width):
            return image

        from PIL import Image as PILImage
        pil_img = PILImage.fromarray(image)
        pil_img = pil_img.resize((self.image_width, self.image_height), PILImage.BILINEAR)
        return np.array(pil_img)

    def _depth_to_uint8_hwc(self, depth):
        depth = np.asarray(depth, dtype=np.float32)
        finite = np.isfinite(depth)
        if not np.any(finite):
            depth = np.zeros_like(depth, dtype=np.float32)
        else:
            near_value = self.depth_min
            far_value = self.depth_max
            depth = np.where(finite, depth, far_value)
            depth = np.clip(depth, near_value, far_value)
            # Brighter means closer. Repeat to 3 channels so the existing CNN is unchanged.
            depth = 1.0 - (depth - near_value) / max(far_value - near_value, 1e-6)

        depth_u8 = np.clip(depth * 255.0, 0.0, 255.0).astype(np.uint8)
        if depth_u8.shape[:2] != (self.image_height, self.image_width):
            from PIL import Image as PILImage
            depth_u8 = np.asarray(
                PILImage.fromarray(depth_u8).resize(
                    (self.image_width, self.image_height),
                    PILImage.NEAREST,
                )
            )
        return np.repeat(depth_u8[:, :, None], 3, axis=2)

    def _camera_fovy_degrees(self):
        import mujoco

        camera_id = mujoco.mj_name2id(
            self.env.model,
            mujoco.mjtObj.mjOBJ_CAMERA,
            self.camera_name,
        )
        if camera_id >= 0:
            fovy = float(self.env.model.cam_fovy[camera_id])
            if fovy > 0.0:
                return fovy
        return 45.0

    def _pointcloud_to_uint8_hwc(self, depth):
        depth = np.asarray(depth, dtype=np.float32)
        finite = np.isfinite(depth)
        depth = np.where(finite, depth, self.depth_max)
        depth = np.clip(depth, self.depth_min, self.depth_max)

        height, width = depth.shape[:2]
        fovy = np.deg2rad(self._camera_fovy_degrees())
        fy = 0.5 * height / max(np.tan(fovy / 2.0), 1e-6)
        fx = fy
        cx = (width - 1) / 2.0
        cy = (height - 1) / 2.0

        u, v = np.meshgrid(np.arange(width, dtype=np.float32), np.arange(height, dtype=np.float32))
        x = (u - cx) * depth / fx
        y = (v - cy) * depth / fy
        z = depth

        max_x = max(self.depth_max * np.tan(fovy / 2.0) * (width / max(height, 1)), 1e-6)
        max_y = max(self.depth_max * np.tan(fovy / 2.0), 1e-6)
        x_u8 = np.clip((x / max_x + 1.0) * 127.5, 0.0, 255.0).astype(np.uint8)
        y_u8 = np.clip((y / max_y + 1.0) * 127.5, 0.0, 255.0).astype(np.uint8)
        # Brighter means closer, matching the depth image convention.
        z_u8 = np.clip(
            (1.0 - (z - self.depth_min) / max(self.depth_max - self.depth_min, 1e-6)) * 255.0,
            0.0,
            255.0,
        ).astype(np.uint8)

        image = np.stack([x_u8, y_u8, z_u8], axis=-1)
        if image.shape[:2] != (self.image_height, self.image_width):
            from PIL import Image as PILImage
            image = np.asarray(
                PILImage.fromarray(image).resize(
                    (self.image_width, self.image_height),
                    PILImage.NEAREST,
                )
            )
        return image

    def _render_uint8_hwc(self):
        if self.image_mode == 'depth':
            depth = self.env.mujoco_renderer.render('depth_array')
            return self._depth_to_uint8_hwc(depth)
        if self.image_mode == 'pointcloud':
            depth = self.env.mujoco_renderer.render('depth_array')
            return self._pointcloud_to_uint8_hwc(depth)

        image = self.env.mujoco_renderer.render('rgb_array')
        image = self._resize_hwc(np.asarray(image))
        if image.dtype != np.uint8:
            image = np.clip(image, 0, 255).astype(np.uint8)
        return image

    def render_observation_image_hwc(self, width=None, height=None):
        """Render the current observation image as HWC uint8 for RLKit EnvRenderer."""
        old_width, old_height = self.image_width, self.image_height
        if width is not None:
            self.image_width = int(width)
        if height is not None:
            self.image_height = int(height)
        try:
            return self._render_current_state_hwc()
        finally:
            self.image_width, self.image_height = old_width, old_height
    
    def observation(self, obs):
        """
        Convert state vector observation to image-based observation dictionary.
        
        Args:
            obs: Unused - we render directly from environment state
        
        Returns:
            dict with keys 'image_observation' and 'image_desired_goal'
        """
        # Render current state
        current_image = self._render_current_state()
        
        # Render goal state
        goal_image = self._render_goal_state()
        
        return {
            'image_observation': current_image,
            'image_desired_goal': goal_image
        }
    
    def _render_current_state_hwc(self):
        """
        Render the current state as an RGB/depth image in HWC uint8 format.
        
        Returns:
            np.ndarray: image in HWC format (H, W, 3), dtype uint8
        """
        # Initialize renderer if needed by calling render() once
        # The renderer will be initialized with the camera set in __init__
        if self.env.mujoco_renderer is None:
            _ = self.env.render()  # This initializes the renderer with the camera
        
        # Save current mocap position to restore after rendering
        import mujoco
        mocap_id = int(self.env.model.body_mocapid[
            mujoco.mj_name2id(self.env.model, mujoco.mjtObj.mjOBJ_BODY, "target0")
        ])
        mocap_pos_saved = self.env.data.mocap_pos[mocap_id].copy()
        
        # Update mocap position to be above current object position
        # This ensures the red dot visualization is always correct
        # Get current object position from qpos (IDX_OBJ_X = 21 for object0)
        obj_x_current = self.env.data.qpos[21]  # IDX_OBJ_X
        obj_y_current = self.env.data.qpos[22]  # IDX_OBJ_Y
        obj_z_current = self.env.data.qpos[23]  # IDX_OBJ_Z
        
        # Position mocap at the same target used by goal IK.
        APPROACH_OFFSET_Y = ALIGNMENT_FRONT_MARGIN / 2.0
        target_x = obj_x_current
        target_y = obj_y_current + APPROACH_OFFSET_Y
        target_z = obj_z_current + ALIGNMENT_Z_OFFSET
        
        self.env.data.mocap_pos[mocap_id] = np.array([target_x, target_y, target_z])
        
        # Update simulation state to reflect mocap position change
        # Use the same complete update chain that works for goal state
        mujoco.mj_kinematics(self.env.model, self.env.data)
        mujoco.mj_comPos(self.env.model, self.env.data)
        mujoco.mj_camlight(self.env.model, self.env.data)
        mujoco.mj_tendon(self.env.model, self.env.data)
        mujoco.mj_transmission(self.env.model, self.env.data)
        
        image = self._render_uint8_hwc()

        # Restore original mocap position
        self.env.data.mocap_pos[mocap_id] = mocap_pos_saved
        
        # Restore simulation state
        mujoco.mj_kinematics(self.env.model, self.env.data)
        mujoco.mj_comPos(self.env.model, self.env.data)
        mujoco.mj_camlight(self.env.model, self.env.data)
        mujoco.mj_tendon(self.env.model, self.env.data)
        mujoco.mj_transmission(self.env.model, self.env.data)
        
        return image

    def _render_current_state(self):
        """
        Render the current state as an RGB/depth image.
        
        Returns:
            np.ndarray: image in CWH format (3, H, W), dtype uint8
        """
        image = self._render_current_state_hwc()

        # image is (H, W, 3) in HWC format
        # Convert to CWH format (channels first) as required by training code
        image_cwh = np.transpose(image, (2, 0, 1))  # (H, W, 3) -> (3, H, W)
        
        # Ensure uint8 dtype
        if image_cwh.dtype != np.uint8:
            image_cwh = image_cwh.astype(np.uint8)

        return image_cwh
    
    def _render_goal_state(self):
        """
        Render the goal state as an RGB image.
        
        This temporarily sets the environment to the goal state, renders it,
        then restores the original state.
        
        Returns:
            np.ndarray: RGB image in CWH format (3, H, W), dtype uint8
        """
        # Check if goal qpos is stored
        if not hasattr(self.env, '_goal_qpos') or self.env._goal_qpos is None:
            raise RuntimeError(
                "Goal qpos not found in environment. "
                "Make sure the environment stores _goal_qpos during goal generation."
            )
        
        # Initialize renderer if needed
        if self.env.mujoco_renderer is None:
            _ = self.env.render()  # This initializes the renderer
        
        # Save current state (including mocap)
        qpos_current = self.env.data.qpos.copy()
        qvel_current = self.env.data.qvel.copy()
        mocap_pos_current = self.env.data.mocap_pos.copy()
        
        # Set to goal state
        self.env.data.qpos[:] = self.env._goal_qpos
        self.env.data.qvel[:] = self.env._goal_qvel if hasattr(self.env, '_goal_qvel') else 0.0
        
        # Set mocap position based on object position in goal state
        # This ensures red dot is always above the object
        import mujoco
        mocap_id = int(self.env.model.body_mocapid[
            mujoco.mj_name2id(self.env.model, mujoco.mjtObj.mjOBJ_BODY, "target0")
        ])
        
        # Get object position from goal qpos (IDX_OBJ_X = 21 for object0)
        # Object position is stored at indices 21, 22, 23 (x, y, z)
        obj_x_goal = self.env._goal_qpos[21]  # IDX_OBJ_X
        obj_y_goal = self.env._goal_qpos[22]  # IDX_OBJ_Y
        obj_z_goal = self.env._goal_qpos[23]  # IDX_OBJ_Z
        
        # Position mocap at target position, matching IK goal computation.
        APPROACH_OFFSET_Y = ALIGNMENT_FRONT_MARGIN / 2.0
        target_x = obj_x_goal
        target_y = obj_y_goal + APPROACH_OFFSET_Y
        target_z = obj_z_goal + ALIGNMENT_Z_OFFSET
        
        self.env.data.mocap_pos[mocap_id] = np.array([target_x, target_y, target_z])
        
        # Need to properly update the simulation state for rendering
        # mj_kinematics: compute positions based on qpos
        # mj_comPos: compute center of mass positions
        # mj_camlight: update camera and light positions
        # mj_tendon: update tendon lengths
        # mj_transmission: compute actuator transmission
        import mujoco
        mujoco.mj_kinematics(self.env.model, self.env.data)
        mujoco.mj_comPos(self.env.model, self.env.data)
        mujoco.mj_camlight(self.env.model, self.env.data)
        mujoco.mj_tendon(self.env.model, self.env.data)
        mujoco.mj_transmission(self.env.model, self.env.data)
        
        goal_image = self._render_uint8_hwc()
        
        # Restore original state (including mocap)
        self.env.data.qpos[:] = qpos_current
        self.env.data.qvel[:] = qvel_current
        self.env.data.mocap_pos[:] = mocap_pos_current
        
        # Properly restore all simulation state components
        mujoco.mj_kinematics(self.env.model, self.env.data)
        mujoco.mj_comPos(self.env.model, self.env.data)
        mujoco.mj_camlight(self.env.model, self.env.data)
        mujoco.mj_tendon(self.env.model, self.env.data)
        mujoco.mj_transmission(self.env.model, self.env.data)
        
        # Convert to CWH format
        goal_image_cwh = np.transpose(goal_image, (2, 0, 1))  # (H, W, 3) -> (3, H, W)
        
        # Ensure uint8 dtype
        if goal_image_cwh.dtype != np.uint8:
            goal_image_cwh = goal_image_cwh.astype(np.uint8)
        
        return goal_image_cwh
    
    def reset(self, **kwargs):
        """Reset environment and return image-based observation."""
        obs, info = self.env.reset(**kwargs)
        
        # Convert to image observation
        obs_dict = self.observation(obs)
        
        print(f"[ImageObservationWrapper] Reset - image_observation shape: {obs_dict['image_observation'].shape}")
        print(f"[ImageObservationWrapper] Reset - image_desired_goal shape: {obs_dict['image_desired_goal'].shape}")
        
        return obs_dict, info
    
    def step(self, action):
        """Step environment and return image-based observation."""
        obs, reward, terminated, truncated, info = self.env.step(action)
        
        # Convert to image observation
        obs_dict = self.observation(obs)
        
        return obs_dict, reward, terminated, truncated, info


def make_image_observation_env(env, **wrapper_kwargs):
    """
    Convenience function to wrap an environment with ImageObservationWrapper.
    
    Args:
        env: Base environment (StretchPickEnv)
        **wrapper_kwargs: Additional arguments for ImageObservationWrapper
            - image_width: Width of rendered images (default: 48)
            - image_height: Height of rendered images (default: 48)
            - camera_name: Name of camera to render from (default: 'head_camera')
    
    Returns:
        Wrapped environment with image observations
    
    Example:
        >>> from stretch_env.stretch_pick_env import StretchPickEnv
        >>> from stretch_env.image_observation_wrapper import make_image_observation_env
        >>> 
        >>> base_env = StretchPickEnv(
        ...     xml_path='path/to/scene.xml',
        ...     num_objects=5,
        ...     render_mode='rgb_array'
        ... )
        >>> env = make_image_observation_env(base_env, image_width=48, image_height=48)
    """
    return ImageObservationWrapper(env, **wrapper_kwargs)
