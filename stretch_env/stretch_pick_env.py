import numpy as np
from gymnasium import utils
from gymnasium.spaces import Box
from .mujoco_env import MujocoEnv
import mujoco
import copy
from pathlib import Path
from .ik.mink_ik import MinkIK
from pddl_modules.pddl_problem import load_problem_goal_literals
from pddl_modules.pddl_predicates import (
    ALIGNMENT_FRONT_MARGIN,
    ALIGNMENT_Z_OFFSET,
)
from pddl_modules.pddl_predicates_success_conditions import (
    alignment_success_details,
    relaxed_alignment_success_details,
)



#----------------------
# Base joint: qpos[0] = [x] (only x-axis slide joint)
IDX_BASE_X      = 0  # base_x (slide joint) - ONLY degree of freedom for base

# Robot joints (shifted down by 6 from freejoint version)
IDX_RIGHT_WHEEL = 1
IDX_LEFT_WHEEL  = 2
IDX_LIFT        = 3                 # joint_lift
IDX_ARM_L3      = 4                 # joint_arm_l3 (telescope segment)
IDX_ARM_L2      = 5                 # joint_arm_l2 (telescope segment)
IDX_ARM_L1      = 6                 # joint_arm_l1 (telescope segment)
IDX_ARM_L0      = 7                 # joint_arm_l0 (telescope segment)
IDX_WRIST_YAW   = 8                 # joint_wrist_yaw
IDX_WRIST_PITCH = 9                 # joint_wrist_pitch
IDX_WRIST_ROLL  = 10                # joint_wrist_roll
IDX_GRIPPER     = 11                # joint_gripper_slide
IDX_GRIPPER_LEFT = 12               # joint_gripper_finger_left_open
IDX_RUBBER_LEFT_X = 13
IDX_RUBBER_LEFT_Y = 14
IDX_GRIPPER_RIGHT = 15              # joint_gripper_finger_right_open
IDX_RUBBER_RIGHT_X = 16
IDX_RUBBER_RIGHT_Y = 17
IDX_HEAD_PAN    = 18
IDX_HEAD_TILT   = 19
IDX_HEAD_NAV    = 20

# Object freejoint: qpos[21:28] (shifted down by 6 from original 27)
IDX_OBJ_X       = 21                # object0:joint x
IDX_OBJ_Y       = 22                # object0:joint y
IDX_OBJ_Z       = 23                # object0:joint z
IDX_OBJ_QW      = 24
IDX_OBJ_QX      = 25
IDX_OBJ_QY      = 26
IDX_OBJ_QZ      = 27  
#----------------------

class StretchPickEnv(MujocoEnv, utils.EzPickle):
    metadata = {
        "render_modes": [
            "human",
            "rgb_array",
            "depth_array",
        ],
        "render_fps": 10,
    }

    MAX_OBJECTS = 20
    OBJ_FEATS = 7   # x, y, z, qw, qx, qy, qz
    ROBOT_FEATS = 5  # base_x, lift, arm_ext, gripper, is_grasped (removed wrist_yaw, wrist_pitch, wrist_roll)
    VALID_TASK_STAGES = {
        "pick_align",
        "pick_grasp",
        "place_move_align",
        "place_release",
        "place_sequence",
        "sequence_pick_place",
    }

    CONTAINER_INNER_HALF_X = 0.15
    CONTAINER_INNER_HALF_Y = 0.11
    CONTAINER_WALL_HALF_THICKNESS = 0.006
    CONTAINER_OBJECT_WALL_CLEARANCE = 0.02
    TABLE_OBJECT_X_HALF = 0.24
    TABLE_OBJECT_Y_HALF = 0.07
    TABLE_OBJECT_Z = 0.76
    RESET_OBJECT_MIN_XY_DISTANCE = 0.08
    MOVE_ALIGN_HELD_Z = 0.90
    MOVE_ALIGN_HELD_Z_TOLERANCE = 0.08
    PLACE_RELEASE_OBJECT_Z = 0.778
    PLACE_RELEASE_OBJECT_Z_TOLERANCE = 0.08
    PLACE_RELEASE_GRIPPER_OPEN_QPOS_THRESHOLD = 0.025
    TABLE_SUPPORT_Z_TOLERANCE = 0.005
    PICK_GRASP_HEIGHT_THRESHOLD = 0.85
    GRIPPER_CLOSED_QPOS_THRESHOLD = 0.02
    PICK_GRASP_ATTACH_XY_TOLERANCE = 0.06
    PICK_GRASP_ATTACH_Z_TOLERANCE = 0.12
    VALID_PICK_GRASP_ATTACH_MODES = {
        "contact_or_proximity",
        "contact",
        "proximity",
        "none",
    }

    def __init__(self, num_objects=None, objects=None, fixed_start_end=None, **kwargs):
        scene_xml = kwargs.pop("scene_xml", kwargs.pop("model_path", "simple_scene.xml"))
        task_stage = kwargs.pop("task_stage", "pick_align")
        curriculum_problem_file = kwargs.pop("curriculum_problem_file", None)
        target_obj_id = int(kwargs.pop("target_obj_id", 0))
        self.debug_step_logging = bool(kwargs.pop("debug_step_logging", True))
        self.terminate_on_curriculum_success = bool(
            kwargs.pop("terminate_on_curriculum_success", False)
        )
        task_stage_aliases = {
            "align": "pick_align",
            "pick_stage1": "pick_align",
            "pick_stage1_align": "pick_align",
            "pick": "pick_grasp",
            "pick_stage2": "pick_grasp",
            "pick_stage2_lift": "pick_grasp",
            "pick_lift": "pick_grasp",
            "move_align": "place_move_align",
            "place_stage1": "place_move_align",
            "place": "place_release",
            "place_stage2": "place_release",
            "place_release": "place_release",
            "place_stage3": "place_sequence",
            "place_sequence": "place_sequence",
            "sequence": "sequence_pick_place",
            "sequence_pick_place": "sequence_pick_place",
            "pick_place_sequence": "sequence_pick_place",
        }
        task_stage = task_stage_aliases.get(task_stage, task_stage)
        if task_stage not in self.VALID_TASK_STAGES:
            raise ValueError(
                f"Unsupported task_stage={task_stage!r}. "
                f"Expected one of {sorted(self.VALID_TASK_STAGES)}."
            )
        self.task_stage = task_stage
        self.scene_xml = scene_xml
        self.curriculum_problem_file = curriculum_problem_file
        self.curriculum_goal_literals = []
        if curriculum_problem_file:
            problem_path = Path(curriculum_problem_file).expanduser()
            if not problem_path.is_absolute():
                problem_path = Path.cwd() / problem_path
            self.curriculum_problem_file = str(problem_path.resolve())
            self.curriculum_goal_literals = load_problem_goal_literals(problem_path)
        self.force_pick_grasp_gripper = bool(kwargs.pop("force_pick_grasp_gripper", True))
        self.pick_grasp_reset_to_pregrasp = bool(kwargs.pop("pick_grasp_reset_to_pregrasp", True))
        self.force_place_move_align_gripper = bool(kwargs.pop("force_place_move_align_gripper", True))
        self.pick_grasp_attach_mode = kwargs.pop(
            "pick_grasp_attach_mode",
            "contact_or_proximity",
        )
        if self.pick_grasp_attach_mode not in self.VALID_PICK_GRASP_ATTACH_MODES:
            raise ValueError(
                f"Unsupported pick_grasp_attach_mode={self.pick_grasp_attach_mode!r}. "
                f"Expected one of {sorted(self.VALID_PICK_GRASP_ATTACH_MODES)}."
            )
        self.pick_grasp_attach_xy_tolerance = float(kwargs.pop(
            "pick_grasp_attach_xy_tolerance",
            self.PICK_GRASP_ATTACH_XY_TOLERANCE,
        ))
        self.pick_grasp_attach_z_tolerance = float(kwargs.pop(
            "pick_grasp_attach_z_tolerance",
            self.PICK_GRASP_ATTACH_Z_TOLERANCE,
        ))

        if objects is not None:
        #ex:[10, 15]
            self.objects = list(objects)
            self.num_objects = len(self.objects)
        else:
        # if no number, then use 1
            if num_objects is None:
                num_objects = 1
            self.num_objects = num_objects
            self.objects = list(range(num_objects))
        
        print(f"[StretchPickEnv] Initializing with num_objects={self.num_objects}, objects={self.objects}")
        
        assert 1 <= self.num_objects <= self.MAX_OBJECTS, \
            f"num_objects must be 1-{self.MAX_OBJECTS}"
        assert max(self.objects) < self.MAX_OBJECTS, \
            f"object id {max(self.objects)} exceeds MAX_OBJECTS={self.MAX_OBJECTS}"
       
        self._fixed_start_end = fixed_start_end
        self._goal = None  # Will be set on first reset
        self._next_reset_object_xyz = None
        self._next_reset_objects_xyz = None
        self._next_reset_objects_mask = None
        self._current_reset_objects_mask = None
        self._next_reset_container_xyz = None
        self._move_align_object_attached = False
        self._attached_obj_id = None
        self._pick_grasp_gripper_latched = False
        

        utils.EzPickle.__init__(
            self,
            num_objects=self.num_objects,
            scene_xml=self.scene_xml,
            task_stage=self.task_stage,
            curriculum_problem_file=self.curriculum_problem_file,
            target_obj_id=target_obj_id,
            debug_step_logging=self.debug_step_logging,
            terminate_on_curriculum_success=(
                self.terminate_on_curriculum_success
            ),
            force_pick_grasp_gripper=self.force_pick_grasp_gripper,
            pick_grasp_reset_to_pregrasp=self.pick_grasp_reset_to_pregrasp,
            force_place_move_align_gripper=self.force_place_move_align_gripper,
            pick_grasp_attach_mode=self.pick_grasp_attach_mode,
            pick_grasp_attach_xy_tolerance=self.pick_grasp_attach_xy_tolerance,
            pick_grasp_attach_z_tolerance=self.pick_grasp_attach_z_tolerance,
            **kwargs,
        )
        
        # Extract camera parameters before filtering
        camera_id = kwargs.get('camera_id', None)
        camera_name = kwargs.get('camera_name', None)
        
        # Remove camera parameters from kwargs to avoid conflicts
        kwargs_filtered = {k: v for k, v in kwargs.items() if k not in ['camera_id', 'camera_name']}

        # Define normalization bounds for observations
        # Robot: base_x, lift, arm_ext, gripper, is_grasped
        self._obs_robot_low = np.array([-1.5, 0.53, 0.0, -0.02, 0.0], dtype=np.float32)
        self._obs_robot_high = np.array([1.5, 1.1, 0.52, 0.04, 1.0], dtype=np.float32)
        
        # Objects: x, y, z, qw, qx, qy, qz (per object)
        # Table bounds: x=[-0.5, 0.5], y=[-0.95, -0.45], z=[0.72, 1.0]
        # Quaternions already in [-1, 1]
        self._obs_obj_low = np.array([-0.6, -1.0, 0.7, -1.0, -1.0, -1.0, -1.0], dtype=np.float32)
        self._obs_obj_high = np.array([0.6, -0.4, 1.1, 1.0, 1.0, 1.0, 1.0], dtype=np.float32)
        
        # Build full normalization bounds
        obs_dim = self.ROBOT_FEATS + self.MAX_OBJECTS * self.OBJ_FEATS
        self._obs_low = np.concatenate([
            self._obs_robot_low,
            np.tile(self._obs_obj_low, self.MAX_OBJECTS)
        ])
        self._obs_high = np.concatenate([
            self._obs_robot_high,
            np.tile(self._obs_obj_high, self.MAX_OBJECTS)
        ])
        
        # Observation space: normalized to [-1, 1]
        # Observation is [current_state, goal_state] concatenated
        observation_space = Box(
            low=-1.0, 
            high=1.0, 
            shape=(obs_dim * 2,), 
            dtype=np.float32
        )

        MujocoEnv.__init__(
            self, self.scene_xml, 50, observation_space=observation_space,
            camera_id=camera_id, camera_name=camera_name, **kwargs_filtered
        )
        
        # ---------------------------------------------------------------------------------------------------------------------
        print("========== ACTION SPACE DEBUG ==========")
        print("nu (number of actuators):", self.model.nu)
        print("Actuator names:")
        for i in range(self.model.nu):
            print(f"  {i}: {self.model.actuator(i).name}")
        print("\nCtrlrange:")
        print(self.model.actuator_ctrlrange)

        print("\nGym action_space:")
        print(self.action_space)
        print("========================================")

        #---------------------------------------------------------------------------------------------------------------------
        model = self.model                  # mujoco MjModel
        self.target_obj_id = target_obj_id
        if self.target_obj_id not in self.objects:
            raise ValueError(
                f"target_obj_id={self.target_obj_id} is not in objects={self.objects}."
            )
        self.object_geom_ids = {}
        for obj_id in range(self.MAX_OBJECTS):
            name = f"object{obj_id}"
            try:
                self.object_geom_ids[obj_id] = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, name)
                
            except Exception as e:
                print(f"Warning: Could not find geom names: {e}")
                self.object_geom_ids[obj_id] = None
                # self.finger_geom_ids = []

        self.finger_geom_ids = [
                    mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, "left_finger_geom"),
                    mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, "right_finger_geom"),
                ]
        # A finger consists of several collision meshes. The two named geoms
        # above cover only the proximal links and miss contacts on the distal
        # links and rubber tips, which are the intended grasping surfaces.
        self.left_finger_geom_ids = self._finger_collision_geom_ids("left")
        self.right_finger_geom_ids = self._finger_collision_geom_ids("right")

        self.ik = MinkIK(
            model=self.model,
            data=self.data,
            target_name="target0"
        )

        # self._lift_streak = 0            # (testing2)
        # self._lift_streak_required = 20   # K=20 = 1.0 sec consecutive steps to confirm lift (testing2)
        
        self._last_successful_ik_qpos = None

        # Print joint information, to check if the index is correct
        print("Number of joints:", model.njnt)
        for i in range(model.njnt):
            joint_name = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_JOINT, i)
            joint_adr = model.jnt_qposadr[i]
            print(f"Joint {i}: {joint_name}, qpos_addr: {joint_adr}")

        # in __init__
        self._ctrl_target = np.zeros(self.model.nu, dtype=np.float32)

        # per-actuator step sizes (delta per env step when action=1)
        # order matches actuators: base_pos, lift, arm, gripper  (all position actuators now)
        # Optimized for 75-step horizon: can traverse ~2x full range per episode
        self._delta_scale = np.array([
            0.017, # base_pos: 1.5cm/step (range [-0.4, 0.4] = 0.8m, ~53 steps full range)
            0.015, # lift position target increment (1.5cm/step, 38 steps for full range)
            0.015, # arm position target increment (1.5cm/step, 35 steps for full range)
            0.05,  # gripper (unchanged, 5cm/step)
        ], dtype=np.float32)[: self.model.nu]

        self.reset()
        #---------------------------------------------------------------------------------------------------------------

    def set_next_reset_object_pose(self, xyz):
        """
        Force object pose for the next reset only.
        Expected xyz in world coordinates; z defaults to table height if omitted.
        """
        arr = np.asarray(xyz, dtype=np.float64).reshape(-1)
        if arr.size < 2:
            raise ValueError(f"Expected object pose with at least x,y, got shape {arr.shape}")

        if arr.size < 3:
            arr = np.array([arr[0], arr[1], 0.76], dtype=np.float64)

        self._next_reset_object_xyz = arr[:3].copy()

    def set_next_reset_objects_pose(self, xyzs, mask=None):
        """
        Force all object poses for the next reset only.
        Expected shape is (num_objects, 3) in world coordinates.
        Optional mask shape is (num_objects,), where 1 forces the saved pose
        and 0 lets reset_model sample that object randomly.
        """
        arr = np.asarray(xyzs, dtype=np.float64)
        if arr.ndim != 2 or arr.shape[1] < 2:
            raise ValueError(
                f"Expected object poses with shape (num_objects, >=2), got {arr.shape}"
            )
        if arr.shape[0] < len(self.objects):
            raise ValueError(
                f"Expected at least {len(self.objects)} object poses, got {arr.shape[0]}"
            )
        if arr.shape[1] < 3:
            z = np.full((arr.shape[0], 1), 0.76, dtype=np.float64)
            arr = np.concatenate([arr[:, :2], z], axis=1)

        self._next_reset_objects_xyz = arr[:len(self.objects), :3].copy()
        if mask is None:
            self._next_reset_objects_mask = np.ones(len(self.objects), dtype=bool)
        else:
            mask_arr = np.asarray(mask).reshape(-1)
            if mask_arr.size < len(self.objects):
                raise ValueError(
                    f"Expected at least {len(self.objects)} mask values, got {mask_arr.size}"
                )
            self._next_reset_objects_mask = mask_arr[:len(self.objects)].astype(bool)

    def set_next_reset_container_pose(self, xyz):
        """
        Force container pose for the next reset only.
        This keeps place_move_align rollouts consistent with presampled goal images.
        """
        arr = np.asarray(xyz, dtype=np.float64).reshape(-1)
        if arr.size < 2:
            raise ValueError(f"Expected container pose with at least x,y, got shape {arr.shape}")

        if arr.size < 3:
            arr = np.array([arr[0], arr[1], 0.756], dtype=np.float64)

        self._next_reset_container_xyz = arr[:3].copy()

    def _get_obs_internal(self):
        """Get observation without goal concatenation (for internal use)."""
        qpos = self.data.qpos

        # Robot state (5 dims): base_x, lift, arm_ext, gripper, is_grasped
        # Removed wrist_yaw, wrist_pitch, wrist_roll since they're always 0
        base_x      = qpos[IDX_BASE_X]
        lift        = qpos[IDX_LIFT]
        arm_ext     = qpos[IDX_ARM_L0] + qpos[IDX_ARM_L1] + qpos[IDX_ARM_L2] + qpos[IDX_ARM_L3]
        gripper     = qpos[IDX_GRIPPER]
        is_grasped  = self._get_grasp_flag()

        robot_state = np.array([
            base_x,
            lift, 
            arm_ext,
            gripper, 
            is_grasped
        ])

        # Object states (MAX_OBJECTS * 7 dims)
        # Only fill in num_objects, rest are zeros
        objects_state = np.zeros(self.MAX_OBJECTS * self.OBJ_FEATS, dtype=np.float64)
        
        for obj_id in self.objects:
            obj_name = f"object{obj_id}"
            try:
                obj_pos = self.get_body_com(obj_name)  # (3,) get the object position
                
                # Get object quaternion from qpos
                # Assuming objects are added sequentially in XML
                obj_qpos_start = IDX_OBJ_X + obj_id * 7  # Each object freejoint has 7 qpos
                obj_qw = qpos[obj_qpos_start + 3]
                obj_qx = qpos[obj_qpos_start + 4]
                obj_qy = qpos[obj_qpos_start + 5]
                obj_qz = qpos[obj_qpos_start + 6]
                
                # Fill in object's features at its actual object ID slot: [x, y, z, qw, qx, qy, qz] (position-first)
                obj_idx = obj_id * self.OBJ_FEATS  # Use actual object ID as slot index
                objects_state[obj_idx:obj_idx + 7] = [
                    obj_pos[0], obj_pos[1], obj_pos[2],  # position first
                    obj_qw, obj_qx, obj_qy, obj_qz        # then quaternion
                ]
            except:
                # If object doesn't exist, leave as zeros
                pass

        return np.concatenate([robot_state, objects_state])

    def _normalize_obs(self, obs):
        """Normalize observation to [-1, 1] range."""
        # Normalize robot state (except is_grasped which stays as boolean 0/1)
        robot_obs = obs[:self.ROBOT_FEATS]
        robot_low = self._obs_robot_low
        robot_high = self._obs_robot_high
        robot_range = robot_high - robot_low
        robot_range = np.where(robot_range < 1e-8, 1.0, robot_range)
        
        # Normalize first 4 features (base_x, lift, arm_ext, gripper)
        robot_clipped = np.clip(robot_obs[:4], robot_low[:4], robot_high[:4])
        robot_normalized = (robot_clipped - robot_low[:4]) / robot_range[:4] # scale to [0, 1]
        robot_normalized = 2.0 * robot_normalized - 1.0 # scale to [-1, 1]
        
        # Keep is_grasped (5th feature, index 4) as-is (0 or 1)
        is_grasped = robot_obs[4]
        
        # Concatenate normalized robot features with unnormalized is_grasped
        robot_normalized = np.concatenate([robot_normalized, [is_grasped]])
        
        # Normalize object states (only for existing objects, leave others as 0)
        objects_normalized = np.zeros(self.MAX_OBJECTS * self.OBJ_FEATS, dtype=np.float32)
        
        for obj_id in self.objects:
            obj_start = self.ROBOT_FEATS + obj_id * self.OBJ_FEATS  # Use actual object ID as slot index
            obj_end = obj_start + self.OBJ_FEATS
            obj_obs = obs[obj_start:obj_end]
            
            # Check if object exists (position is non-zero)
            if np.any(obj_obs[:3] != 0):  # Check x, y, z
                obj_range = self._obs_obj_high - self._obs_obj_low
                obj_range = np.where(obj_range < 1e-8, 1.0, obj_range)
                
                obj_clipped = np.clip(obj_obs, self._obs_obj_low, self._obs_obj_high)
                obj_normalized = (obj_clipped - self._obs_obj_low) / obj_range
                obj_normalized = 2.0 * obj_normalized - 1.0
                
                objects_normalized[obj_id * self.OBJ_FEATS:(obj_id + 1) * self.OBJ_FEATS] = obj_normalized
        
        return np.concatenate([robot_normalized, objects_normalized]).astype(np.float32)

    def _get_obs(self):
        """Get full observation with goal (historical Single-Goal CRL pattern)."""
        obs = self._get_obs_internal()
        # Normalize both current observation and goal
        obs_norm = self._normalize_obs(obs)
        goal_norm = self._normalize_obs(self._goal)
        # Return [obs, goal] concatenated
        return np.concatenate([obs_norm, goal_norm]).astype(np.float32)

    def _freejoint_qpos_addr(self, joint_name: str):
        joint_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, joint_name)
        if joint_id < 0:
            return None
        return int(self.model.jnt_qposadr[joint_id])

    def _freejoint_qvel_addr(self, joint_name: str):
        joint_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, joint_name)
        if joint_id < 0:
            return None
        return int(self.model.jnt_dofadr[joint_id])

    def _sample_container_position(self):
        """Sample container0 on the table using the same bounds as the descriptor sampler."""
        container_half_x = self.CONTAINER_INNER_HALF_X + self.CONTAINER_WALL_HALF_THICKNESS
        container_half_y = self.CONTAINER_INNER_HALF_Y + self.CONTAINER_WALL_HALF_THICKNESS
        x_min = -0.4 + container_half_x
        x_max = 0.4 - container_half_x
        y_min = -0.70 + container_half_y
        y_max = -0.40 - container_half_y
        return np.array([
            self.np_random.uniform(x_min, x_max),
            self.np_random.uniform(y_min, y_max),
            0.756,
        ], dtype=np.float64)

    def _container_reset_position(self, forced_container_xyz):
        """Use a contextual container pose in every stage that supplies one."""
        if forced_container_xyz is not None:
            return np.asarray(
                forced_container_xyz,
                dtype=np.float64,
            ).reshape(-1)[:3]
        if self.task_stage in (
            "place_move_align",
            "place_release",
            "place_sequence",
            "sequence_pick_place",
        ):
            return self._sample_container_position()
        return None

    def _sample_table_object_position(
        self,
        container_xyz=None,
        occupied_xy=None,
        min_xy_distance=None,
        max_attempts: int = 1000,
    ):
        """Sample a safe table pose, avoiding container0 and other objects."""
        table_x_center = 0.0
        table_y_center = -0.55
        low = np.array([
            table_x_center - self.TABLE_OBJECT_X_HALF,
            table_y_center - self.TABLE_OBJECT_Y_HALF,
        ], dtype=np.float64)
        high = np.array([
            table_x_center + self.TABLE_OBJECT_X_HALF,
            table_y_center + self.TABLE_OBJECT_Y_HALF,
        ], dtype=np.float64)

        container = None if container_xyz is None else np.asarray(container_xyz, dtype=np.float64)
        container_half_x = self.CONTAINER_INNER_HALF_X + self.CONTAINER_OBJECT_WALL_CLEARANCE
        container_half_y = self.CONTAINER_INNER_HALF_Y + self.CONTAINER_OBJECT_WALL_CLEARANCE
        occupied = [] if occupied_xy is None else [
            np.asarray(xy, dtype=np.float64).reshape(-1)[:2]
            for xy in occupied_xy
        ]
        min_dist = (
            self.RESET_OBJECT_MIN_XY_DISTANCE
            if min_xy_distance is None
            else float(min_xy_distance)
        )

        for _ in range(max_attempts):
            xy = self.np_random.uniform(low=low, high=high)
            inside_container = (
                container is not None
                and abs(float(xy[0] - container[0])) <= container_half_x
                and abs(float(xy[1] - container[1])) <= container_half_y
            )
            if inside_container:
                continue

            too_close_to_object = any(
                np.linalg.norm(xy - other_xy) < min_dist
                for other_xy in occupied
            )
            if too_close_to_object:
                continue

            return xy

        raise RuntimeError(
            "Could not sample a safe object reset pose without object/container collision. "
            "Check table/container bounds."
        )

    def _set_container_qpos(self, qpos, container_id: int, pos, quat=None):
        addr = self._freejoint_qpos_addr(f"container{container_id}:joint")
        if addr is None:
            return False
        if quat is None:
            quat = [1.0, 0.0, 0.0, 0.0]
        qpos[addr:addr + 3] = np.asarray(pos, dtype=np.float64)
        qpos[addr + 3:addr + 7] = np.asarray(quat, dtype=np.float64)
        return True

    def _container_pos(self, container_id: int = 0):
        addr = self._freejoint_qpos_addr(f"container{container_id}:joint")
        if addr is not None:
            return self.data.qpos[addr:addr + 3].copy()
        return self.get_body_com(f"container{container_id}").copy()

    def _set_gripper_qpos(self, qpos, gripper_value: float):
        qpos[IDX_GRIPPER] = gripper_value
        qpos[IDX_GRIPPER_LEFT] = 10.0 * gripper_value
        qpos[IDX_GRIPPER_RIGHT] = 10.0 * gripper_value

    def _is_gripper_closed(self):
        return float(self.data.qpos[IDX_GRIPPER]) <= self.GRIPPER_CLOSED_QPOS_THRESHOLD

    def _force_gripper_closed(self):
        """Keep a latched pick_grasp visually and physically closed."""
        closed_value = float(self.model.actuator_ctrlrange[3, 0])
        self._ctrl_target[3] = closed_value
        self.data.ctrl[3] = closed_value
        qpos = self.data.qpos.copy()
        qvel = self.data.qvel.copy()
        self._set_gripper_qpos(qpos, closed_value)
        self.set_state(qpos, qvel)
        mujoco.mj_forward(self.model, self.data)

    def _attachment_weld_id(self):
        return mujoco.mj_name2id(
            self.model,
            mujoco.mjtObj.mjOBJ_EQUALITY,
            "gripper_object_weld",
        )

    def _set_object_attachment_active(self, active: bool):
        weld_id = self._attachment_weld_id()
        if weld_id < 0:
            return False
        self.data.eq_active[weld_id] = 1 if active else 0
        return True

    def _is_object_attachment_active(self):
        weld_id = self._attachment_weld_id()
        return bool(
            self._move_align_object_attached
            or (weld_id >= 0 and self.data.eq_active[weld_id] > 0)
        )

    def _sync_move_align_object_to_gripper(self):
        """Keep the held object rigidly attached to the gripper for move-align."""
        if not self._move_align_object_attached:
            return

        attached_obj_id = (
            self._attached_obj_id
            if self._attached_obj_id is not None
            else self.target_obj_id
        )
        qpos = self.data.qpos.copy()
        qvel = self.data.qvel.copy()
        obj_qpos_start = IDX_OBJ_X + attached_obj_id * 7
        ee_site_id = self.model.site("ee_site").id
        ee_pos = self.data.site_xpos[ee_site_id].copy()

        qpos[obj_qpos_start:obj_qpos_start + 3] = ee_pos
        qpos[obj_qpos_start + 3:obj_qpos_start + 7] = np.array([1.0, 0.0, 0.0, 0.0])

        obj_qvel_start = self._freejoint_qvel_addr(f"object{attached_obj_id}:joint")
        if obj_qvel_start is not None:
            qvel[obj_qvel_start:obj_qvel_start + 6] = 0.0

        self.set_state(qpos, qvel)
        mujoco.mj_forward(self.model, self.data)

    def _reset_move_align_attachment(self):
        """Start move-align with object0 rigidly held by the gripper."""
        # MuJoCo weld equality stores a relative pose from the XML/default model.
        # For reset-time random held poses, explicitly syncing the free joint is
        # more reliable and matches the move_align demonstrations (attached from t=0).
        self._set_object_attachment_active(False)
        self._move_align_object_attached = True
        self._attached_obj_id = self.target_obj_id
        self._sync_move_align_object_to_gripper()

    def _compute_pick_align_info(self):
        obj_pos_wc = self.get_body_com(f"object{self.target_obj_id}").copy()
        ee_site_id = self.model.site("ee_site").id
        ee_pos = self.data.site_xpos[ee_site_id].copy()
        success, align_info = alignment_success_details(ee_pos, obj_pos_wc)
        relaxed_success, relaxed_info = relaxed_alignment_success_details(
            ee_pos, obj_pos_wc)
        return bool(success), {
            "success": bool(success),
            **align_info,
            "relaxed_align_success": bool(relaxed_success),
            "relaxed_x_aligned": bool(relaxed_info["x_aligned"]),
            "relaxed_in_front": bool(relaxed_info["in_front"]),
            "relaxed_z_aligned": bool(relaxed_info["z_aligned"]),
            "target_dz_error": float(align_info["dz"] - ALIGNMENT_Z_OFFSET),
        }

    def _compute_pick_grasp_info(self):
        obj_pos = self.get_body_com(f"object{self.target_obj_id}").copy()
        ee_site_id = self.model.site("ee_site").id
        ee_pos = self.data.site_xpos[ee_site_id].copy()

        dx = float(ee_pos[0] - obj_pos[0])
        dy = float(ee_pos[1] - obj_pos[1])
        dz = float(ee_pos[2] - obj_pos[2])
        object_lifted = bool(obj_pos[2] >= self.PICK_GRASP_HEIGHT_THRESHOLD)
        holding = self._is_object_attachment_active() or self._get_grasp_flag() > 0.5
        gripper_closed = self._is_gripper_closed()
        # The explicit object attachment/contact flag is the meaningful grasp
        # condition for this stage. Keep gripper_closed as a diagnostic, but do
        # not let actuator qpos alone veto a held object.
        success = bool(object_lifted and holding)

        return success, {
            "success": success,
            "pick_grasp_success": success,
            "object_lifted": bool(object_lifted),
            "holding_success": bool(holding),
            "gripper_closed": bool(gripper_closed),
            "pick_grasp_attachment_active": bool(self._move_align_object_attached),
            "pick_grasp_attach_mode": self.pick_grasp_attach_mode,
            "pick_grasp_attach_xy_tolerance": float(self.pick_grasp_attach_xy_tolerance),
            "pick_grasp_attach_z_tolerance": float(self.pick_grasp_attach_z_tolerance),
            "object_height": float(obj_pos[2]),
            "pick_grasp_height_threshold": float(self.PICK_GRASP_HEIGHT_THRESHOLD),
            "dx": dx,
            "dy": dy,
            "dz": dz,
        }

    def _pick_grasp_can_attach(self):
        """
        Decide whether pick_grasp should latch the object to the gripper.

        Modes:
        - contact_or_proximity: current/default behavior for easier training.
        - proximity: attach only when EE is inside the configured distance gate.
        - contact: attach only after both fingers contact the target object.
        - none: never auto-attach.
        """
        mode = self.pick_grasp_attach_mode
        if mode == "none":
            return False

        contact_attach = self._get_grasp_flag() > 0.5
        if mode == "contact":
            return contact_attach
        if contact_attach and mode == "contact_or_proximity":
            return True

        obj_pos = self.get_body_com(f"object{self.target_obj_id}").copy()
        ee_site_id = self.model.site("ee_site").id
        ee_pos = self.data.site_xpos[ee_site_id].copy()
        dx = float(ee_pos[0] - obj_pos[0])
        dy = float(ee_pos[1] - obj_pos[1])
        dz = float(ee_pos[2] - obj_pos[2])
        proximity_attach = (
            abs(dx) <= self.pick_grasp_attach_xy_tolerance
            and abs(dy) <= self.pick_grasp_attach_xy_tolerance
            and abs(dz) <= self.pick_grasp_attach_z_tolerance
        )
        return bool(proximity_attach)

    def _update_pick_grasp_attachment(self):
        """Attach on a closed grasp and release as soon as the gripper opens."""
        gripper_open = bool(
            float(self.data.qpos[IDX_GRIPPER])
            >= self.PLACE_RELEASE_GRIPPER_OPEN_QPOS_THRESHOLD
        )
        if self._move_align_object_attached:
            if gripper_open:
                self._move_align_object_attached = False
                self._attached_obj_id = None
                self._pick_grasp_gripper_latched = False
                self._set_object_attachment_active(False)
            return

        if self._is_gripper_closed() and self._pick_grasp_can_attach():
            self._move_align_object_attached = True
            self._attached_obj_id = self.target_obj_id
            self._pick_grasp_gripper_latched = True
            self._set_object_attachment_active(False)

    def _compute_move_align_info(self):
        obj_pos = self.get_body_com(f"object{self.target_obj_id}").copy()
        container_pos = self._container_pos(0)
        rel = obj_pos - container_pos

        safe_half_x = self.CONTAINER_INNER_HALF_X - self.CONTAINER_OBJECT_WALL_CLEARANCE
        safe_half_y = self.CONTAINER_INNER_HALF_Y - self.CONTAINER_OBJECT_WALL_CLEARANCE
        container_x_aligned = abs(float(rel[0])) <= safe_half_x
        container_y_aligned = abs(float(rel[1])) <= safe_half_y
        container_xy_aligned = container_x_aligned and container_y_aligned
        held_height = abs(float(obj_pos[2]) - self.MOVE_ALIGN_HELD_Z) <= self.MOVE_ALIGN_HELD_Z_TOLERANCE
        holding = self._is_object_attachment_active() or self._get_grasp_flag() > 0.5
        gripper_closed = self._is_gripper_closed()
        # Move-align is about carrying the held object above the container.
        # Keep gripper_closed as a diagnostic, but do not gate success on it:
        # with the explicit held-object attachment, holding is the meaningful
        # grasp condition for this stage.
        success = bool(container_xy_aligned and held_height and holding)

        return success, {
            "success": success,
            "move_align_success": success,
            "object_container_dx": float(rel[0]),
            "object_container_dy": float(rel[1]),
            "object_container_dz": float(rel[2]),
            "object_container_x_aligned": bool(container_x_aligned),
            "object_container_y_aligned": bool(container_y_aligned),
            "object_container_xy_aligned": bool(container_xy_aligned),
            "held_height": bool(held_height),
            "holding_success": bool(holding),
            "gripper_closed": bool(gripper_closed),
            "container_x_tol": float(safe_half_x),
            "container_y_tol": float(safe_half_y),
        }

    def _compute_place_release_info(self):
        obj_pos = self.get_body_com(f"object{self.target_obj_id}").copy()
        container_pos = self._container_pos(0)
        rel = obj_pos - container_pos

        safe_half_x = self.CONTAINER_INNER_HALF_X - self.CONTAINER_OBJECT_WALL_CLEARANCE
        safe_half_y = self.CONTAINER_INNER_HALF_Y - self.CONTAINER_OBJECT_WALL_CLEARANCE
        container_x_aligned = abs(float(rel[0])) <= safe_half_x
        container_y_aligned = abs(float(rel[1])) <= safe_half_y
        container_xy_aligned = container_x_aligned and container_y_aligned
        placed_height = abs(float(obj_pos[2]) - self.PLACE_RELEASE_OBJECT_Z) <= self.PLACE_RELEASE_OBJECT_Z_TOLERANCE
        holding = self._is_object_attachment_active() or self._get_grasp_flag() > 0.5
        gripper_open = float(self.data.qpos[IDX_GRIPPER]) >= self.PLACE_RELEASE_GRIPPER_OPEN_QPOS_THRESHOLD
        success = bool(container_xy_aligned and placed_height and (not holding) and gripper_open)

        return success, {
            "success": success,
            "place_release_success": success,
            "object_container_dx": float(rel[0]),
            "object_container_dy": float(rel[1]),
            "object_container_dz": float(rel[2]),
            "object_container_x_aligned": bool(container_x_aligned),
            "object_container_y_aligned": bool(container_y_aligned),
            "object_container_xy_aligned": bool(container_xy_aligned),
            "placed_height": bool(placed_height),
            "holding_success": bool(holding),
            "gripper_open": bool(gripper_open),
            "gripper_closed": bool(self._is_gripper_closed()),
            "container_x_tol": float(safe_half_x),
            "container_y_tol": float(safe_half_y),
            "place_release_object_z": float(self.PLACE_RELEASE_OBJECT_Z),
        }

    def _compute_place_sequence_info(self):
        success, info = self._compute_place_release_info()
        info["place_sequence_success"] = bool(success)
        return success, info

    def _sequence_object_ids(self):
        """
        Split objects into moved targets and static clutter for sequence eval.

        Eval-goal generation stores reset_objects_mask with 0 for objects that
        should be randomized at reset because the policy must move them, and 1
        for static objects whose reset pose should be preserved.
        """
        if self._current_reset_objects_mask is None:
            return list(self.objects), []

        moved_ids = []
        static_ids = []
        mask = np.asarray(self._current_reset_objects_mask).reshape(-1)
        for obj_id in self.objects:
            slot = self._slot_of_obj(obj_id)
            if slot < len(mask) and bool(mask[slot]):
                static_ids.append(obj_id)
            else:
                moved_ids.append(obj_id)
        return moved_ids, static_ids

    def _object_container_relation(self, obj_id: int):
        obj_pos = self.get_body_com(f"object{obj_id}").copy()
        container_pos = self._container_pos(0)
        rel = obj_pos - container_pos

        safe_half_x = self.CONTAINER_INNER_HALF_X - self.CONTAINER_OBJECT_WALL_CLEARANCE
        safe_half_y = self.CONTAINER_INNER_HALF_Y - self.CONTAINER_OBJECT_WALL_CLEARANCE
        inside_x = abs(float(rel[0])) <= safe_half_x
        inside_y = abs(float(rel[1])) <= safe_half_y
        inside_container = bool(inside_x and inside_y)
        placed_height = abs(float(obj_pos[2]) - self.PLACE_RELEASE_OBJECT_Z) <= self.PLACE_RELEASE_OBJECT_Z_TOLERANCE
        on_table = abs(float(obj_pos[2]) - 0.76) <= self.PLACE_RELEASE_OBJECT_Z_TOLERANCE

        return {
            "obj_pos": obj_pos,
            "container_pos": container_pos,
            "rel": rel,
            "inside_x": bool(inside_x),
            "inside_y": bool(inside_y),
            "inside_container": bool(inside_container),
            "placed_height": bool(placed_height),
            "on_table": bool(on_table),
            "xy_distance": float(np.linalg.norm(rel[:2])),
        }

    def _compute_sequence_pick_place_info(self):
        moved_ids, static_ids = self._sequence_object_ids()

        moved_in_container = []
        moved_placed_height = []
        moved_xy_distances = []
        static_outside_container = []
        static_on_table = []
        static_xy_distances = []
        per_object_info = {}

        for obj_id in moved_ids:
            rel_info = self._object_container_relation(obj_id)
            moved_in_container.append(rel_info["inside_container"])
            moved_placed_height.append(rel_info["placed_height"])
            moved_xy_distances.append(rel_info["xy_distance"])
            per_object_info[f"object{obj_id}_in_container"] = rel_info["inside_container"]
            per_object_info[f"object{obj_id}_placed_height"] = rel_info["placed_height"]
            per_object_info[f"object{obj_id}_container_xy_distance"] = rel_info["xy_distance"]

        for obj_id in static_ids:
            rel_info = self._object_container_relation(obj_id)
            outside_container = not rel_info["inside_container"]
            static_outside_container.append(outside_container)
            static_on_table.append(rel_info["on_table"])
            static_xy_distances.append(rel_info["xy_distance"])
            per_object_info[f"object{obj_id}_outside_container"] = outside_container
            per_object_info[f"object{obj_id}_on_table"] = rel_info["on_table"]
            per_object_info[f"object{obj_id}_container_xy_distance"] = rel_info["xy_distance"]

        moved_objects_in_container = bool(moved_ids) and all(moved_in_container)
        moved_objects_placed_height = bool(moved_ids) and all(moved_placed_height)
        static_objects_valid = all(static_outside_container) and all(static_on_table)
        holding = self._is_object_attachment_active() or self._get_grasp_flag() > 0.5
        gripper_open = float(self.data.qpos[IDX_GRIPPER]) >= self.PLACE_RELEASE_GRIPPER_OPEN_QPOS_THRESHOLD
        handempty_success = bool((not holding) and gripper_open)
        success = bool(
            moved_objects_in_container
            and static_objects_valid
            and handempty_success
        )

        return success, {
            "success": success,
            "sequence_pick_place_success": success,
            "moved_objects_in_container": bool(moved_objects_in_container),
            "moved_objects_placed_height": bool(moved_objects_placed_height),
            "static_objects_valid": bool(static_objects_valid),
            "static_objects_outside_container": bool(all(static_outside_container)),
            "static_objects_on_table": bool(all(static_on_table)),
            "handempty_success": bool(handempty_success),
            "holding_success": bool(holding),
            "gripper_open": bool(gripper_open),
            "gripper_closed": bool(self._is_gripper_closed()),
            "num_sequence_moved_objects": float(len(moved_ids)),
            "num_sequence_static_objects": float(len(static_ids)),
            "moved_object_to_container_xy_distance": (
                float(np.mean(moved_xy_distances)) if moved_xy_distances else np.nan
            ),
            "static_object_to_container_xy_distance": (
                float(np.mean(static_xy_distances)) if static_xy_distances else np.nan
            ),
            **per_object_info,
        }

    @staticmethod
    def _pddl_index(name, prefix):
        if not name.startswith(prefix) or not name[len(prefix):].isdigit():
            raise ValueError(f"Expected {prefix}N, got {name!r}.")
        return int(name[len(prefix):])

    @staticmethod
    def _curriculum_literal_key(literal):
        parts = [literal.predicate.replace("-", "_")]
        parts.extend(arg.replace("-", "_") for arg in literal.args)
        key = "_".join(parts)
        return f"not_{key}" if literal.negated else key

    def _object_is_held(self, obj_id):
        attached = (
            self._is_object_attachment_active()
            and self._attached_obj_id == obj_id
        )
        contacted = self._get_grasp_flag(obj_id=obj_id) > 0.5
        obj_pos = self.get_body_com(f"object{obj_id}").copy()
        return bool((attached or contacted) and obj_pos[2] >= self.PICK_GRASP_HEIGHT_THRESHOLD)

    def _geom_vertical_half_extent(self, geom_id, rotation):
        """Return a geom's half extent along the world z axis."""
        geom_type = int(self.model.geom_type[geom_id])
        size = self.model.geom_size[geom_id]
        z_axis = np.asarray(rotation, dtype=np.float64).reshape(3, 3)[2]

        if geom_type == int(mujoco.mjtGeom.mjGEOM_BOX):
            return float(np.dot(np.abs(z_axis), size))
        if geom_type == int(mujoco.mjtGeom.mjGEOM_SPHERE):
            return float(size[0])
        if geom_type == int(mujoco.mjtGeom.mjGEOM_CAPSULE):
            return float(size[0]) + abs(float(z_axis[2])) * float(size[1])
        if geom_type == int(mujoco.mjtGeom.mjGEOM_CYLINDER):
            radial_z = float(np.linalg.norm(z_axis[:2])) * float(size[0])
            axial_z = abs(float(z_axis[2])) * float(size[1])
            return radial_z + axial_z
        if geom_type == int(mujoco.mjtGeom.mjGEOM_ELLIPSOID):
            return float(np.linalg.norm(z_axis * size))

        # This is conservative for uncommon object geoms and avoids placing
        # collision geometry through the tabletop.
        return float(self.model.geom_rbound[geom_id])

    def _tabletop_surface_z(self):
        """Return the highest collision surface belonging to the table body."""
        table_body_id = self.model.body("table").id
        table_geom_ids = np.flatnonzero(self.model.geom_bodyid == table_body_id)
        if not len(table_geom_ids):
            raise RuntimeError("The MuJoCo model has no collision geom for table")

        # reset_model can run before the first mj_forward, when data.geom_xpos
        # is not initialized yet. Build the fixed table transform from the
        # compiled model so reset height never depends on stale runtime data.
        body_chain = []
        body_id = table_body_id
        while body_id != 0:
            body_chain.append(body_id)
            body_id = int(self.model.body_parentid[body_id])

        body_position = np.zeros(3, dtype=np.float64)
        body_rotation = np.eye(3, dtype=np.float64)
        for body_id in reversed(body_chain):
            local_rotation = np.empty(9, dtype=np.float64)
            mujoco.mju_quat2Mat(local_rotation, self.model.body_quat[body_id])
            body_position = (
                body_position
                + body_rotation @ self.model.body_pos[body_id]
            )
            body_rotation = body_rotation @ local_rotation.reshape(3, 3)

        table_top = -np.inf
        for geom_id in table_geom_ids:
            geom_rotation = np.empty(9, dtype=np.float64)
            mujoco.mju_quat2Mat(geom_rotation, self.model.geom_quat[geom_id])
            world_rotation = body_rotation @ geom_rotation.reshape(3, 3)
            world_position = (
                body_position
                + body_rotation @ self.model.geom_pos[geom_id]
            )
            table_top = max(
                table_top,
                float(world_position[2])
                + self._geom_vertical_half_extent(geom_id, world_rotation),
            )
        return float(table_top)

    def _object_supported_table_z(self, obj_id):
        """Compute the identity-oriented object center z supported by the table."""
        object_body_id = self.model.body(f"object{obj_id}").id
        object_geom_ids = np.flatnonzero(self.model.geom_bodyid == object_body_id)
        if not len(object_geom_ids):
            raise RuntimeError(f"The MuJoCo model has no geom for object{obj_id}")

        lowest_offset = np.inf
        for geom_id in object_geom_ids:
            rotation = np.empty(9, dtype=np.float64)
            mujoco.mju_quat2Mat(rotation, self.model.geom_quat[geom_id])
            half_extent = self._geom_vertical_half_extent(
                geom_id, rotation.reshape(3, 3)
            )
            lowest_offset = min(
                lowest_offset,
                float(self.model.geom_pos[geom_id, 2]) - half_extent,
            )
        return float(self._tabletop_surface_z() - lowest_offset)

    def _object_table_support_status(self, obj_id):
        """Describe whether an object is physically supported by the live table."""
        table_body_id = self.model.body("table").id
        object_body_id = self.model.body(f"object{obj_id}").id
        object_position = self.get_body_com(f"object{obj_id}").copy()

        table_geom_ids = np.flatnonzero(self.model.geom_bodyid == table_body_id)
        object_geom_ids = np.flatnonzero(self.model.geom_bodyid == object_body_id)
        inside_footprint = False
        table_top = -np.inf
        for geom_id in table_geom_ids:
            rotation = self.data.geom_xmat[geom_id].reshape(3, 3)
            local_position = rotation.T @ (
                object_position - self.data.geom_xpos[geom_id]
            )
            half_size = self.model.geom_size[geom_id]
            inside_footprint = inside_footprint or bool(
                abs(float(local_position[0])) <= float(half_size[0])
                and abs(float(local_position[1])) <= float(half_size[1])
            )
            world_z_half_extent = self._geom_vertical_half_extent(
                geom_id, rotation
            )
            table_top = max(
                table_top,
                float(self.data.geom_xpos[geom_id, 2]) + world_z_half_extent,
            )

        table_contact = False
        table_geom_set = {int(geom_id) for geom_id in table_geom_ids}
        object_geom_set = {int(geom_id) for geom_id in object_geom_ids}
        for contact_index in range(self.data.ncon):
            contact = self.data.contact[contact_index]
            geom1, geom2 = int(contact.geom1), int(contact.geom2)
            matching_pair = (
                geom1 in table_geom_set and geom2 in object_geom_set
            ) or (
                geom2 in table_geom_set and geom1 in object_geom_set
            )
            if matching_pair and float(contact.dist) <= self.TABLE_SUPPORT_Z_TOLERANCE:
                table_contact = True
                break

        object_bottom = np.inf
        for geom_id in object_geom_ids:
            rotation = self.data.geom_xmat[geom_id].reshape(3, 3)
            world_z_half_extent = self._geom_vertical_half_extent(
                geom_id, rotation
            )
            object_bottom = min(
                object_bottom,
                float(self.data.geom_xpos[geom_id, 2]) - world_z_half_extent,
            )
        near_support_surface = bool(
            np.isfinite(table_top)
            and np.isfinite(object_bottom)
            and abs(object_bottom - table_top) <= self.TABLE_SUPPORT_Z_TOLERANCE
        )
        return {
            "inside_footprint": bool(inside_footprint),
            "table_contact": bool(table_contact),
            "near_support_surface": bool(near_support_surface),
            "supported": bool(table_contact or near_support_surface),
            "table_top": float(table_top),
            "object_bottom": float(object_bottom),
        }

    def _object_container_status(self, obj_id, container_id):
        obj_pos = self.get_body_com(f"object{obj_id}").copy()
        container_pos = self._container_pos(container_id)
        rel = obj_pos - container_pos
        safe_half_x = self.CONTAINER_INNER_HALF_X - self.CONTAINER_OBJECT_WALL_CLEARANCE
        safe_half_y = self.CONTAINER_INNER_HALF_Y - self.CONTAINER_OBJECT_WALL_CLEARANCE
        inside_xy = bool(
            abs(float(rel[0])) <= safe_half_x
            and abs(float(rel[1])) <= safe_half_y
        )
        return {
            "inside_xy": inside_xy,
            "placed_height": bool(
                abs(float(obj_pos[2]) - self.PLACE_RELEASE_OBJECT_Z)
                <= self.PLACE_RELEASE_OBJECT_Z_TOLERANCE
            ),
            "held_height": bool(
                abs(float(obj_pos[2]) - self.MOVE_ALIGN_HELD_Z)
                <= self.MOVE_ALIGN_HELD_Z_TOLERANCE
            ),
        }

    def _curriculum_gripper_alignment_details(self, obj_id):
        obj_pos = self.get_body_com(f"object{obj_id}").copy()
        ee_pos = self.data.site_xpos[self.model.site("ee_site").id].copy()
        success, details = alignment_success_details(ee_pos, obj_pos)
        return {"success": bool(success), **details}

    def _curriculum_gripper_is_open(self):
        return bool(
            float(self.data.qpos[IDX_GRIPPER])
            >= self.PLACE_RELEASE_GRIPPER_OPEN_QPOS_THRESHOLD
        )

    @property
    def curriculum_predicate_evaluator(self):
        if not hasattr(self, "_curriculum_predicate_evaluator"):
            from pddl_modules.pddl_predicate_evaluator import MuJoCoPredicateEvaluator

            self._curriculum_predicate_evaluator = MuJoCoPredicateEvaluator(self)
        return self._curriculum_predicate_evaluator

    def _evaluate_curriculum_positive_literal(self, literal):
        return self.curriculum_predicate_evaluator.evaluate_positive(
            literal.predicate, literal.args
        )

    def _compute_curriculum_goal_info(self):
        literal_results = {}
        for literal in self.curriculum_goal_literals:
            value = self._evaluate_curriculum_positive_literal(literal)
            if literal.negated:
                value = not value
            literal_results[
                f"curriculum_goal_{self._curriculum_literal_key(literal)}"
            ] = bool(value)

        success = bool(literal_results) and all(literal_results.values())
        return success, {
            "success": success,
            "curriculum_goal_success": success,
            **literal_results,
            **self._curriculum_manipulation_diagnostics(),
        }

    def _curriculum_manipulation_diagnostics(self):
        """Expose grasp milestones without changing control or success."""
        obj_id = int(self.target_obj_id)
        obj_pos = self.get_body_com(f"object{obj_id}").copy()
        alignment = self._curriculum_gripper_alignment_details(obj_id)
        left_touch, right_touch = self._finger_contact_sides(obj_id)

        attached = bool(
            self._move_align_object_attached
            and self._attached_obj_id == obj_id
        )
        return {
            "diagnostic_gripper_aligned": bool(alignment["success"]),
            "diagnostic_left_finger_contact": bool(left_touch),
            "diagnostic_right_finger_contact": bool(right_touch),
            "diagnostic_both_fingers_contact": bool(left_touch and right_touch),
            "diagnostic_attachment_active": attached,
            "diagnostic_gripper_open": bool(self._curriculum_gripper_is_open()),
            "diagnostic_gripper_closed": bool(self._is_gripper_closed()),
            "diagnostic_object_height": float(obj_pos[2]),
            "diagnostic_object_lifted": bool(
                obj_pos[2] >= self.PICK_GRASP_HEIGHT_THRESHOLD
            ),
            "diagnostic_object_held": bool(self._object_is_held(obj_id)),
        }

    def _curriculum_success_is_terminal(self, success):
        """Terminate only configured curriculum evaluation on first success."""
        return bool(
            self.terminate_on_curriculum_success
            and self.curriculum_goal_literals
            and success
        )

    def _compute_stage_success_info(self):
        if self.curriculum_goal_literals:
            return self._compute_curriculum_goal_info()
        if self.task_stage == "sequence_pick_place":
            return self._compute_sequence_pick_place_info()
        if self.task_stage == "place_sequence":
            return self._compute_place_sequence_info()
        if self.task_stage == "place_move_align":
            return self._compute_move_align_info()
        if self.task_stage == "place_release":
            return self._compute_place_release_info()
        if self.task_stage == "pick_grasp":
            return self._compute_pick_grasp_info()
        return self._compute_pick_align_info()

    def _reset_pick_grasp_to_pregrasp(self, current_obs):
        """Reset pick_grasp to the pre-grasp pose for the current object pose."""
        slot = self._slot_of_obj(self.target_obj_id)
        base = self.ROBOT_FEATS + slot * self.OBJ_FEATS
        obj_x = current_obs[base + 0]
        obj_y = current_obs[base + 1]
        obj_z = current_obs[base + 2]

        print(f"[GOAL] pick_grasp object position: ({obj_x:.3f}, {obj_y:.3f}, {obj_z:.3f})")
        print("[GOAL] pick_grasp reset: EE aligned and in front of object (pre-grasp)")

        self._goal = self._compute_goal_with_ik(self.target_obj_id, obj_x, obj_y, obj_z)

        # Pick stage 2 starts where pick stage 1 is supposed to end:
        # aligned, in front of the object, with the gripper open.
        qpos = self._goal_qpos.copy()
        qvel = np.zeros_like(self.data.qvel)
        self.set_state(qpos, qvel)
        mujoco.mj_forward(self.model, self.data)

        current_obs = self._get_obs_internal()
        self._goal = np.asarray(current_obs, dtype=np.float32)
        goal_qpos = qpos.copy()
        goal_qpos[IDX_LIFT] = min(
            self._obs_robot_high[1],
            max(goal_qpos[IDX_LIFT], self.PICK_GRASP_HEIGHT_THRESHOLD),
        )
        self._goal_qpos = goal_qpos
        self._goal_qvel = qvel.copy()
        print("[GOAL] pick_grasp: reset to aligned pre-grasp start state")
        return current_obs

    def _reset_place_release_to_held_start(self, goal_object_xyz):
        """
        Reset place stage 2 to the beginning of the place primitive:
        object held above its goal x/y location, gripper closed.
        """
        arr = np.asarray(goal_object_xyz, dtype=np.float64).reshape(-1)
        if arr.size < 2:
            raise ValueError(f"Expected place goal object xyz with at least x,y, got shape {arr.shape}")

        place_x = float(arr[0])
        place_y = float(arr[1])
        held_z = float(self.MOVE_ALIGN_HELD_Z)
        target_pos = np.array([place_x, place_y, held_z + 0.01], dtype=np.float64)

        obj_qpos_start = IDX_OBJ_X + self.target_obj_id * 7
        qpos = self.data.qpos.copy()
        qvel = np.zeros_like(self.data.qvel)
        qpos[obj_qpos_start:obj_qpos_start + 3] = np.array([place_x, place_y, held_z], dtype=np.float64)
        qpos[obj_qpos_start + 3:obj_qpos_start + 7] = np.array([1.0, 0.0, 0.0, 0.0])
        self._set_gripper_qpos(qpos, self._obs_robot_low[3])
        self.set_state(qpos, qvel)
        mujoco.mj_forward(self.model, self.data)

        mocap_id = int(self.model.body_mocapid[
            mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, "target0")
        ])
        self.data.mocap_pos[mocap_id] = target_pos
        # reset_model may call this before ee_quat_ref is initialized for the
        # current episode, so preserve the end-effector's current orientation.
        self.data.mocap_quat[mocap_id] = self._site_quat("ee_site").copy()
        mujoco.mj_forward(self.model, self.data)

        self.ik.update_configuration(self.data.qpos)
        success = self.ik.converge_ik(dt=0.01)
        self.data.qpos[:] = self.ik.configuration.q
        self._set_gripper_qpos(self.data.qpos, self._obs_robot_low[3])
        mujoco.mj_forward(self.model, self.data)

        ee_site_id = self.model.site("ee_site").id
        ee_pos = self.data.site_xpos[ee_site_id].copy()
        ik_error = np.linalg.norm(target_pos - ee_pos)
        print(f"[GOAL] place_release held-start IK success={success}, EE error={ik_error:.6f}m")

        self._set_object_attachment_active(False)
        self._move_align_object_attached = True
        self._attached_obj_id = self.target_obj_id
        self._sync_move_align_object_to_gripper()
        return self._get_obs_internal()

    def reset_model(self):
        self._move_align_object_attached = False
        self._attached_obj_id = None
        self._pick_grasp_gripper_latched = False
        qpos = self.init_qpos.copy()
        qvel = self.init_qvel.copy()

        # Reset robot base state with RANDOM x position within joint limits
        # Base range from stretch.xml: [-0.65, 0.65]
        BASE_X_MIN = -0.4
        BASE_X_MAX = 0.4
        qpos[IDX_BASE_X] = self.np_random.uniform(BASE_X_MIN, BASE_X_MAX)
        
        # Reset robot joint positions
        # Keep lift fixed while sampling arm extension broadly enough that
        # align demos/eval include both extension and retraction behavior.
        qpos[IDX_LIFT] = 0.90 if self.task_stage in ("place_move_align", "place_release", "place_sequence") else 0.75
        arm_ext = self.np_random.uniform(0.0, 0.30)  #[0.0, 0.52]
        arm_per_joint = arm_ext / 4.0
        qpos[IDX_ARM_L0] = arm_per_joint
        qpos[IDX_ARM_L1] = arm_per_joint
        qpos[IDX_ARM_L2] = arm_per_joint
        qpos[IDX_ARM_L3] = arm_per_joint
        # Fix gripper orientation (wrist joints always at 0)
        qpos[IDX_WRIST_YAW]   = 0.0
        qpos[IDX_WRIST_PITCH] = 0.0
        qpos[IDX_WRIST_ROLL]  = 0.0
        if self.task_stage in ("place_move_align", "place_release", "place_sequence"):
            self._set_gripper_qpos(qpos, self._obs_robot_low[3])
        else:
            self._set_gripper_qpos(qpos, self._obs_robot_high[3])  # Use max gripper opening

        self._ctrl = self.data.ctrl.copy()  # shape (nu,)

        # Reset object(s) position

        forced_objects_xyz = self._next_reset_objects_xyz
        self._next_reset_objects_xyz = None
        forced_objects_mask = self._next_reset_objects_mask
        self._next_reset_objects_mask = None
        self._current_reset_objects_mask = (
            forced_objects_mask.copy() if forced_objects_mask is not None else None
        )
        forced_xyz = self._next_reset_object_xyz
        self._next_reset_object_xyz = None
        forced_container_xyz = self._next_reset_container_xyz
        self._next_reset_container_xyz = None
        reset_container_xyz = self._container_reset_position(
            forced_container_xyz
        )

        forced_object_xyz_by_id = {}
        if forced_objects_xyz is not None:
            for obj_id in self.objects:
                slot = self._slot_of_obj(obj_id)
                use_saved_static_pose = (
                    forced_objects_mask is None
                    or slot >= len(forced_objects_mask)
                    or bool(forced_objects_mask[slot])
                )
                if use_saved_static_pose and slot < len(forced_objects_xyz):
                    forced_object_xyz_by_id[obj_id] = np.asarray(
                        forced_objects_xyz[slot],
                        dtype=np.float64,
                    ).reshape(-1)[:3]

        occupied_object_xy = [
            xyz[:2] for xyz in forced_object_xyz_by_id.values()
        ]

        for obj_id in self.objects:
            forced_obj_xyz = None
            if obj_id in forced_object_xyz_by_id:
                forced_obj_xyz = forced_object_xyz_by_id[obj_id]
            elif forced_xyz is not None and obj_id == self.target_obj_id:
                forced_obj_xyz = forced_xyz

            if forced_obj_xyz is not None:
                obj_xy = np.array([forced_obj_xyz[0], forced_obj_xyz[1]], dtype=np.float64)
                # For pick_grasp eval, the presampled goal is a lifted/held
                # object image. Reset should keep the same x/y as that goal,
                # but start with the object on the table so the policy must
                # grasp and lift it.
                if self.task_stage == "pick_grasp" and forced_objects_xyz is None:
                    obj_z = self._object_supported_table_z(obj_id)
                elif self.task_stage in ("place_release", "place_sequence") and forced_objects_xyz is None:
                    obj_z = self.MOVE_ALIGN_HELD_Z
                else:
                    obj_z = float(forced_obj_xyz[2])
            else:
                obj_xy = self._sample_table_object_position(
                    container_xyz=reset_container_xyz,
                    occupied_xy=occupied_object_xy,
                )
                obj_z = self._object_supported_table_z(obj_id)
                occupied_object_xy.append(obj_xy.copy())
            
            obj_qpos_start = IDX_OBJ_X + obj_id * 7
            qpos[obj_qpos_start]     = obj_xy[0]  # x
            qpos[obj_qpos_start + 1] = obj_xy[1]  # y
            qpos[obj_qpos_start + 2] = obj_z      # z
            qpos[obj_qpos_start + 3] = 1.0        # qw
            qpos[obj_qpos_start + 4] = 0.0        # qx
            qpos[obj_qpos_start + 5] = 0.0        # qy
            qpos[obj_qpos_start + 6] = 0.0        # qz

        if reset_container_xyz is not None:
            self._set_container_qpos(qpos, 0, reset_container_xyz)

        qvel[:] = 0.0
        self.set_state(qpos, qvel) # set it into mujoco state

        mujoco.mj_forward(self.model, self.data)               # update the sim state
        if self.task_stage == "place_move_align":
            self._reset_move_align_attachment()
        elif (
                self.task_stage == "place_sequence"
                and self.target_obj_id in forced_object_xyz_by_id
        ):
            # Stage 3 shares Stage 1's held-but-unaligned initial condition.
            # Move the gripper to that sampled pose and attach the object;
            # otherwise an airborne object falls before the policy acts.
            self._reset_place_release_to_held_start(
                forced_object_xyz_by_id[self.target_obj_id]
            )
        self.ee_quat_ref = self._site_quat("ee_site").copy()   # Gets the end-effector orientation at the reset state
        
        # ---- Generate goal EVERY episode ----
        current_obs = self._get_obs_internal() # get current observation (without goal)

        print(f"[GOAL GENERATION DEBUG] _fixed_start_end = {self._fixed_start_end}")

        if forced_objects_xyz is not None:
            print(f"[GOAL] {self.task_stage}: using contextual multi-object image goal")
            if self.task_stage == "pick_grasp" and self.pick_grasp_reset_to_pregrasp:
                current_obs = self._reset_pick_grasp_to_pregrasp(current_obs)
            self._goal = np.asarray(current_obs, dtype=np.float32)
            self._goal_qpos = self.data.qpos.copy()
            self._goal_qvel = self.data.qvel.copy()

        elif forced_xyz is not None:
            # Goal image comes from presampled pkl context (in ContextualEnv).
            # For pick_grasp we still need to move the robot to the stage-2
            # pre-grasp reset pose for this exact forced object position.
            if self.task_stage == "pick_grasp" and self.pick_grasp_reset_to_pregrasp:
                print("[GOAL] Forced reset pose detected; computing pick_grasp pre-grasp reset")
                current_obs = self._reset_pick_grasp_to_pregrasp(current_obs)
            elif self.task_stage == "pick_grasp":
                print("[GOAL] Forced reset pose detected; keeping random pick_grasp reset")
                self._goal = np.asarray(current_obs, dtype=np.float32)
                self._goal_qpos = self.data.qpos.copy()
                self._goal_qvel = self.data.qvel.copy()
            elif self.task_stage in ("place_release", "place_sequence"):
                print(f"[GOAL] Forced reset pose detected; computing {self.task_stage} held reset")
                current_obs = self._reset_place_release_to_held_start(forced_xyz)
                self._goal = np.asarray(current_obs, dtype=np.float32)
                self._goal_qpos = self.data.qpos.copy()
                self._goal_qvel = self.data.qvel.copy()
            else:
                print("[GOAL] Forced reset pose detected, skipping _compute_goal_with_ik()")
                self._goal = np.asarray(current_obs, dtype=np.float32)
                self._goal_qpos = self.data.qpos.copy()
                self._goal_qvel = self.data.qvel.copy()

        elif self._fixed_start_end is not None:
            # Fixed goal (for debugging / ablation)
            print("[GOAL] Using fixed goal from _fixed_start_end parameter")
            self._goal = np.asarray(self._fixed_start_end[1], dtype=np.float32)

        elif self.task_stage in ("place_move_align", "place_release", "place_sequence", "sequence_pick_place"):
            # Goal images come from the contextual presampled goals. Internally
            # we keep a valid state goal so _get_obs() can concatenate state obs.
            print(f"[GOAL] {self.task_stage}: using contextual image goal; skipping align IK")
            self._goal = np.asarray(current_obs, dtype=np.float32)
            self._goal_qpos = self.data.qpos.copy()
            self._goal_qvel = self.data.qvel.copy()

        else:
            print("[GOAL] Computing goal with IK solver (per-episode)")

            slot = self._slot_of_obj(self.target_obj_id)
            base = self.ROBOT_FEATS + slot * self.OBJ_FEATS
            obj_x = current_obs[base + 0]
            obj_y = current_obs[base + 1]
            obj_z = current_obs[base + 2]

            # obj_z_goal = 0.9  # table 0.75 + 0.15 (pick task)
            obj_z_goal = obj_z  # Keep at original height (align gripper to object)

            print(f"[GOAL] Original object position: ({obj_x:.3f}, {obj_y:.3f}, {obj_z:.3f})")
            print(f"[GOAL] Target goal position:   ({obj_x:.3f}, {obj_y:.3f}, {obj_z_goal:.3f})")
            print(f"[GOAL] Goal: EE aligned and in front of object (pre-grasp)")

            self._goal = self._compute_goal_with_ik(self.target_obj_id, obj_x, obj_y, obj_z_goal)    # set up goal observation
            # self._goal = self._compute_goal_with_ik(obj_x, obj_y, obj_z_goal)

            if self.task_stage == "pick_grasp":
                current_obs = self._reset_pick_grasp_to_pregrasp(current_obs)

        # self._lift_streak = 0  # reset lift streak counter (testing2)
        
        # Some task-specific reset branches above may have moved the simulator
        # to a new state (e.g. pick_grasp pre-grasp). Initialize controls from
        # the actual simulator state, not the earlier sampled qpos copy.
        qpos = self.data.qpos.copy()
        qvel = self.data.qvel.copy()

        # Initialize control targets to valid values within actuator ranges
        # All actuators are now position actuators — initialize to current qpos
        self._ctrl_target[0] = qpos[IDX_BASE_X]    # base position
        self._ctrl_target[1] = qpos[IDX_LIFT]      # lift position
        self._ctrl_target[2] = qpos[IDX_ARM_L0] + qpos[IDX_ARM_L1] + qpos[IDX_ARM_L2] + qpos[IDX_ARM_L3]  # arm extension
        self._ctrl_target[3] = qpos[IDX_GRIPPER]       # gripper
        
        # Apply the control targets
        self.data.ctrl[:] = self._ctrl_target.copy()


        return self._get_obs()

    def _slot_of_obj(self, obj_id: int) -> int:  # decide which slot an object is in
        return self.objects.index(obj_id)  

    def step(self, a):
        # ── Direct qpos override (linear interpolation policy) ───────────────
        # DISABLED: this teleport branch produces transitions under different
        # dynamics than the normal mj_step path used during RL training.
        # Keeping the code for reference/debugging only — never fires in practice
        # because _allow_teleport defaults to False.
        _dq = getattr(self, '_direct_qpos', None)
        if _dq is not None and getattr(self, '_allow_teleport', False):
            self._direct_qpos = None  # consume it

            base_x, lift, arm_ext, gripper = float(_dq[0]), float(_dq[1]), float(_dq[2]), float(_dq[3])
            arm_per_joint = arm_ext / 4.0

            # Teleport to desired position
            self.data.qpos[IDX_BASE_X]   = base_x
            self.data.qpos[IDX_LIFT]     = lift
            self.data.qpos[IDX_ARM_L0]   = arm_per_joint
            self.data.qpos[IDX_ARM_L1]   = arm_per_joint
            self.data.qpos[IDX_ARM_L2]   = arm_per_joint
            self.data.qpos[IDX_ARM_L3]   = arm_per_joint
            self.data.qpos[IDX_GRIPPER]  = gripper
            # Finger joints coupled to gripper slide: finger_pos = 10 * gripper_slide
            self.data.qpos[IDX_GRIPPER_LEFT]  = 10.0 * gripper
            self.data.qpos[IDX_GRIPPER_RIGHT] = 10.0 * gripper
            self.data.qvel[:] = 0.0  # zero velocity — pure position control

            # Update ctrl to match so the actuators don't fight back
            self._ctrl_target[0] = base_x     # base_pos = target position
            self._ctrl_target[1] = lift
            self._ctrl_target[2] = arm_ext
            self._ctrl_target[3] = gripper
            self.data.ctrl[:] = self._ctrl_target.copy()

            mujoco.mj_forward(self.model, self.data)  # update kinematics (no physics step)
            if self.task_stage in ("place_move_align", "pick_grasp"):
                self._sync_move_align_object_to_gripper()

            if self.render_mode == "human":
                self.render()

            full_obs = self._get_obs()
            obs_dim = self.ROBOT_FEATS + self.MAX_OBJECTS * self.OBJ_FEATS
            current_obs = full_obs[:obs_dim]
            success, info = self._compute_stage_success_info()
            terminated = self._curriculum_success_is_terminal(success)
            info["terminated_on_curriculum_success"] = terminated
            return full_obs, float(success), terminated, False, info
        # ─────────────────────────────────────────────────────────────────────

        # Normal action → delta → filter path (for RL agent use)
        a_raw = np.asarray(a).copy()
        if self.debug_step_logging:
            print(f"[step] 0. a_raw (from policy): base={a_raw[0]:.6f}, lift={a_raw[1]:.6f}, arm={a_raw[2]:.6f}, gripper={a_raw[3]:.6f}")
        a = np.copy(a)
        a = np.clip(a, -1.0, 1.0)
        if self.debug_step_logging:
            print(f"[step] 1. a (after clip/before override): base={a[0]:.6f}, lift={a[1]:.6f}, arm={a[2]:.6f}, gripper={a[3]:.6f}")
        if self.task_stage == "place_move_align" and self.force_place_move_align_gripper:
            a[3] = -1.0
        elif self.task_stage == "pick_grasp" and self.force_pick_grasp_gripper:
            # Stage 2 should learn the lift/carry motion, not whether to keep
            # the gripper closed. Force closing from the start so stochastic
            # policy noise cannot reopen the gripper while carrying.
            a[3] = -1.0
        elif self.task_stage == "pick_align":
            a[3] = 1.0

        # All actuators are now position actuators — accumulate uniformly
        self._ctrl_target += a * self._delta_scale
        if self.debug_step_logging:
            print(f"[step] 2. _ctrl_target(before clip): base_pos={self._ctrl_target[0]:.6f}, lift={self._ctrl_target[1]:.6f}, arm={self._ctrl_target[2]:.6f}, gripper={self._ctrl_target[3]:.6f}")

        low, high = self.model.actuator_ctrlrange.T
        self._ctrl_target = np.clip(self._ctrl_target, low, high)

        if self.debug_step_logging:
            print(f"[step] 1. a (after clip/override): base={a[0]:.6f}, lift={a[1]:.6f}, arm={a[2]:.6f}, gripper={a[3]:.6f}")
            print(f"[step] 2. _ctrl_target: base_pos={self._ctrl_target[0]:.6f}, lift={self._ctrl_target[1]:.6f}, arm={self._ctrl_target[2]:.6f}, gripper={self._ctrl_target[3]:.6f}")

        # alpha=1.0 means ctrl tracks _ctrl_target directly (no lag).
        # The position actuators already have their own PD damping (gainprm/biasprm
        # in stretch.xml) so they are stable without an extra low-pass filter.
        # Keeping alpha < 1 here would cause demo dynamics to diverge from what
        # the RL policy expects, and wastes steps ramping up at episode start.
        # alpha = 1.0
        # self.data.ctrl[:] = (1 - alpha) * self.data.ctrl[:] + alpha * self._ctrl_target
        self.data.ctrl[:] = self._ctrl_target

        mujoco.mj_step(self.model, self.data, nstep=self.frame_skip)
        if self.curriculum_goal_literals:
            gripper_closed = self._is_gripper_closed()
            gripper_open = bool(
                float(self.data.qpos[IDX_GRIPPER])
                >= self.PLACE_RELEASE_GRIPPER_OPEN_QPOS_THRESHOLD
            )
            if self._attached_obj_id is None and gripper_closed:
                contacted_obj_id = self._contact_grasped_object_id()
                if contacted_obj_id is not None:
                    self._attached_obj_id = contacted_obj_id
                    self._move_align_object_attached = True
                    self._pick_grasp_gripper_latched = True
                    self._set_object_attachment_active(False)
            elif self._attached_obj_id is not None and gripper_open:
                self._attached_obj_id = None
                self._move_align_object_attached = False
                self._pick_grasp_gripper_latched = False
                self._set_object_attachment_active(False)

            if self._move_align_object_attached:
                self._sync_move_align_object_to_gripper()
        elif self.task_stage == "pick_grasp":
            self._update_pick_grasp_attachment()
            if self.force_pick_grasp_gripper:
                self._force_gripper_closed()
        if self.task_stage in ("place_release", "place_sequence") and self._move_align_object_attached:
            gripper_open = float(self.data.qpos[IDX_GRIPPER]) >= self.PLACE_RELEASE_GRIPPER_OPEN_QPOS_THRESHOLD
            if gripper_open:
                self._move_align_object_attached = False
                self._attached_obj_id = None
                self._set_object_attachment_active(False)
        if (
            not self.curriculum_goal_literals
            and self.task_stage in ("place_move_align", "pick_grasp", "place_release", "place_sequence")
        ):
            self._sync_move_align_object_to_gripper()
        # mujoco.mj_forward(self.model, self.data)

        # ── Robot pose vs goal pose debug ──────────────────────────────────
        if self.debug_step_logging:
            _qp = self.data.qpos
            _arm_now = _qp[IDX_ARM_L0] + _qp[IDX_ARM_L1] + _qp[IDX_ARM_L2] + _qp[IDX_ARM_L3]
            print(f"[step] 3. robot_qpos : base={_qp[IDX_BASE_X]:.4f}, lift={_qp[IDX_LIFT]:.4f}, "
                  f"arm={_arm_now:.4f}, gripper={_qp[IDX_GRIPPER]:.4f}")
            if hasattr(self, '_goal_qpos'):
                _gq = self._goal_qpos
                _arm_goal = _gq[IDX_ARM_L0] + _gq[IDX_ARM_L1] + _gq[IDX_ARM_L2] + _gq[IDX_ARM_L3]
                print(f"[step] 4. goal_qpos  : base={_gq[IDX_BASE_X]:.4f}, lift={_gq[IDX_LIFT]:.4f}, "
                      f"arm={_arm_goal:.4f}, gripper={_gq[IDX_GRIPPER]:.4f}")
                print(f"[step] 5. delta      : base={_gq[IDX_BASE_X]-_qp[IDX_BASE_X]:+.4f}, "
                      f"lift={_gq[IDX_LIFT]-_qp[IDX_LIFT]:+.4f}, "
                      f"arm={_arm_goal-_arm_now:+.4f}, "
                      f"gripper={_gq[IDX_GRIPPER]-_qp[IDX_GRIPPER]:+.4f}")
        # ───────────────────────────────────────────────────────────────────

       # self.do_simulation(np.clip(self._ctrl, low, high), self.frame_skip)  # take action
        
       
        # self.data.qpos[IDX_WRIST_YAW] = 0.0
        # self.data.qpos[IDX_WRIST_PITCH] = 0.0
        # self.data.qpos[IDX_WRIST_ROLL] = 0.0
        # self.data.qpos[IDX_GRIPPER] = 0.05
        # mujoco.mj_forward(self.model, self.data)
        
        if self.render_mode == "human":
            self.render()
            # This prints every step when render_mode=="human"
            # print(f"[RENDER] Step {self.data.time:.2f}s - Rendering frame")  # Debug print

        full_obs = self._get_obs()
        
        # Extract current observation (first half of full_obs)
        obs_dim = self.ROBOT_FEATS + self.MAX_OBJECTS * self.OBJ_FEATS
        current_obs = full_obs[:obs_dim]  # ONLY current state
        # goal_obs    = full_obs[obs_dim:] # for (testing1)
        
        # Extract first object's position from current observation
        # Object state format: [x, y, z, qw, qx, qy, qz] (position-first)
        slot = self._slot_of_obj(self.target_obj_id)
        base = self.ROBOT_FEATS + slot * self.OBJ_FEATS
        # obj_x = current_obs[base + 0]  # Not used for success check
        # obj_y = current_obs[base + 1]  # Not used for success check
        # obj_z = current_obs[base + 2]  # Not used for success check
        is_grasped = current_obs[self.ROBOT_FEATS - 1]  # is_grasped is last robot feature
        # base_x = current_obs[0]      # robot base_x (testing1)
        # goal_base_x = goal_obs[0]    # goal base_x  (testing1)
        
        # obj_pos = np.array([obj_x, obj_y, obj_z])  # Removed: using fresh obj_pos_wc instead

        success, info = self._compute_stage_success_info()
        r = float(success)
        lift_qpos = float(self.data.qpos[IDX_LIFT])
        goal_lift_qpos = float(self._goal_qpos[IDX_LIFT]) if hasattr(self, "_goal_qpos") else np.nan

        info.update({
            "lift_qpos": lift_qpos,
            "goal_lift_qpos": goal_lift_qpos,
            "lift_error": float(goal_lift_qpos - lift_qpos),
            "task_stage": self.task_stage,
        })
        terminated = self._curriculum_success_is_terminal(success)
        info["terminated_on_curriculum_success"] = terminated
        truncated = False
        # ---------------------------------------(align gripper to object)-------------------------------------
        #---------------------------------------(testing1)-------------------------------------
        # X_TOL = 0.05                 # (testing1)
        # success = bool(abs(base_x - goal_base_x) < X_TOL) # (testing1)
        # r = float(success) # (testing1)
        # info = {"success": success, "base_x": float(base_x), "goal_base_x": float(goal_base_x)} # (testing1)
        # terminated = False # (testing1)
        # truncated = False  # (testing1)

        # --------update lift streak (is_grasped is 0/1) (testing2)-----------------------------------
        # --- lift streak (anti-bounce) ---
        # LIFT_THRESH = 0.85
        # if obj_pos[2] > LIFT_THRESH:
        #     self._lift_streak += 1
        # else:
        #     self._lift_streak = 0

        # stable_lift = (self._lift_streak >= self._lift_streak_required)

        # # Phase 1: only require stable lift
        # success = bool(stable_lift)

        # # Phase 2: stable lift + grasp
        # # success = bool(stable_lift and (is_grasped > 0.5))

        # r = float(success)

        # info = {
        #     "success": success,
        #     "obj_pos": obj_pos,
        #     "is_grasped": float(is_grasped),
        #     "lift_streak": int(self._lift_streak),
        #     "stable_lift": bool(stable_lift),
        # }
        # terminated = False
        # truncated = False
        
        #---------------------------------------(testing2)-------------------------------------
        #---------------------------------------(pick task)-------------------------------------
        # Use fresh object position from simulation (after mj_step)
        # obj_pos_wc = self.get_body_com(f"object{self.target_obj_id}").copy()
        
        # LIFT_THRESH = 0.85  # 10cm above table (table at 0.72m, objects start at 0.75m)
        
        # # Success = object lifted AND grasped by robot
        # success = bool(
        #     (obj_pos_wc[2] > LIFT_THRESH) and  # Object height check
        #     (is_grasped > 0.5)                   # Grasp check (both fingers touching)
        # )

        # Historical Single-Goal CRL pattern: terminate only at max_episode_steps.
        # terminated = False
        # truncated = False

        # r = float(success)

        # info = {
        #     "success": success,
        #     "obj_pos": obj_pos_wc,  # Report fresh position
        #     "obj_height": float(obj_pos_wc[2]),
        #     "is_grasped": float(is_grasped),
        # }
        #---------------------------------------(pick task)-------------------------------------

        return full_obs, r, terminated, truncated, info

    def _finger_collision_geom_ids(self, side):
        """Return collision geoms on one complete finger assembly."""
        side = str(side).lower()
        if side not in {"left", "right"}:
            raise ValueError(f"Unsupported finger side: {side!r}")

        geom_ids = set()
        for geom_id in range(self.model.ngeom):
            body_id = int(self.model.geom_bodyid[geom_id])
            body_names = []
            while body_id > 0:
                body_name = mujoco.mj_id2name(
                    self.model, mujoco.mjtObj.mjOBJ_BODY, body_id
                )
                body_names.append((body_name or "").lower())
                body_id = int(self.model.body_parentid[body_id])

            belongs_to_side = any(
                side in name and ("finger" in name or "rubber_tip" in name)
                for name in body_names
            )
            can_collide = bool(
                self.model.geom_contype[geom_id]
                or self.model.geom_conaffinity[geom_id]
            )
            if belongs_to_side and can_collide:
                geom_ids.add(int(geom_id))
        return frozenset(geom_ids)

    def _finger_contact_sides(self, obj_id=None):
        """Report target-object contact with each complete finger assembly."""
        obj_id = self.target_obj_id if obj_id is None else int(obj_id)
        object_geom_id = self.object_geom_ids.get(obj_id, None)
        if object_geom_id is None:
            return False, False

        left_touch = False
        right_touch = False
        for index in range(self.data.ncon):
            contact = self.data.contact[index]
            geom1, geom2 = int(contact.geom1), int(contact.geom2)
            if geom1 != object_geom_id and geom2 != object_geom_id:
                continue
            finger_geom = geom2 if geom1 == object_geom_id else geom1
            left_touch = left_touch or finger_geom in self.left_finger_geom_ids
            right_touch = right_touch or finger_geom in self.right_finger_geom_ids
            if left_touch and right_touch:
                break
        return bool(left_touch), bool(right_touch)

    def _get_grasp_flag(self, obj_id=None) -> float:
        obj_id = self.target_obj_id if obj_id is None else int(obj_id)
        if self._is_object_attachment_active() and (
            self._attached_obj_id is None or self._attached_obj_id == obj_id
        ):
            return 1.0

        left_touch, right_touch = self._finger_contact_sides(obj_id)
        return float(left_touch and right_touch)

    def _contact_grasped_object_id(self):
        """Return the object touched by both fingers, if there is one."""
        for obj_id in self.objects:
            if self._get_grasp_flag(obj_id=obj_id) > 0.5:
                return obj_id
        return None

    def _safe_render(self, n=1):
    # In launchpad/acme actor workers, self.spec is often None -> render() asserts.
        if getattr(self, "spec", None) is None:
            return
        for _ in range(n):
            try:
                self.render()
            except AssertionError:
                return
        
    def _site_quat(self, site_name: str) -> np.ndarray:
            sid = self.model.site(site_name).id
            mat = self.data.site_xmat[sid].copy()          # (9,) 3*3
            quat = np.zeros(4, dtype=np.float64)
            mujoco.mju_mat2Quat(quat, mat)                 # mat is 9 floats
            return quat

    def get_contextual_diagnostics(self, paths, contexts):
        """
        Called by ContextualEnv.get_diagnostics() after each epoch.

        Roboverse reads state_observation/state_desired_goal from path observations
        and recomputes metrics from scratch. We cannot do the same because this is
        an image-based env (use_image=True): path observations only contain
        image_observation/image_desired_goal, not state vectors.

        Instead we read the pre-computed values from env_infos stored during step(),
        and also add an EE-to-object distance metric (equivalent to roboverse's
        distance metrics). The format matches roboverse exactly:
          - state_desired_goal/final/<metric>: last-step value per episode
          - state_desired_goal/<metric>:       all-step average across episodes
        """
        from collections import OrderedDict
        from multiworld.envs.env_util import create_stats_ordered_dict

        diagnostics = OrderedDict()
        goal_key = 'state_desired_goal'

        # success/boolean flags and scalar distances from env_infos
        # 'ee_to_obj_distance' = sqrt(dx^2 + dy^2), analogous to roboverse distance metrics
        if self.curriculum_goal_literals:
            scalar_metrics = {
                "curriculum_goal_success": "curriculum_goal_success",
            }
            for literal in self.curriculum_goal_literals:
                literal_key = self._curriculum_literal_key(literal)
                scalar_metrics[f"curriculum_goal_{literal_key}"] = (
                    f"curriculum_goal/{literal_key}"
                )
            distance_metrics = {}
            xy_distance_source = ("dx", "dy")
            xy_distance_name = "ee_to_obj_distance"
        elif self.task_stage == "place_move_align":
            scalar_metrics = {
                'success': 'move_align_success',
                'object_container_x_aligned': 'object_container_x_aligned',
                'object_container_y_aligned': 'object_container_y_aligned',
                'object_container_xy_aligned': 'object_container_xy_aligned',
                'held_height': 'held_height',
                'holding_success': 'holding_success',
                'gripper_closed': 'gripper_closed',
            }
            distance_metrics = {
                'object_container_dx': 'object_container_dx',
                'object_container_dy': 'object_container_dy',
                'object_container_dz': 'object_container_dz',
            }
            xy_distance_source = ('object_container_dx', 'object_container_dy')
            xy_distance_name = 'object_to_container_xy_distance'
        elif self.task_stage in ("place_release", "place_sequence"):
            success_metric = (
                "place_sequence_success"
                if self.task_stage == "place_sequence"
                else "place_release_success"
            )
            scalar_metrics = {
                'success': success_metric,
                'object_container_x_aligned': 'object_container_x_aligned',
                'object_container_y_aligned': 'object_container_y_aligned',
                'object_container_xy_aligned': 'object_container_xy_aligned',
                'placed_height': 'placed_height',
                'holding_success': 'holding_success',
                'gripper_open': 'gripper_open',
                'gripper_closed': 'gripper_closed',
            }
            distance_metrics = {
                'object_container_dx': 'object_container_dx',
                'object_container_dy': 'object_container_dy',
                'object_container_dz': 'object_container_dz',
            }
            xy_distance_source = ('object_container_dx', 'object_container_dy')
            xy_distance_name = 'object_to_container_xy_distance'
        elif self.task_stage == "pick_grasp":
            scalar_metrics = {
                'success': 'pick_grasp_success',
                'object_lifted': 'object_lifted',
                'holding_success': 'holding_success',
                'gripper_closed': 'gripper_closed',
            }
            distance_metrics = {
                'dx': 'dx',
                'dy': 'dy',
                'dz': 'dz',
                'object_height': 'object_height',
            }
            xy_distance_source = ('dx', 'dy')
            xy_distance_name = 'ee_to_obj_distance'
        elif self.task_stage == "sequence_pick_place":
            scalar_metrics = {
                'success': 'sequence_pick_place_success',
                'moved_objects_in_container': 'moved_objects_in_container',
                'moved_objects_placed_height': 'moved_objects_placed_height',
                'static_objects_valid': 'static_objects_valid',
                'static_objects_outside_container': 'static_objects_outside_container',
                'static_objects_on_table': 'static_objects_on_table',
                'handempty_success': 'handempty_success',
                'holding_success': 'holding_success',
                'gripper_open': 'gripper_open',
                'gripper_closed': 'gripper_closed',
            }
            distance_metrics = {
                'moved_object_to_container_xy_distance': 'moved_object_to_container_xy_distance',
                'static_object_to_container_xy_distance': 'static_object_to_container_xy_distance',
            }
            xy_distance_source = (
                'moved_object_to_container_xy_distance',
                'static_object_to_container_xy_distance',
            )
            xy_distance_name = 'sequence_object_to_container_xy_distance'
        else:
            scalar_metrics = {
                'success':           'align_success',
                'x_aligned':         'x_aligned',
                'in_front':          'in_front',
                'z_aligned':         'z_aligned',
                'relaxed_align_success': 'relaxed_align_success',
                'relaxed_x_aligned': 'relaxed_x_aligned',
                'relaxed_in_front': 'relaxed_in_front',
                'relaxed_z_aligned': 'relaxed_z_aligned',
            }
            distance_metrics = {
                'dx':  'dx',
                'dy':  'dy',
                'dz':  'dz',
                'target_dz_error': 'target_dz_error',
            }
            xy_distance_source = ('dx', 'dy')
            xy_distance_name = 'ee_to_obj_distance'
        lift_metrics = {
            'lift_qpos':       'lift_qpos',
            'goal_lift_qpos':  'goal_lift_qpos',
            'lift_error':      'lift_error',
        }
        metric_keys = list(scalar_metrics) + list(distance_metrics) + list(lift_metrics)

        final_vals = {k: [] for k in metric_keys + [xy_distance_name]}
        all_vals   = {k: [] for k in metric_keys + [xy_distance_name]}
        action_metrics = {
            0: 'base',
            1: 'lift',
            2: 'arm',
            3: 'gripper',
        }
        action_vals = {name: [] for name in action_metrics.values()}
        final_action_vals = {name: [] for name in action_metrics.values()}

        for path in paths:
            env_infos = path.get('env_infos', [])
            if not env_infos:
                continue
            for info in env_infos:
                for k in metric_keys:
                    if k in info:
                        all_vals[k].append(float(info[k]))
                x_key, y_key = xy_distance_source
                if self.task_stage == "sequence_pick_place":
                    if x_key in info and np.isfinite(float(info[x_key])):
                        all_vals[xy_distance_name].append(float(info[x_key]))
                elif x_key in info and y_key in info:
                    dist = float(np.sqrt(info[x_key]**2 + info[y_key]**2))
                    all_vals[xy_distance_name].append(dist)

            last = env_infos[-1]
            for k in metric_keys:
                if k in last:
                    final_vals[k].append(float(last[k]))
            x_key, y_key = xy_distance_source
            if self.task_stage == "sequence_pick_place":
                if x_key in last and np.isfinite(float(last[x_key])):
                    final_vals[xy_distance_name].append(float(last[x_key]))
            elif x_key in last and y_key in last:
                final_vals[xy_distance_name].append(
                    float(np.sqrt(last[x_key]**2 + last[y_key]**2)))

            actions = np.asarray(path.get('actions', []), dtype=np.float64)
            if actions.ndim == 2 and actions.shape[0] > 0:
                for action_idx, name in action_metrics.items():
                    if actions.shape[1] > action_idx:
                        action_vals[name].extend(actions[:, action_idx].tolist())
                        final_action_vals[name].append(float(actions[-1, action_idx]))

        # Report final-step success/flag metrics
        for info_key, display_name in scalar_metrics.items():
            if final_vals[info_key]:
                diagnostics.update(create_stats_ordered_dict(
                    goal_key + f'/final/{display_name}',
                    np.array(final_vals[info_key])))
            if all_vals[info_key]:
                diagnostics.update(create_stats_ordered_dict(
                    goal_key + f'/{display_name}',
                    np.array(all_vals[info_key])))

        # Report final-step distance metrics (dx, dy, ee_to_obj_distance)
        for info_key, display_name in distance_metrics.items():
            if final_vals[info_key]:
                diagnostics.update(create_stats_ordered_dict(
                    goal_key + f'/final/{display_name}_distance',
                    np.array(final_vals[info_key])))
            if all_vals[info_key]:
                diagnostics.update(create_stats_ordered_dict(
                    goal_key + f'/{display_name}_distance',
                    np.array(all_vals[info_key])))

        if final_vals[xy_distance_name]:
            diagnostics.update(create_stats_ordered_dict(
                goal_key + f'/final/{xy_distance_name}',
                np.array(final_vals[xy_distance_name])))
        if all_vals[xy_distance_name]:
            diagnostics.update(create_stats_ordered_dict(
                goal_key + f'/{xy_distance_name}',
                np.array(all_vals[xy_distance_name])))

        for info_key, display_name in lift_metrics.items():
            if final_vals[info_key]:
                diagnostics.update(create_stats_ordered_dict(
                    goal_key + f'/final/{display_name}',
                    np.array(final_vals[info_key])))
            if all_vals[info_key]:
                diagnostics.update(create_stats_ordered_dict(
                    goal_key + f'/{display_name}',
                    np.array(all_vals[info_key])))

        for name in action_metrics.values():
            if action_vals[name]:
                diagnostics.update(create_stats_ordered_dict(
                    f'actions/{name}',
                    np.array(action_vals[name])))
            if final_action_vals[name]:
                diagnostics.update(create_stats_ordered_dict(
                    f'actions/{name} final',
                    np.array(final_action_vals[name])))

        return diagnostics

# -------------------------pick task-----------------------------------------------------------------
    # def _compute_goal_with_ik(self, obj_id, obj_x, obj_y, obj_z_goal):
    #     """Compute goal observation using IK solver to place end-effector at target object position."""
    #     # 1. Save state
    #     qpos0 = self.data.qpos.copy()
    #     qvel0 = self.data.qvel.copy()
        
    #     # 2. Set mocap target
    #     mocap_id = int(self.model.body_mocapid[
    #         mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, "target0")
    #     ])

    #     self.data.mocap_pos[mocap_id] = np.array([obj_x, obj_y, obj_z_goal]) # move the mocap body to the target position
    #     self.data.mocap_quat[mocap_id] = self.ee_quat_ref.copy() # set the mocap orientation to the reference end-effector orientation
    #     mujoco.mj_forward(self.model, self.data)
        
    #     # 3. Update IK and solve
    #     self.ik.update_configuration(self.data.qpos)
    #     success = self.ik.converge_ik(dt=0.01)  # move te ee to the target position

    #     # Apply solution
    #     self.data.qpos[:] = self.ik.configuration.q
    #     mujoco.mj_forward(self.model, self.data)

    #     # Check actual error
    #     ee_site_id = self.model.site("ee_site").id
    #     ee_pos = self.data.site_xpos[ee_site_id].copy()
    #     target_pos = self.data.mocap_pos[mocap_id].copy()
    #     ik_error = np.linalg.norm(target_pos - ee_pos)

    #     print(f"[IK] MinkIK success={success}, actual EE error={ik_error:.6f}m")

    #     # 4. Check BOTH conditions: IK convergence AND actual error
    #     IK_ERROR_THRESHOLD = 0.01  # 1cm tolerance
        
    #     if not success or ik_error > IK_ERROR_THRESHOLD:
    #         # IK failed OR error too large
    #         if not success:
    #             print(f"[IK] REJECTED - IK did not converge")
    #         if ik_error > IK_ERROR_THRESHOLD:
    #             print(f"[IK] REJECTED - error {ik_error:.4f}m > {IK_ERROR_THRESHOLD}m")
            
    #         # 5. Resample if failed - sample from ENTIRE table
    #         self.set_state(qpos0, qvel0)
    #         # self.data.mocap_pos[:] = mocap_pos0
    #         mujoco.mj_forward(self.model, self.data)
            
    #         # Resample from entire table workspace
    #         TABLE_X_CENTER = 0.0
    #         TABLE_Y_CENTER = -0.55
    #         TABLE_X_HALF   = 0.3
    #         TABLE_Y_HALF   = 0.1
            
    #         obj_xy_new = self.np_random.uniform(
    #             low=np.array([TABLE_X_CENTER - TABLE_X_HALF, TABLE_Y_CENTER - TABLE_Y_HALF]),
    #             high=np.array([TABLE_X_CENTER + TABLE_X_HALF, TABLE_Y_CENTER + TABLE_Y_HALF]),
    #         )
    #         obj_x_new = obj_xy_new[0]
    #         obj_y_new = obj_xy_new[1]
            
    #         if not hasattr(self, '_ik_attempts'):
    #             self._ik_attempts = 0
    #         self._ik_attempts += 1
            
    #         print(f"[IK] Retry attempt {self._ik_attempts} with new position ({obj_x_new:.3f}, {obj_y_new:.3f})")
    #         result = self._compute_goal_with_ik(obj_id, obj_x_new, obj_y_new, obj_z_goal)
    #         self._ik_attempts = 0
    #         return result

    #     # If we reach here: IK succeeded AND error is acceptable
    #     print(f"[IK] ACCEPTED - success={success}, error={ik_error:.6f}m")
    #     self._ik_attempts = 0  # Reset on success

    #     self._last_successful_ik_qpos = self.data.qpos.copy()  # Cache successful IK solution
    #     print("[IK] Cached successful IK solution for future fallbacks")

    #     # Continue with goal generation (no need to re-apply IK solution)
        
    #     # 6. Move object to goal position
    #     obj_qpos_start = IDX_OBJ_X + obj_id * 7
    #     self.data.qpos[obj_qpos_start + 0] = obj_x
    #     self.data.qpos[obj_qpos_start + 1] = obj_y
    #     self.data.qpos[obj_qpos_start + 2] = obj_z_goal

    #     # 7. Enforce wrist orientation
    #     self.data.qpos[IDX_WRIST_YAW] = 0.0
    #     self.data.qpos[IDX_WRIST_PITCH] = 0.0
    #     self.data.qpos[IDX_WRIST_ROLL] = 0.0
        
    #     # Close gripper
    #     # self.data.qpos[IDX_GRIPPER] = -0.1
    #     mujoco.mj_forward(self.model, self.data)

    #     # 8. Get observation (unnormalized - will be normalized when used)
    #     goal_obs = self._get_obs_internal()
    #     goal_obs[self.ROBOT_FEATS - 1] = 1.0  # Force is_grasped flag
        
    #     # Debug output
    #     ee_pos_final = self.data.site_xpos[ee_site_id].copy()
    #     print("=== IK Debug ===")
    #     print(f"Target (mocap) pos : {target_pos}")
    #     print(f"Gripper (EE) pos   : {ee_pos_final}")
    #     print(f"EE error (L2)      : {np.linalg.norm(target_pos - ee_pos_final):.6f}m")
    #     print("================")

    #     print("=== IK GOAL OBS (unnormalized) ===")
    #     print("shape:", goal_obs.shape)
    #     print("Robot state:", goal_obs[:self.ROBOT_FEATS])
    #     print("ee_site pos:", self.data.site_xpos[self.model.site("ee_site").id])
    #     print("===================")

    #     # 9. Restore state
    #     self.set_state(qpos0, qvel0)
    #     mujoco.mj_forward(self.model, self.data)

    #     return goal_obs

# -------------------------pick task---------------------------------------------------------------
# -----------------------align gripper to object with IK-------------------------------------------
    def _compute_goal_with_ik(self, obj_id, obj_x, obj_y, obj_z_goal):
        """Compute goal observation using IK solver to place end-effector at target object position."""
        # 1. Save state
        qpos0 = self.data.qpos.copy()
        qvel0 = self.data.qvel.copy()
        
        # 2a. IMPORTANT: Move object to target position (obj_x, obj_y, obj_z_goal)
        # This is critical when IK retry samples a new position - object must match
        obj_qpos_start = IDX_OBJ_X + obj_id * 7
        self.data.qpos[obj_qpos_start + 0] = obj_x       # x position
        self.data.qpos[obj_qpos_start + 1] = obj_y       # y position
        self.data.qpos[obj_qpos_start + 2] = obj_z_goal  # z position
        # Keep quaternion (indices 3-6) unchanged - object doesn't rotate
        
        # 2b. Set mocap target inside the same alignment region used by
        # pddl_predicates.check_alignment(): centered in the Y margin and at
        # the desired Z clearance above the object.
        APPROACH_OFFSET_Y = ALIGNMENT_FRONT_MARGIN / 2.0
        target_x = obj_x
        target_y = obj_y + APPROACH_OFFSET_Y
        target_z = obj_z_goal + ALIGNMENT_Z_OFFSET
        
        mocap_id = int(self.model.body_mocapid[
            mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, "target0")
        ])

        self.data.mocap_pos[mocap_id] = np.array([target_x, target_y, target_z])
        self.data.mocap_quat[mocap_id] = self.ee_quat_ref.copy()
        mujoco.mj_forward(self.model, self.data)
        
        # 3. Update IK and solve
        self.ik.update_configuration(self.data.qpos)
        success = self.ik.converge_ik(dt=0.01)  # move te ee to the target position

        # Apply solution
        self.data.qpos[:] = self.ik.configuration.q
        mujoco.mj_forward(self.model, self.data)

        # Check actual error
        ee_site_id = self.model.site("ee_site").id
        ee_pos = self.data.site_xpos[ee_site_id].copy()
        target_pos = self.data.mocap_pos[mocap_id].copy()
        ik_error = np.linalg.norm(target_pos - ee_pos)

        print(f"[IK] MinkIK success={success}, actual EE error={ik_error:.6f}m")

        # 4. Check BOTH conditions: IK convergence AND actual error
        IK_ERROR_THRESHOLD = 0.01  # 1cm tolerance
        
        if not success or ik_error > IK_ERROR_THRESHOLD:
            # IK failed OR error too large
            if not success:
                print(f"[IK] REJECTED - IK did not converge")
            if ik_error > IK_ERROR_THRESHOLD:
                print(f"[IK] REJECTED - error {ik_error:.4f}m > {IK_ERROR_THRESHOLD}m")
            
            # 5. Resample if failed - sample from ENTIRE table
            self.set_state(qpos0, qvel0)
            # self.data.mocap_pos[:] = mocap_pos0
            mujoco.mj_forward(self.model, self.data)
            
            # Resample from entire table workspace
            TABLE_X_CENTER = 0.0
            TABLE_Y_CENTER = -0.55
            TABLE_X_HALF   = 0.3
            TABLE_Y_HALF   = 0.1
            
            obj_xy_new = self.np_random.uniform(
                low=np.array([TABLE_X_CENTER - TABLE_X_HALF, TABLE_Y_CENTER - TABLE_Y_HALF]),
                high=np.array([TABLE_X_CENTER + TABLE_X_HALF, TABLE_Y_CENTER + TABLE_Y_HALF]),
            )
            obj_x_new = obj_xy_new[0]
            obj_y_new = obj_xy_new[1]
            
            if not hasattr(self, '_ik_attempts'):
                self._ik_attempts = 0
            self._ik_attempts += 1
            
            print(f"[IK] Retry attempt {self._ik_attempts} with new position ({obj_x_new:.3f}, {obj_y_new:.3f})")
            
            # CRITICAL FIX: If we resample the object position for the goal, we MUST update the 
            # environment's object position to match! Otherwise goal object != obs object.
            # qpos0 is the saved state that we will restore to at the end.
            # We need to update qpos0 with the new object position so that when we restore,
            # the object moves to the valid position.
            obj_qpos_start = IDX_OBJ_X + obj_id * 7
            qpos0[obj_qpos_start + 0] = obj_x_new
            qpos0[obj_qpos_start + 1] = obj_y_new
            
            # Also update the current simulation state before recursive call, 
            # so the recursive call starts with the correct object pos
            self.data.qpos[obj_qpos_start + 0] = obj_x_new
            self.data.qpos[obj_qpos_start + 1] = obj_y_new
            
            result = self._compute_goal_with_ik(obj_id, obj_x_new, obj_y_new, obj_z_goal)
            self._ik_attempts = 0
            return result

        # If we reach here: IK succeeded AND error is acceptable
        print(f"[IK] ACCEPTED - success={success}, error={ik_error:.6f}m")
        self._ik_attempts = 0  # Reset on success

        self._last_successful_ik_qpos = self.data.qpos.copy()  # Cache successful IK solution
        print("[IK] Cached successful IK solution for future fallbacks")

        # Continue with goal generation (no need to re-apply IK solution)
        
        # 6. Keep object at ORIGINAL position (not lifted) - goal is pre-grasp alignment
        obj_qpos_start = IDX_OBJ_X + obj_id * 7
        # Object stays at original table position - DO NOT move it
        # (qpos already has object at starting position from reset)

        # 7. Enforce wrist orientation and gripper opening
        # IMPORTANT: Do this AFTER IK solution is applied (line 743-745)
        self.data.qpos[IDX_WRIST_YAW] = 0.0
        self.data.qpos[IDX_WRIST_PITCH] = 0.0
        self.data.qpos[IDX_WRIST_ROLL] = 0.0
        
        # Keep gripper FULLY OPEN (not grasped yet, pre-grasp position)
        # Gripper slide range: [-0.02, 0.04]
        gripper_slide_open = self._obs_robot_high[3]  # 0.04 (max opening)
        self.data.qpos[IDX_GRIPPER] = gripper_slide_open
        
        # Finger joints are coupled to gripper slide via equality constraint:
        # finger_pos = 10 * gripper_slide (from polycoef="0 10 0 0 0" in XML)
        # When gripper_slide = 0.04, fingers should be at 0.4
        # Finger range: [-0.6, 0.6]
        finger_open_pos = 10.0 * gripper_slide_open  # 0.4 when slide = 0.04
        self.data.qpos[IDX_GRIPPER_LEFT] = finger_open_pos    # Open left finger
        self.data.qpos[IDX_GRIPPER_RIGHT] = finger_open_pos   # Open right finger
        
        # Forward kinematics to update the visual state with open gripper
        mujoco.mj_forward(self.model, self.data)

        # 8. Get observation (unnormalized - will be normalized when used)
        goal_obs = self._get_obs_internal()
        # is_grasped = 0.0 (not grasping yet, just aligned in front)
        goal_obs[self.ROBOT_FEATS - 1] = 0.0
        
        # Debug output
        ee_pos_final = self.data.site_xpos[ee_site_id].copy()
        print("=== IK DEBUG ===")
        print(f"Target (mocap) pos : {target_pos}")
        print(f"Gripper (EE) pos   : {ee_pos_final}")
        print(f"EE error (L2)      : {np.linalg.norm(target_pos - ee_pos_final):.6f}m")
        print("================")

        print("=== IK GOAL OBS (unnormalized) ===")
        print("shape:", goal_obs.shape)
        print(goal_obs)
        print("ee_site pos:", self.data.site_xpos[self.model.site("ee_site").id])
        print("===================================")
        
        # Normalize and print for debugging
        goal_obs_normalized = self._normalize_obs(goal_obs)
        print("=== IK GOAL OBS (normalized) ===")
        print("shape:", goal_obs_normalized.shape)
        print(goal_obs_normalized)
        print("Value range: [{:.3f}, {:.3f}]".format(goal_obs_normalized.min(), goal_obs_normalized.max()))
        print("=================================")

        # Store goal qpos for image rendering (before restoring state)
        self._goal_qpos = self.data.qpos.copy()
        self._goal_qvel = self.data.qvel.copy()
        # Store mocap position for goal rendering (red dot should stay with object)
        self._goal_mocap_pos = self.data.mocap_pos[mocap_id].copy()

        # 9. Restore state
        self.set_state(qpos0, qvel0)
        mujoco.mj_forward(self.model, self.data)

        return goal_obs
# -----------------------align gripper to object with IK-------------------------------------------
