"""Fixed-dimensional geometric state used by goal-conditioned TD3+BC."""

from dataclasses import dataclass
from typing import Iterable, Sequence

import numpy as np

# These qpos addresses are the controlled Stretch joints documented in
# stretch_env/stretch_pick_env.py. Keeping this offline adapter independent of
# the MuJoCo import lets datasets be inspected on non-rendering machines.
IDX_BASE_X = 0
IDX_LIFT = 3
IDX_ARM_L3 = 4
IDX_ARM_L2 = 5
IDX_ARM_L1 = 6
IDX_ARM_L0 = 7
IDX_GRIPPER = 11


def _unwrap_env(env):
    while hasattr(env, "env"):
        env = env.env
    return env


@dataclass(frozen=True)
class StretchGeometricStateExtractor:
    """Extract `[robot, attachments, objects, container]` in SI units.

    For the two-object curriculum this is 27 dimensions: four controlled robot
    coordinates, two persistent attachment flags, two 7-D free-joint object
    poses, and one 7-D container pose. Actuator targets are deliberately omitted
    because they are not recorded consistently in the demonstrations.
    """

    object_ids: tuple
    object_qpos_addrs: tuple
    container_qpos_addr: int

    @classmethod
    def from_env(cls, env, object_ids: Sequence[int] = None):
        base_env = _unwrap_env(env)
        ids = tuple(base_env.objects if object_ids is None else object_ids)
        object_addrs = tuple(
            base_env._freejoint_qpos_addr(f"object{obj_id}:joint")
            for obj_id in ids
        )
        if any(addr is None for addr in object_addrs):
            raise ValueError(f"Scene is missing one of the requested objects: {ids}")
        container_addr = base_env._freejoint_qpos_addr("container0:joint")
        if container_addr is None:
            raise ValueError("Scene is missing container0:joint")
        return cls(ids, object_addrs, container_addr)

    @property
    def state_dim(self) -> int:
        return 11 + 8 * len(self.object_ids)

    @staticmethod
    def robot_configuration(qpos: np.ndarray) -> np.ndarray:
        return np.asarray(
            [
                qpos[IDX_BASE_X],
                qpos[IDX_LIFT],
                qpos[IDX_ARM_L0]
                + qpos[IDX_ARM_L1]
                + qpos[IDX_ARM_L2]
                + qpos[IDX_ARM_L3],
                qpos[IDX_GRIPPER],
            ],
            dtype=np.float32,
        )

    def from_qpos(
        self,
        qpos: np.ndarray,
        attached_object_ids: Iterable[int] = (),
    ) -> np.ndarray:
        qpos = np.asarray(qpos, dtype=np.float64).reshape(-1)
        robot = self.robot_configuration(qpos)

        attached = set(int(obj_id) for obj_id in attached_object_ids)
        attachment_flags = np.asarray(
            [float(obj_id in attached) for obj_id in self.object_ids],
            dtype=np.float32,
        )

        object_poses = []
        for obj_id, addr in zip(self.object_ids, self.object_qpos_addrs):
            pose = qpos[addr:addr + 7]
            if pose.shape != (7,):
                raise ValueError(f"Incomplete qpos pose for object{obj_id} at {addr}")
            object_poses.append(pose)

        container_pose = qpos[self.container_qpos_addr:self.container_qpos_addr + 7]
        if container_pose.shape != (7,):
            raise ValueError(
                f"Incomplete qpos pose for container0 at {self.container_qpos_addr}"
            )

        state = np.concatenate(
            [robot, attachment_flags, *object_poses, container_pose]
        ).astype(np.float32)
        if state.shape != (self.state_dim,):
            raise AssertionError(
                f"Expected {self.state_dim}-D geometric state, got {state.shape}"
            )
        if not np.all(np.isfinite(state)):
            raise ValueError("Geometric state contains non-finite values")
        return state

    def attached_object_ids_from_env(self, env) -> tuple:
        """Return persistent attachment state, not transient finger contact."""
        base_env = _unwrap_env(env)
        attached = []
        if getattr(base_env, "_move_align_object_attached", False):
            obj_id = getattr(base_env, "_attached_obj_id", None)
            if obj_id is not None and obj_id in self.object_ids:
                attached.append(int(obj_id))

        weld_id = base_env._attachment_weld_id()
        if weld_id >= 0 and base_env.data.eq_active[weld_id] > 0:
            # The current scene weld is explicitly gripper-to-object0.
            if 0 in self.object_ids and 0 not in attached:
                attached.append(0)
        return tuple(attached)

    def from_env_state(self, env) -> np.ndarray:
        base_env = _unwrap_env(env)
        return self.from_qpos(
            base_env.data.qpos,
            attached_object_ids=self.attached_object_ids_from_env(base_env),
        )
