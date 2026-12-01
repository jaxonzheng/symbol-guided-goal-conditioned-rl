"""Live MuJoCo to PDDL symbolic-state conversion."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, Iterable, List, Optional, Set, Tuple

from pddl_modules.pddl_predicate_evaluator import (
    MuJoCoPredicateEvaluator,
    unwrap_env,
)


@dataclass
class PDDLState:
    """Truth assignment for the six predicates in the curriculum domain."""

    on_table: Set[int] = field(default_factory=set)
    # Kept as aligned for compatibility with older stage-1 code. In the
    # curriculum vocabulary this is (gripper-aligned objectN).
    aligned: Set[int] = field(default_factory=set)
    holding: Set[int] = field(default_factory=set)
    handempty: bool = False
    container_aligned: Set[Tuple[int, int]] = field(default_factory=set)
    in_container: Set[Tuple[int, int]] = field(default_factory=set)

    @property
    def gripper_aligned(self) -> Set[int]:
        return self.aligned

    def __repr__(self):
        return (
            "PDDLState("
            f"on_table={self.on_table}, "
            f"gripper_aligned={self.aligned}, "
            f"holding={self.holding}, "
            f"handempty={self.handempty}, "
            f"container_aligned={self.container_aligned}, "
            f"in_container={self.in_container})"
        )


class PDDLStateManager:
    """Extract and format symbolic state using one predicate evaluator."""

    def __init__(
        self,
        table_x_min: float,
        table_x_max: float,
        table_y_min: float,
        table_y_max: float,
        table_z_min: float,
        table_z_threshold: float,
        finger_geom_ids: Optional[List[int]] = None,
        ee_site_name: str = "ee_site",
        align_distance_threshold: float = 0.05,
        verbose: bool = False,
        predicate_evaluator: Optional[MuJoCoPredicateEvaluator] = None,
        container_ids: Optional[Iterable[int]] = None,
    ):
        self.table_x_min = table_x_min
        self.table_x_max = table_x_max
        self.table_y_min = table_y_min
        self.table_y_max = table_y_max
        self.table_z_min = table_z_min
        self.table_z_threshold = table_z_threshold
        self.finger_geom_ids = finger_geom_ids or []
        self.ee_site_name = ee_site_name
        self.align_distance_threshold = align_distance_threshold
        self.verbose = verbose
        self.predicate_evaluator = predicate_evaluator
        self.container_ids = tuple(
            int(i) for i in ((0,) if container_ids is None else container_ids)
        )

    @classmethod
    def from_env(
        cls,
        env,
        verbose: bool = False,
        container_ids: Optional[Iterable[int]] = None,
    ):
        """Create a manager bound to the live underlying Stretch environment."""
        base_env = unwrap_env(env)
        if container_ids is None:
            container_ids = (0,)
        container_ids = tuple(int(i) for i in container_ids)
        evaluator = MuJoCoPredicateEvaluator(
            base_env,
            object_ids=base_env.objects,
            container_ids=container_ids,
        )

        finger_geom_ids = list(getattr(base_env, "finger_geom_ids", ()))
        if not finger_geom_ids:
            try:
                import mujoco

                finger_geom_ids = [
                    mujoco.mj_name2id(
                        base_env.model,
                        mujoco.mjtObj.mjOBJ_GEOM,
                        "left_finger_geom",
                    ),
                    mujoco.mj_name2id(
                        base_env.model,
                        mujoco.mjtObj.mjOBJ_GEOM,
                        "right_finger_geom",
                    ),
                ]
            except Exception as exc:
                if verbose:
                    print(f"Warning: could not resolve finger geoms: {exc}")
                finger_geom_ids = []

        return cls(
            table_x_min=-float(base_env.TABLE_OBJECT_X_HALF),
            table_x_max=float(base_env.TABLE_OBJECT_X_HALF),
            table_y_min=-0.55 - float(base_env.TABLE_OBJECT_Y_HALF),
            table_y_max=-0.55 + float(base_env.TABLE_OBJECT_Y_HALF),
            table_z_min=float(base_env.TABLE_OBJECT_Z),
            table_z_threshold=float(base_env.TABLE_OBJECT_Z),
            finger_geom_ids=finger_geom_ids,
            ee_site_name="ee_site",
            # Retained for compatibility. Live checks use axis-specific
            # alignment_success_details semantics from the environment.
            align_distance_threshold=0.05,
            verbose=verbose,
            predicate_evaluator=evaluator,
            container_ids=container_ids,
        )

    def extract_state_from_mujoco(
        self,
        model,
        data,
        num_objects: Optional[int] = None,
        object_ids: Optional[List[int]] = None,
        target_obj_id: int = 0,
        container_ids: Optional[Iterable[int]] = None,
    ) -> PDDLState:
        """Extract all true curriculum predicates from the current live state."""
        del model, data, target_obj_id
        if self.predicate_evaluator is None:
            raise RuntimeError(
                "Live predicate extraction requires a manager created with "
                "PDDLStateManager.from_env(env)."
            )

        if object_ids is None:
            if num_objects is None:
                object_ids = list(self.predicate_evaluator.object_ids)
            else:
                object_ids = list(range(num_objects))
        if container_ids is None:
            container_ids = self.container_ids

        state = PDDLState()
        for predicate, args in self.predicate_evaluator.true_facts(
            object_ids=object_ids,
            container_ids=container_ids,
        ):
            if predicate == "on-table":
                state.on_table.add(self.predicate_evaluator.object_id(args[0]))
            elif predicate == "gripper-aligned":
                state.aligned.add(self.predicate_evaluator.object_id(args[0]))
            elif predicate == "holding":
                state.holding.add(self.predicate_evaluator.object_id(args[0]))
            elif predicate == "handempty":
                state.handempty = True
            elif predicate == "aligned":
                state.container_aligned.add((
                    self.predicate_evaluator.object_id(args[0]),
                    self.predicate_evaluator.container_id(args[1]),
                ))
            elif predicate == "in":
                state.in_container.add((
                    self.predicate_evaluator.object_id(args[0]),
                    self.predicate_evaluator.container_id(args[1]),
                ))

        if self.verbose:
            print(f"[PDDLStateManager] Live symbolic state: {state}")
        return state

    def generate_pddl_init(
        self,
        model,
        data,
        num_objects: Optional[int] = None,
        object_ids: Optional[List[int]] = None,
        target_obj_id: int = 0,
        vocabulary: str = "curriculum",
    ) -> str:
        state = self.extract_state_from_mujoco(
            model,
            data,
            num_objects=num_objects,
            object_ids=object_ids,
            target_obj_id=target_obj_id,
        )
        return self.state_to_pddl_init_string(state, vocabulary=vocabulary)

    def state_to_pddl_init_string(
        self,
        state: PDDLState,
        num_objects: Optional[int] = None,
        object_ids: Optional[List[int]] = None,
        vocabulary: str = "curriculum",
    ) -> str:
        """Format a state as facts suitable for a PDDL init section."""
        del num_objects, object_ids
        if vocabulary not in ("curriculum", "legacy"):
            raise ValueError("vocabulary must be 'curriculum' or 'legacy'")

        lines = [
            f"(on-table object{obj_id})"
            for obj_id in sorted(state.on_table)
        ]
        gripper_predicate = (
            "gripper-aligned" if vocabulary == "curriculum" else "aligned"
        )
        lines.extend(
            f"({gripper_predicate} object{obj_id})"
            for obj_id in sorted(state.aligned)
        )
        lines.extend(
            f"(holding object{obj_id})"
            for obj_id in sorted(state.holding)
        )
        if state.handempty:
            lines.append("(handempty)")
        if vocabulary == "curriculum":
            lines.extend(
                f"(aligned object{obj_id} container{container_id})"
                for obj_id, container_id in sorted(state.container_aligned)
            )
            lines.extend(
                f"(in object{obj_id} container{container_id})"
                for obj_id, container_id in sorted(state.in_container)
            )
        return "\n    ".join(lines)

    def predicates_to_pddl_format(
        self,
        state: PDDLState,
        vocabulary: str = "curriculum",
    ) -> Dict[str, List[Tuple[str, ...]]]:
        """Return a structured representation of the state's true atoms."""
        if vocabulary not in ("curriculum", "legacy"):
            raise ValueError("vocabulary must be 'curriculum' or 'legacy'")
        aligned_name = "gripper-aligned" if vocabulary == "curriculum" else "aligned"
        result = {
            "on-table": [
                (f"object{obj_id}",) for obj_id in sorted(state.on_table)
            ],
            aligned_name: [
                (f"object{obj_id}",) for obj_id in sorted(state.aligned)
            ],
            "holding": [
                (f"object{obj_id}",) for obj_id in sorted(state.holding)
            ],
            "handempty": [tuple()] if state.handempty else [],
        }
        if vocabulary == "curriculum":
            result["aligned"] = [
                (f"object{obj_id}", f"container{container_id}")
                for obj_id, container_id in sorted(state.container_aligned)
            ]
            result["in"] = [
                (f"object{obj_id}", f"container{container_id}")
                for obj_id, container_id in sorted(state.in_container)
            ]
        return result

    # Legacy helpers retained for descriptor-generation callers.
    def _is_on_table(self, x: float, y: float, z: float) -> bool:
        return (
            self.table_x_min <= x <= self.table_x_max
            and self.table_y_min <= y <= self.table_y_max
            and z >= self.table_z_threshold
        )

    def get_ee_and_object_positions(self, model, data, num_objects: int = 20):
        import mujoco

        try:
            ee_site_id = model.site(self.ee_site_name).id
            ee_pos = data.site_xpos[ee_site_id]
        except Exception:
            ee_pos = None

        objects = {}
        for obj_id in range(num_objects):
            body_id = mujoco.mj_name2id(
                model, mujoco.mjtObj.mjOBJ_BODY, f"object{obj_id}"
            )
            if body_id >= 0:
                objects[obj_id] = tuple(float(v) for v in data.xpos[body_id])
        return {"ee_pos": ee_pos, "objects": objects}

    def _is_grasped(self, model, data, obj_id: int) -> bool:
        del model, data
        if self.predicate_evaluator is not None:
            return self.predicate_evaluator.evaluate_positive(
                "holding", (f"object{obj_id}",)
            )
        return False


def state_to_dict(state: PDDLState) -> Dict[str, Any]:
    return {
        "on_table": sorted(state.on_table),
        "aligned": sorted(state.aligned),
        "holding": sorted(state.holding),
        "handempty": state.handempty,
        "container_aligned": [list(pair) for pair in sorted(state.container_aligned)],
        "in_container": [list(pair) for pair in sorted(state.in_container)],
    }


def dict_to_state(state_dict: Dict[str, Any]) -> PDDLState:
    return PDDLState(
        on_table=set(state_dict.get("on_table", [])),
        aligned=set(state_dict.get("aligned", [])),
        holding=set(state_dict.get("holding", [])),
        handempty=bool(state_dict.get("handempty", True)),
        container_aligned={
            tuple(pair) for pair in state_dict.get("container_aligned", [])
        },
        in_container={
            tuple(pair) for pair in state_dict.get("in_container", [])
        },
    )
