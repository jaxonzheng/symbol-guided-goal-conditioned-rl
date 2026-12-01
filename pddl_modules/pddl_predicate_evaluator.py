"""Authoritative evaluation of curriculum-domain predicates from MuJoCo state."""

from __future__ import annotations

from typing import Iterable, Optional, Sequence, Tuple


CURRICULUM_PREDICATES = (
    "on-table",
    "gripper-aligned",
    "holding",
    "handempty",
    "aligned",
    "in",
)


def unwrap_env(env):
    """Return the underlying MuJoCo environment beneath common wrappers."""
    current = env
    visited = set()
    while id(current) not in visited:
        visited.add(id(current))
        candidate = getattr(current, "unwrapped", None)
        if candidate is not None and candidate is not current:
            current = candidate
            continue
        candidate = getattr(current, "_env", None)
        if candidate is not None and candidate is not current:
            current = candidate
            continue
        candidate = getattr(current, "env", None)
        if candidate is not None and candidate is not current:
            current = candidate
            continue
        break
    return current


def _indexed_name_id(name: str, prefix: str) -> int:
    if not name.startswith(prefix):
        raise ValueError(f"Expected {prefix}<index>, got {name!r}")
    suffix = name[len(prefix):]
    if not suffix.isdigit():
        raise ValueError(f"Expected {prefix}<index>, got {name!r}")
    return int(suffix)


class MuJoCoPredicateEvaluator:
    """Evaluate the six curriculum predicates using environment semantics."""

    def __init__(
        self,
        env,
        object_ids: Optional[Iterable[int]] = None,
        container_ids: Optional[Iterable[int]] = None,
    ):
        self.env = unwrap_env(env)
        if object_ids is None:
            object_ids = getattr(self.env, "objects", ())
        self.object_ids = tuple(int(i) for i in object_ids)
        self.container_ids = tuple(
            int(i) for i in ((0,) if container_ids is None else container_ids)
        )

    @staticmethod
    def object_id(name: str) -> int:
        return _indexed_name_id(name, "object")

    @staticmethod
    def container_id(name: str) -> int:
        return _indexed_name_id(name, "container")

    def evaluate_positive(self, predicate: str, args: Sequence[str]) -> bool:
        """Evaluate a positive ground literal against the current simulator state."""
        predicate = predicate.lower().replace("_", "-")
        args = tuple(str(arg).lower() for arg in args)

        if predicate == "handempty":
            if args:
                raise ValueError("handempty does not accept arguments")
            attached = getattr(self.env, "_attached_obj_id", None)
            grasped = any(
                float(self.env._get_grasp_flag(obj_id)) > 0.5
                for obj_id in self.object_ids
            )
            # PDDL handempty describes possession, not finger aperture. A failed
            # grasp may leave the fingers closed while the hand still holds nothing.
            return attached is None and not grasped

        if predicate in ("on-table", "gripper-aligned", "holding"):
            if len(args) != 1:
                raise ValueError(f"{predicate} expects one object argument")
            obj_id = self.object_id(args[0])

            if predicate == "gripper-aligned":
                details = self.env._curriculum_gripper_alignment_details(obj_id)
                return bool(details["success"])

            if predicate == "holding":
                return bool(self.env._object_is_held(obj_id))

            object_position = self.env.get_body_com(f"object{obj_id}")
            support_status_fn = getattr(
                self.env, "_object_table_support_status", None
            )
            if callable(support_status_fn):
                support_status = support_status_fn(obj_id)
                on_table = bool(
                    support_status["inside_footprint"]
                    and support_status["supported"]
                    and abs(
                        float(object_position[2])
                        - float(self.env.TABLE_OBJECT_Z)
                    )
                    <= float(self.env.PLACE_RELEASE_OBJECT_Z_TOLERANCE)
                )
            else:
                # Compatibility path for lightweight environments that do not
                # expose MuJoCo table geometry.
                on_table = (
                    abs(float(object_position[0]))
                    <= float(self.env.TABLE_OBJECT_X_HALF)
                    and abs(float(object_position[1]) + 0.55)
                    <= float(self.env.TABLE_OBJECT_Y_HALF)
                    and abs(
                        float(object_position[2])
                        - float(self.env.TABLE_OBJECT_Z)
                    )
                    <= float(self.env.PLACE_RELEASE_OBJECT_Z_TOLERANCE)
                )
            if not on_table:
                return False
            return not any(
                bool(self.env._object_container_status(obj_id, container_id)["inside_xy"])
                for container_id in self.container_ids
            )

        if predicate in ("aligned", "in"):
            if len(args) != 2:
                raise ValueError(
                    f"{predicate} expects object and container arguments"
                )
            obj_id = self.object_id(args[0])
            container_id = self.container_id(args[1])
            status = self.env._object_container_status(obj_id, container_id)
            if predicate == "in":
                return bool(status["inside_xy"] and status["placed_height"])
            return bool(
                status["inside_xy"]
                and status["held_height"]
                and self.env._object_is_held(obj_id)
            )

        raise ValueError(
            f"Unsupported curriculum predicate {predicate!r}; "
            f"expected one of {CURRICULUM_PREDICATES}"
        )

    def evaluate_literal(self, literal) -> bool:
        value = self.evaluate_positive(literal.predicate, literal.args)
        return not value if literal.negated else value

    def true_facts(
        self,
        object_ids: Optional[Iterable[int]] = None,
        container_ids: Optional[Iterable[int]] = None,
    ) -> Tuple[Tuple[str, Tuple[str, ...]], ...]:
        """Return all true curriculum facts in deterministic order."""
        object_ids = tuple(
            self.object_ids if object_ids is None else (int(i) for i in object_ids)
        )
        container_ids = tuple(
            self.container_ids
            if container_ids is None
            else (int(i) for i in container_ids)
        )
        facts = []

        for obj_id in object_ids:
            obj = f"object{obj_id}"
            for predicate in ("on-table", "gripper-aligned", "holding"):
                if self.evaluate_positive(predicate, (obj,)):
                    facts.append((predicate, (obj,)))

        if self.evaluate_positive("handempty", ()):
            facts.append(("handempty", ()))

        for obj_id in object_ids:
            obj = f"object{obj_id}"
            for container_id in container_ids:
                container = f"container{container_id}"
                for predicate in ("aligned", "in"):
                    if self.evaluate_positive(predicate, (obj, container)):
                        facts.append((predicate, (obj, container)))

        return tuple(facts)
