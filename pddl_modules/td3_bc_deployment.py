"""Goal-conditioned TD3+BC adapter for the shared LAMA deployment loop."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Mapping, Optional, Sequence, Union
import warnings

import numpy as np

from baselines.td3_bc.state import StretchGeometricStateExtractor
from pddl_modules.align_deployment import (
    GoalRendererRegistry,
    LowLevelController,
    PreparedControllerGoal,
)
from pddl_modules.pddl_descriptor_bridge import GroundAction


GEOMETRIC_STATE_DIM = 27
ACTION_DIM = 4


def _torch_load(path, device):
    import torch

    try:
        return torch.load(path, map_location=device, weights_only=True)
    except TypeError:
        return torch.load(path, map_location=device)


class TD3BCController(LowLevelController):
    """Deterministic 27-D state/goal TD3+BC deployment adapter."""

    name = "td3_bc"

    def __init__(
        self,
        env,
        goal_renderers: GoalRendererRegistry,
        actor,
        device,
        state_mean: np.ndarray,
        state_std: np.ndarray,
        checkpoint_prefix: Optional[Union[str, Path]] = None,
        normalization_path: Optional[Union[str, Path]] = None,
        object_ids: Sequence[int] = (0, 1),
        ood_threshold: float = 10.0,
    ):
        self.env = env
        self.goal_renderers = goal_renderers
        self.actor = actor
        self.device = device
        self.checkpoint_prefix = (
            None if checkpoint_prefix is None else Path(checkpoint_prefix).resolve()
        )
        self.normalization_path = (
            None if normalization_path is None else Path(normalization_path).resolve()
        )
        self.extractor = StretchGeometricStateExtractor.from_env(
            env, object_ids=tuple(object_ids)
        )
        if self.extractor.state_dim != GEOMETRIC_STATE_DIM:
            raise ValueError(
                "TD3+BC deployment requires the two-object 27-D state layout; "
                f"got {self.extractor.state_dim} dimensions"
            )

        self.state_mean = self._validate_normalization(state_mean, "mean")
        self.state_std = self._validate_normalization(state_std, "std")
        if np.any(self.state_std <= 0.0):
            raise ValueError("TD3+BC normalization std must be strictly positive")
        self.ood_threshold = float(ood_threshold)
        if self.ood_threshold <= 0.0:
            raise ValueError("ood_threshold must be positive")

        self._object1_attachment_index = 4 + tuple(object_ids).index(1)
        self._ood_warning_emitted = False
        self._reset_diagnostics()

    @staticmethod
    def _validate_normalization(values, name):
        values = np.asarray(values, dtype=np.float32).reshape(-1)
        if values.shape != (GEOMETRIC_STATE_DIM,):
            raise ValueError(
                f"TD3+BC normalization {name} must have shape (27,), "
                f"got {values.shape}"
            )
        if not np.all(np.isfinite(values)):
            raise ValueError(f"TD3+BC normalization {name} contains non-finite values")
        return values

    @classmethod
    def from_checkpoint(
        cls,
        env,
        goal_renderers: GoalRendererRegistry,
        checkpoint_prefix: Union[str, Path],
        normalization_path: Union[str, Path],
        device: str = "auto",
        object_ids: Sequence[int] = (0, 1),
        ood_threshold: float = 10.0,
    ) -> "TD3BCController":
        import torch
        from third_party.TD3_BC.TD3_BC import Actor

        if device == "auto":
            torch_device = torch.device(
                "cuda:0" if torch.cuda.is_available() else "cpu"
            )
        else:
            torch_device = torch.device(device)

        prefix = Path(checkpoint_prefix).expanduser().resolve()
        if prefix.name.endswith("_actor"):
            prefix = prefix.with_name(prefix.name[:-len("_actor")])
        actor_path = Path(str(prefix) + "_actor")
        training_state_path = Path(str(prefix) + "_training_state")
        if not actor_path.is_file():
            raise FileNotFoundError(f"TD3+BC actor checkpoint not found: {actor_path}")
        if not training_state_path.is_file():
            raise FileNotFoundError(
                f"TD3+BC training metadata not found: {training_state_path}"
            )

        training_state = _torch_load(training_state_path, "cpu")
        state_dim = int(training_state.get("geometric_state_dim", -1))
        if state_dim != GEOMETRIC_STATE_DIM:
            raise ValueError(
                f"Checkpoint uses {state_dim}-D geometric states, expected 27"
            )

        actor = Actor(2 * GEOMETRIC_STATE_DIM, ACTION_DIM, 1.0).to(torch_device)
        actor.load_state_dict(_torch_load(actor_path, torch_device))
        actor.eval()

        normalization_path = Path(normalization_path).expanduser().resolve()
        if not normalization_path.is_file():
            raise FileNotFoundError(
                f"TD3+BC normalization file not found: {normalization_path}"
            )
        with np.load(normalization_path) as normalization:
            if set(normalization.files) != {"mean", "std"}:
                raise ValueError(
                    "TD3+BC normalization must contain exactly 'mean' and 'std'; "
                    f"got {normalization.files}"
                )
            state_mean = normalization["mean"].copy()
            state_std = normalization["std"].copy()

        return cls(
            env=env,
            goal_renderers=goal_renderers,
            actor=actor,
            device=torch_device,
            state_mean=state_mean,
            state_std=state_std,
            checkpoint_prefix=prefix,
            normalization_path=normalization_path,
            object_ids=object_ids,
            ood_threshold=ood_threshold,
        )

    def _reset_diagnostics(self):
        self._action_calls = 0
        self._ood_input_calls = 0
        self._max_abs_normalized_input = 0.0
        self._object1_attachment = {
            "current_raw": None,
            "current_normalized": None,
            "goal_raw": None,
            "goal_normalized": None,
        }

    def _normalize(self, state):
        return (np.asarray(state, dtype=np.float32) - self.state_mean) / self.state_std

    def _record_input_diagnostics(
        self,
        state: np.ndarray,
        normalized_state: np.ndarray,
        goal: np.ndarray,
        normalized_goal: np.ndarray,
    ):
        maximum = float(
            max(np.max(np.abs(normalized_state)), np.max(np.abs(normalized_goal)))
        )
        self._max_abs_normalized_input = max(
            self._max_abs_normalized_input, maximum
        )
        if maximum > self.ood_threshold:
            self._ood_input_calls += 1
            if not self._ood_warning_emitted:
                warnings.warn(
                    "TD3+BC deployment received an out-of-distribution normalized "
                    f"input (max abs z={maximum:.1f}). Object1 attachment is an "
                    "expected transfer-test source because C2 training never "
                    "attached object1.",
                    RuntimeWarning,
                )
                self._ood_warning_emitted = True

        index = self._object1_attachment_index
        self._object1_attachment = {
            "current_raw": float(state[index]),
            "current_normalized": float(normalized_state[index]),
            "goal_raw": float(goal[index]),
            "goal_normalized": float(normalized_goal[index]),
        }

    def prepare_goal(self, action: GroundAction) -> PreparedControllerGoal:
        self._reset_diagnostics()
        goal_state = self.goal_renderers.build(action)
        if goal_state is None:
            raise ValueError("TD3+BC requires a geometric MuJoCo goal state")
        goal = self.extractor.from_qpos(
            goal_state.qpos,
            attached_object_ids=goal_state.attached_object_ids,
        )
        if goal.shape != (GEOMETRIC_STATE_DIM,):
            raise AssertionError(f"Expected a 27-D goal, got {goal.shape}")
        return PreparedControllerGoal(goal_state, goal)

    def action(self, prepared_goal: PreparedControllerGoal) -> np.ndarray:
        import torch

        state = self.extractor.from_env_state(self.env)
        goal = np.asarray(prepared_goal.encoded_goal, dtype=np.float32).reshape(-1)
        normalized_state = self._normalize(state)
        normalized_goal = self._normalize(goal)
        self._record_input_diagnostics(
            state, normalized_state, goal, normalized_goal
        )
        policy_input = np.concatenate(
            [normalized_state, normalized_goal], axis=0
        ).astype(np.float32)
        if policy_input.shape != (2 * GEOMETRIC_STATE_DIM,):
            raise AssertionError(
                f"Expected a 54-D actor input, got {policy_input.shape}"
            )

        with torch.no_grad():
            tensor = torch.as_tensor(
                policy_input, dtype=torch.float32, device=self.device
            ).unsqueeze(0)
            action = self.actor(tensor)[0].detach().cpu().numpy().astype(np.float32)
        if action.shape != (ACTION_DIM,) or not np.all(np.isfinite(action)):
            raise ValueError(f"Expected one finite 4-D TD3+BC action, got {action}")
        if np.any(np.abs(action) > 1.0 + 1e-6):
            raise ValueError(f"TD3+BC actor produced an out-of-bounds action: {action}")
        self._action_calls += 1
        # The environment already interprets this normalized action. Do not scale
        # or clip it again here.
        return action

    def diagnostics(self) -> Mapping[str, Any]:
        return {
            "controller": self.name,
            "state_dim": GEOMETRIC_STATE_DIM,
            "goal_dim": GEOMETRIC_STATE_DIM,
            "actor_input_dim": 2 * GEOMETRIC_STATE_DIM,
            "checkpoint_prefix": (
                None
                if self.checkpoint_prefix is None
                else str(self.checkpoint_prefix)
            ),
            "normalization_path": (
                None
                if self.normalization_path is None
                else str(self.normalization_path)
            ),
            "action_calls": self._action_calls,
            "ood_input_calls": self._ood_input_calls,
            "ood_threshold": self.ood_threshold,
            "max_abs_normalized_input": self._max_abs_normalized_input,
            "object1_attachment": dict(self._object1_attachment),
        }
