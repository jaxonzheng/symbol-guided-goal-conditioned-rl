"""Configurable success, sparse reward, and terminal policies."""

from dataclasses import dataclass
from typing import Any, Callable, Mapping


@dataclass(frozen=True)
class TransitionContext:
    trajectory_index: int
    transition_index: int
    num_transitions: int
    state: Any
    next_state: Any
    qpos: Any
    next_qpos: Any
    metadata: Mapping[str, Any]

    @property
    def episode_end(self) -> bool:
        return self.transition_index == self.num_transitions - 1


class SparseGoalReward:
    """Return 0 on full-task success and -1 otherwise."""

    def __init__(self, success_fn: Callable[[TransitionContext], bool]):
        self.success_fn = success_fn

    def __call__(self, context: TransitionContext):
        success = bool(self.success_fn(context))
        return (0.0 if success else -1.0), success


def terminal_from_mode(mode: str, *, success: bool, episode_end: bool) -> bool:
    if mode == "success":
        return bool(success)
    if mode == "episode_end":
        return bool(episode_end)
    if mode == "never":
        return False
    raise ValueError(
        f"Unknown terminal mode {mode!r}; expected success, episode_end, or never"
    )


class TemporaryEpisodeEndSuccess:
    """Smoke-test-only placeholder until canonical full-task success is plugged in."""

    def __call__(self, context: TransitionContext) -> bool:
        return context.episode_end


class SuccessfulDemonstrationEndpoint:
    """Treat the endpoint of each retained successful demonstration as the goal."""

    def __call__(self, context: TransitionContext) -> bool:
        return context.episode_end
