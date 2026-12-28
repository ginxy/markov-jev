"""Domain-agnostic protocols for encoding states, constructing T_0, and expanding T_t."""

from __future__ import annotations

from typing import Any, Protocol

import numpy as np

from markov_jev.state_space import TransitionSpace
from markov_jev.types import Context, DecisionOutput, StateNode


class StateEncoder(Protocol):
    """Maps a content-agnostic state label + payload into a latent vector phi(s) in R^d."""

    def encode(self, label: str, payload: dict[str, Any]) -> np.ndarray:
        ...


class StateSpaceBuilder(Protocol):
    """Constructs an initial well-defined Markov state-transition space T_0."""

    def build(self) -> TransitionSpace:
        ...


class FrontierExpander(Protocol):
    """Dynamically synthesizes and appends novel state(s) into T_t when confidence is low."""

    def expand(
        self,
        space: TransitionSpace,
        current_state: StateNode,
        context: Context,
        decision: DecisionOutput,
        step: int,
        rng: np.random.Generator,
    ) -> list[StateNode]:
        ...
