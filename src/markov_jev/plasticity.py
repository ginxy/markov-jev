"""Online transition-matrix plasticity rules U(T_t, decision) -> T_{t+1}."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from enum import Enum

import numpy as np

from markov_jev.state_space import TransitionSpace


class PlasticityMode(str, Enum):
    """How the Markov transition space T_t adapts from Decision Model feedback."""

    NONE = "none"
    DIRICHLET = "dirichlet"
    POSTERIOR_EMA = "posterior_ema"


@dataclass
class TransitionUpdater:
    """Updates Markov transition weights W_t / P_t based on JEV accepts and overrides."""

    mode: PlasticityMode = PlasticityMode.NONE
    learning_rate: float = 0.15
    decay: float = 0.01
    rejection_penalty: float = 0.25
    min_weight: float = 1e-4

    def __post_init__(self) -> None:
        if not (0.0 <= self.learning_rate <= 1.0):
            raise ValueError("learning_rate must be in [0, 1]")
        if not (0.0 <= self.decay < 1.0):
            raise ValueError("decay must be in [0, 1)")
        if not (0.0 <= self.rejection_penalty < 1.0):
            raise ValueError("rejection_penalty must be in [0, 1)")
        if self.min_weight < 0.0:
            raise ValueError("min_weight must be >= 0")

    def update(
        self,
        space: TransitionSpace,
        source_id: str,
        proposed_id: str,
        chosen_id: str,
        candidate_ids: Sequence[str],
        posterior_probs: np.ndarray,
        accepted: bool,
    ) -> None:
        """Apply one online adaptation step to row ``source_id`` of ``space``."""
        if self.mode == PlasticityMode.NONE:
            return

        row_w = space.row_weights(source_id)
        row_scale = max(float(np.sum(row_w)), 1e-6)
        chosen_idx = space.index_of(chosen_id)
        proposed_idx = space.index_of(proposed_id)

        if self.mode == PlasticityMode.DIRICHLET:
            # Gentle forgetting toward non-zero floor so T stays responsive under non-stationarity
            updated = (1.0 - self.decay) * row_w + self.decay * self.min_weight
            updated[chosen_idx] += self.learning_rate * row_scale
            if not accepted and proposed_idx != chosen_idx:
                updated[proposed_idx] = max(
                    self.min_weight,
                    updated[proposed_idx] * (1.0 - self.rejection_penalty),
                )
            space.update_row_weights(source_id, updated)
            return

        if self.mode == PlasticityMode.POSTERIOR_EMA:
            row_p = space.row_probabilities(source_id)
            cand_indices = np.array([space.index_of(cid) for cid in candidate_ids], dtype=np.int64)
            target_p = np.zeros_like(row_p)
            post = np.asarray(posterior_probs, dtype=np.float64)
            post = post / max(float(np.sum(post)), 1e-12)
            target_p[cand_indices] = post

            blended_p = (1.0 - self.learning_rate) * row_p + self.learning_rate * target_p
            blended_p = np.clip(blended_p, self.min_weight / row_scale, None)
            blended_p = blended_p / float(np.sum(blended_p))
            space.update_row_weights(source_id, blended_p * row_scale)
            return

        raise ValueError(f"Unsupported PlasticityMode: {self.mode}")
