"""Core content-agnostic data structures for Markov-JEV stochastic decision processes."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Literal

import numpy as np

StateOrigin = Literal["seed", "induced", "expanded"]


@dataclass
class StateNode:
    """A single state s in the evolving state-transition space T_t.

    Attributes
    ----------
    state_id:
        Unique canonical identifier of the state.
    label:
        Human-readable label for logging, plotting, or semantic prompting.
    embedding:
        1D latent representation phi(s) in R^d allowing decision models to evaluate
        both initial and newly expanded states without architectural changes.
    payload:
        Content-agnostic dictionary holding arbitrary domain metadata.
    created_at_step:
        Simulation/runtime step when this state entered S_t.
    origin:
        Provenance tag indicating whether this state was seeded, induced from data,
        or dynamically expanded at runtime.
    """

    state_id: str
    label: str
    embedding: np.ndarray
    payload: dict[str, Any] = field(default_factory=dict)
    created_at_step: int = 0
    origin: StateOrigin = "seed"

    def __post_init__(self) -> None:
        if not self.state_id or not isinstance(self.state_id, str):
            raise ValueError("state_id must be a non-empty string")
        arr = np.asarray(self.embedding, dtype=np.float64)
        if arr.ndim != 1 or arr.size == 0:
            raise ValueError(f"embedding must be a non-empty 1D array, got shape {arr.shape}")
        if not np.all(np.isfinite(arr)):
            raise ValueError(f"embedding for state '{self.state_id}' contains non-finite values")
        self.embedding = arr

    def copy(self) -> StateNode:
        return StateNode(
            state_id=self.state_id,
            label=self.label,
            embedding=self.embedding.copy(),
            payload=dict(self.payload),
            created_at_step=self.created_at_step,
            origin=self.origin,
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "state_id": self.state_id,
            "label": self.label,
            "embedding": self.embedding.tolist(),
            "payload": dict(self.payload),
            "created_at_step": self.created_at_step,
            "origin": self.origin,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> StateNode:
        return cls(
            state_id=str(data["state_id"]),
            label=str(data["label"]),
            embedding=np.asarray(data["embedding"], dtype=np.float64),
            payload=dict(data.get("payload", {})),
            created_at_step=int(data.get("created_at_step", 0)),
            origin=data.get("origin", "seed"),
        )


@dataclass
class Context:
    """External or environmental observation c_t presented to the Decision Model."""

    vector: np.ndarray | None = None
    text: str | None = None
    step: int = 0
    metadata: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if self.vector is not None:
            arr = np.asarray(self.vector, dtype=np.float64)
            if arr.ndim != 1 or arr.size == 0:
                raise ValueError(f"context vector must be a non-empty 1D array, got shape {arr.shape}")
            self.vector = arr


@dataclass
class TransitionProposal:
    """Stochastic transition proposal produced by the Markov process over T_t."""

    source_state: StateNode
    proposed_state: StateNode
    proposed_index: int
    candidates: list[StateNode]
    markov_probs: np.ndarray
    raw_markov_probs: np.ndarray

    def __post_init__(self) -> None:
        if not self.candidates:
            raise ValueError("candidates must be non-empty")
        if not (0 <= self.proposed_index < len(self.candidates)):
            raise ValueError(
                f"proposed_index {self.proposed_index} out of range for {len(self.candidates)} candidates"
            )
        self.markov_probs = np.asarray(self.markov_probs, dtype=np.float64)
        self.raw_markov_probs = np.asarray(self.raw_markov_probs, dtype=np.float64)
        if self.markov_probs.shape != (len(self.candidates),):
            raise ValueError("markov_probs shape must match number of candidates")
        if self.raw_markov_probs.shape != (len(self.candidates),):
            raise ValueError("raw_markov_probs shape must match number of candidates")


@dataclass
class DecisionQuery:
    """Input bundle evaluated by any pluggable DecisionModel ('JEV' abstraction)."""

    proposal: TransitionProposal
    context: Context


@dataclass
class DecisionOutput:
    """Calibrated decision output returned by a DecisionModel.

    Mirrors System-1 decision primitives:
    - ``accept_prob`` (noul): calibrated probability that the Markov proposal is acceptable.
    - ``candidate_probs`` (choice): calibrated preference distribution over candidate transitions.
    - ``candidate_utilities`` (score): raw utility / negative-energy scores per candidate.
    - ``confidence``: sufficiency confidence in [0, 1] that at least one candidate in N_t(s_t)
      adequately matches the current context (low confidence triggers frontier expansion).
    """

    accept_prob: float
    candidate_probs: np.ndarray
    candidate_utilities: np.ndarray
    confidence: float
    metadata: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        self.accept_prob = float(np.clip(self.accept_prob, 0.0, 1.0))
        self.confidence = float(np.clip(self.confidence, 0.0, 1.0))
        self.candidate_probs = np.asarray(self.candidate_probs, dtype=np.float64)
        self.candidate_utilities = np.asarray(self.candidate_utilities, dtype=np.float64)
        if self.candidate_probs.ndim != 1 or self.candidate_probs.size == 0:
            raise ValueError("candidate_probs must be a non-empty 1D array")
        if self.candidate_utilities.shape != self.candidate_probs.shape:
            raise ValueError("candidate_utilities shape must match candidate_probs")
        total = float(np.sum(self.candidate_probs))
        if not np.isfinite(total) or total <= 0.0:
            raise ValueError("candidate_probs must sum to a positive finite number")
        self.candidate_probs = self.candidate_probs / total


@dataclass
class StepRecord:
    """Complete telemetry record for a single step of the Markov-JEV process."""

    step: int
    source_id: str
    proposed_id: str
    chosen_id: str
    accepted_proposal: bool
    expanded_state_ids: list[str]
    accept_prob: float
    confidence: float
    proposed_markov_prob: float
    chosen_posterior_prob: float
    num_states_in_T: int
    reward: float | None = None
    metadata: dict[str, Any] = field(default_factory=dict)
