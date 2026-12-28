"""Content-agnostic constructors for bootstrapping an initially undefined state space T_0."""

from __future__ import annotations

from collections.abc import Sequence
from itertools import product
from typing import Any

import numpy as np

from markov_jev.builders.base import StateEncoder
from markov_jev.state_space import TransitionSpace
from markov_jev.types import StateNode


class EmbeddingKernelBuilder:
    """Construct T_0 from seed states by inducing Markov affinities in embedding space.

    When transition probabilities are unknown initially, pairwise RBF affinities
    K_ij = exp(-||phi(s_i) - phi(s_j)||^2 / (2 * bandwidth^2)) yield a smooth,
    ergodic prior transition kernel over S_0.
    """

    def __init__(
        self,
        states: Sequence[StateNode],
        bandwidth: float = 1.0,
        top_k_neighbors: int | None = 6,
        self_loop_prob: float = 0.15,
        prior_concentration: float = 10.0,
    ) -> None:
        if not states:
            raise ValueError("EmbeddingKernelBuilder requires at least one state")
        if bandwidth <= 0.0:
            raise ValueError("bandwidth must be > 0")
        if not (0.0 <= self_loop_prob < 1.0):
            raise ValueError("self_loop_prob must be in [0, 1)")
        if prior_concentration <= 0.0:
            raise ValueError("prior_concentration must be > 0")

        self.states = [s.copy() for s in states]
        self.bandwidth = float(bandwidth)
        self.top_k_neighbors = top_k_neighbors
        self.self_loop_prob = float(self_loop_prob)
        self.prior_concentration = float(prior_concentration)

    def build(self) -> TransitionSpace:
        n = len(self.states)
        if n == 1:
            return TransitionSpace(self.states, np.array([[self.prior_concentration]], dtype=np.float64))

        embs = np.vstack([s.embedding for s in self.states])
        diff = embs[:, None, :] - embs[None, :, :]
        sq_dists = np.sum(diff * diff, axis=-1)
        kernel = np.exp(-sq_dists / (2.0 * self.bandwidth * self.bandwidth))
        np.fill_diagonal(kernel, 0.0)

        weights = np.zeros((n, n), dtype=np.float64)
        for i in range(n):
            row = kernel[i].copy()
            if self.top_k_neighbors is not None and (n - 1) > self.top_k_neighbors:
                keep_idx = np.argsort(row)[::-1][: self.top_k_neighbors]
                mask = np.zeros(n, dtype=bool)
                mask[keep_idx] = True
                row = np.where(mask, row, 0.0)

            off_sum = float(np.sum(row))
            if off_sum <= 0.0:
                row = np.ones(n, dtype=np.float64)
                row[i] = 0.0
                off_sum = float(np.sum(row))

            weights[i] = (1.0 - self.self_loop_prob) * self.prior_concentration * (row / off_sum)
            weights[i, i] = self.self_loop_prob * self.prior_concentration

        return TransitionSpace(self.states, weights)


class EmpiricalTraceBuilder:
    """Construct T_0 from observed state-ID sequences with Dirichlet/Laplace smoothing."""

    def __init__(
        self,
        states: Sequence[StateNode],
        trajectories: Sequence[Sequence[str]],
        smoothing: float = 0.05,
    ) -> None:
        if not states:
            raise ValueError("EmpiricalTraceBuilder requires at least one state")
        if smoothing < 0.0:
            raise ValueError("smoothing must be >= 0")

        self.states = [
            StateNode(
                state_id=s.state_id,
                label=s.label,
                embedding=s.embedding.copy(),
                payload=dict(s.payload),
                created_at_step=s.created_at_step,
                origin="induced",
            )
            for s in states
        ]
        self.trajectories = [list(t) for t in trajectories]
        self.smoothing = float(smoothing)

    def build(self) -> TransitionSpace:
        n = len(self.states)
        id_to_idx = {s.state_id: i for i, s in enumerate(self.states)}
        weights = np.full((n, n), self.smoothing, dtype=np.float64)

        for traj in self.trajectories:
            for src_id, dst_id in zip(traj[:-1], traj[1:]):
                if src_id not in id_to_idx:
                    raise KeyError(f"Unknown state_id '{src_id}' in trajectory")
                if dst_id not in id_to_idx:
                    raise KeyError(f"Unknown state_id '{dst_id}' in trajectory")
                weights[id_to_idx[src_id], id_to_idx[dst_id]] += 1.0

        return TransitionSpace(self.states, weights)


class ProceduralFactorBuilder:
    """Construct a structured T_0 from compositional factor axes and local Hamming moves."""

    def __init__(
        self,
        factors: dict[str, Sequence[Any]],
        max_hamming_step: int = 1,
        self_loop_weight: float = 0.2,
        prior_concentration: float = 10.0,
        encoder: StateEncoder | None = None,
    ) -> None:
        if not factors:
            raise ValueError("factors must contain at least one factor dimension")
        for k, vals in factors.items():
            if not vals:
                raise ValueError(f"Factor '{k}' must have at least one value")
        if max_hamming_step < 1:
            raise ValueError("max_hamming_step must be >= 1")
        if not (0.0 <= self_loop_weight < 1.0):
            raise ValueError("self_loop_weight must be in [0, 1)")

        self.factors = {k: list(v) for k, v in factors.items()}
        self.max_hamming_step = int(max_hamming_step)
        self.self_loop_weight = float(self_loop_weight)
        self.prior_concentration = float(prior_concentration)
        self.encoder = encoder

    def _default_encode(self, index_tuple: tuple[int, ...], sizes: list[int]) -> np.ndarray:
        """Deterministic normalized one-hot encoding across factor axes."""
        parts: list[np.ndarray] = []
        for idx, sz in zip(index_tuple, sizes):
            vec = np.zeros(sz, dtype=np.float64)
            vec[idx] = 1.0
            parts.append(vec)
        concat = np.concatenate(parts)
        norm = float(np.linalg.norm(concat))
        return concat / norm if norm > 0.0 else concat

    def build(self) -> TransitionSpace:
        keys = list(self.factors.keys())
        value_lists = [self.factors[k] for k in keys]
        sizes = [len(v) for v in value_lists]
        index_tuples = list(product(*[range(sz) for sz in sizes]))

        states: list[StateNode] = []
        for idx_tuple in index_tuples:
            payload = {k: value_lists[axis][pos] for axis, (k, pos) in enumerate(zip(keys, idx_tuple))}
            state_id = "__".join(f"{k}={payload[k]}" for k in keys)
            label = ", ".join(f"{k}:{payload[k]}" for k in keys)
            if self.encoder is not None:
                emb = np.asarray(self.encoder.encode(label, payload), dtype=np.float64)
            else:
                emb = self._default_encode(idx_tuple, sizes)
            states.append(
                StateNode(
                    state_id=state_id,
                    label=label,
                    embedding=emb,
                    payload=payload,
                    created_at_step=0,
                    origin="seed",
                )
            )

        n = len(states)
        weights = np.zeros((n, n), dtype=np.float64)
        for i, t_i in enumerate(index_tuples):
            neighbors: list[int] = []
            for j, t_j in enumerate(index_tuples):
                if i == j:
                    continue
                hamming = sum(a != b for a, b in zip(t_i, t_j))
                if hamming <= self.max_hamming_step:
                    neighbors.append(j)
            if neighbors:
                share = (1.0 - self.self_loop_weight) * self.prior_concentration / len(neighbors)
                for j in neighbors:
                    weights[i, j] = share
                weights[i, i] = self.self_loop_weight * self.prior_concentration
            else:
                weights[i, i] = self.prior_concentration

        return TransitionSpace(states, weights)
