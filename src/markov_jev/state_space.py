"""Dynamic Markov state-transition space T_t = (S_t, W_t, P_t, phi)."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import numpy as np

from markov_jev.types import StateNode, TransitionProposal


class TransitionSpace:
    """Mutable, dynamically extensible Markov state-transition graph T_t.

    Maintains an ordered state list S_t, non-negative Dirichlet/weight matrix W_t,
    and row-stochastic Markov transition matrix P_t = row_normalize(W_t).
    """

    def __init__(self, states: Sequence[StateNode], weights: np.ndarray) -> None:
        if not states:
            raise ValueError("TransitionSpace requires at least one StateNode")

        self._states: list[StateNode] = [s.copy() for s in states]
        self._id_to_index: dict[str, int] = {}
        emb_dim = self._states[0].embedding.shape[0]
        for idx, node in enumerate(self._states):
            if node.state_id in self._id_to_index:
                raise ValueError(f"Duplicate state_id '{node.state_id}' in TransitionSpace")
            if node.embedding.shape != (emb_dim,):
                raise ValueError(
                    f"State '{node.state_id}' embedding dim {node.embedding.shape} != expected ({emb_dim},)"
                )
            self._id_to_index[node.state_id] = idx

        self._embedding_dim = emb_dim
        w = np.asarray(weights, dtype=np.float64).copy()
        n = len(self._states)
        if w.shape != (n, n):
            raise ValueError(f"weights shape {w.shape} must be ({n}, {n})")
        if np.any(~np.isfinite(w)) or np.any(w < 0.0):
            raise ValueError("weights must be finite and non-negative")

        self._weights = w
        self._transition_matrix = np.zeros_like(w)
        self._recompute_transitions()

    def _recompute_transitions(self) -> None:
        """Normalize W_t row-wise into strictly row-stochastic P_t."""
        row_sums = self._weights.sum(axis=1)
        zero_rows = row_sums <= 0.0
        if np.any(zero_rows):
            for idx in np.flatnonzero(zero_rows):
                self._weights[idx, idx] = 1e-8
            row_sums = self._weights.sum(axis=1)
        self._transition_matrix = self._weights / row_sums[:, None]

    def _recompute_row(self, idx: int) -> None:
        row_sum = float(np.sum(self._weights[idx]))
        if row_sum <= 0.0:
            self._weights[idx, idx] = 1e-8
            row_sum = float(np.sum(self._weights[idx]))
        self._transition_matrix[idx] = self._weights[idx] / row_sum

    @property
    def states(self) -> list[StateNode]:
        return list(self._states)

    @property
    def state_ids(self) -> list[str]:
        return [s.state_id for s in self._states]

    @property
    def num_states(self) -> int:
        return len(self._states)

    @property
    def embedding_dim(self) -> int:
        return self._embedding_dim

    @property
    def weights(self) -> np.ndarray:
        return self._weights.copy()

    @property
    def transition_matrix(self) -> np.ndarray:
        return self._transition_matrix.copy()

    def has_state(self, state_id: str) -> bool:
        return state_id in self._id_to_index

    def index_of(self, state_id: str) -> int:
        if state_id not in self._id_to_index:
            raise KeyError(f"Unknown state_id '{state_id}'")
        return self._id_to_index[state_id]

    def get_state(self, state_id: str) -> StateNode:
        return self._states[self.index_of(state_id)]

    def embeddings_matrix(self) -> np.ndarray:
        """Return (N, d) matrix of state embeddings."""
        return np.vstack([s.embedding for s in self._states])

    def row_probabilities(self, state_id: str) -> np.ndarray:
        return self._transition_matrix[self.index_of(state_id)].copy()

    def row_weights(self, state_id: str) -> np.ndarray:
        return self._weights[self.index_of(state_id)].copy()

    def update_row_weights(self, state_id: str, new_weights: np.ndarray) -> None:
        """Replace non-negative outgoing weights for a single state and re-normalize its row."""
        idx = self.index_of(state_id)
        arr = np.asarray(new_weights, dtype=np.float64)
        if arr.shape != (self.num_states,):
            raise ValueError(f"new_weights shape {arr.shape} != ({self.num_states},)")
        if np.any(~np.isfinite(arr)) or np.any(arr < 0.0):
            raise ValueError("new_weights must be finite and non-negative")
        self._weights[idx] = arr
        self._recompute_row(idx)

    def propose(
        self,
        current_state_id: str,
        rng: np.random.Generator,
        top_k: int | None = None,
        min_prob: float = 1e-6,
        required_state_ids: Sequence[str] | None = None,
    ) -> TransitionProposal:
        """Sample a stochastic Markov transition proposal from P_t(. | s_t) and its neighborhood."""
        src_idx = self.index_of(current_state_id)
        row_p = self._transition_matrix[src_idx]

        reachable = np.flatnonzero(row_p > min_prob)
        if reachable.size == 0:
            reachable = np.array([int(np.argmax(row_p))], dtype=np.int64)

        if top_k is not None and reachable.size > top_k:
            order = np.argsort(row_p[reachable])[::-1][:top_k]
            cand_indices = reachable[order]
        else:
            order = np.argsort(row_p[reachable])[::-1]
            cand_indices = reachable[order]

        if required_state_ids:
            req_indices = [
                self.index_of(sid) for sid in required_state_ids if sid in self._id_to_index
            ]
            if req_indices:
                merged = list(cand_indices.tolist())
                for r_idx in req_indices:
                    if r_idx not in merged:
                        merged.append(r_idx)
                cand_indices = np.array(merged, dtype=np.int64)

        raw_probs = row_p[cand_indices].copy()
        total = float(np.sum(raw_probs))
        if total <= 0.0:
            local_probs = np.full(cand_indices.size, 1.0 / cand_indices.size, dtype=np.float64)
        else:
            local_probs = raw_probs / total

        proposed_pos = int(rng.choice(cand_indices.size, p=local_probs))
        candidates = [self._states[int(i)] for i in cand_indices]

        return TransitionProposal(
            source_state=self._states[src_idx],
            proposed_state=candidates[proposed_pos],
            proposed_index=proposed_pos,
            candidates=candidates,
            markov_probs=local_probs,
            raw_markov_probs=raw_probs,
        )

    def add_state(
        self,
        node: StateNode,
        incoming_edges: dict[str, float] | None = None,
        outgoing_edges: dict[str, float] | None = None,
        self_loop_weight: float = 0.15,
        outgoing_bandwidth: float = 1.0,
        incoming_as_fraction: bool = True,
    ) -> int:
        """Dynamically extend S_t -> S_{t+1} by appending a new state and wiring transitions.

        Parameters
        ----------
        node:
            New StateNode to append. Must have unique state_id and matching embedding_dim.
        incoming_edges:
            Optional mapping ``{source_state_id: weight_or_fraction}``. When
            ``incoming_as_fraction=True`` (default) and ``0 < value < 1``, adds exact weight
            so that the new state receives ``value`` transition probability mass from source.
        outgoing_edges:
            Optional mapping ``{target_state_id: weight}`` for outgoing transitions from
            ``node``. When ``None``, initializes outgoing weights via RBF affinity in
            embedding space scaled to the median row weight sum.
        self_loop_weight:
            Fraction (in [0, 1)) of outgoing weight allocated to self-transition when
            ``outgoing_edges`` is ``None`` or omits ``node.state_id``.
        """
        if node.state_id in self._id_to_index:
            raise ValueError(f"State '{node.state_id}' already exists in TransitionSpace")
        if node.embedding.shape != (self._embedding_dim,):
            raise ValueError(
                f"State '{node.state_id}' embedding dim {node.embedding.shape} != expected ({self._embedding_dim},)"
            )
        if not (0.0 <= self_loop_weight < 1.0):
            raise ValueError("self_loop_weight must be in [0, 1)")

        old_n = self.num_states
        old_row_sums = self._weights.sum(axis=1)
        median_scale = float(np.median(old_row_sums)) if old_n > 0 else 10.0
        if median_scale <= 0.0:
            median_scale = 10.0

        new_w = np.zeros((old_n + 1, old_n + 1), dtype=np.float64)
        new_w[:old_n, :old_n] = self._weights

        # Register node
        new_node = node.copy()
        new_idx = old_n
        self._states.append(new_node)
        self._id_to_index[new_node.state_id] = new_idx

        # Wire outgoing edges from new state
        if outgoing_edges is None:
            old_embs = np.vstack([s.embedding for s in self._states[:old_n]])
            diffs = old_embs - new_node.embedding[None, :]
            sq_dists = np.sum(diffs * diffs, axis=1)
            bw = max(float(outgoing_bandwidth), 1e-6)
            affinities = np.exp(-sq_dists / (2.0 * bw * bw))
            aff_sum = float(np.sum(affinities))
            if aff_sum <= 0.0:
                affinities = np.full(old_n, 1.0 / old_n, dtype=np.float64)
            else:
                affinities = affinities / aff_sum
            new_w[new_idx, :old_n] = (1.0 - self_loop_weight) * median_scale * affinities
            new_w[new_idx, new_idx] = self_loop_weight * median_scale
        else:
            for target_id, weight in outgoing_edges.items():
                if weight < 0.0:
                    raise ValueError(f"Negative outgoing edge weight {weight} to '{target_id}'")
                t_idx = self.index_of(target_id)
                new_w[new_idx, t_idx] = float(weight)
            if new_node.state_id not in outgoing_edges:
                out_sum = float(np.sum(new_w[new_idx, :old_n]))
                if out_sum > 0.0 and self_loop_weight > 0.0:
                    new_w[new_idx, new_idx] = out_sum * (self_loop_weight / (1.0 - self_loop_weight))
                elif out_sum <= 0.0:
                    new_w[new_idx, new_idx] = max(self_loop_weight, 1e-3) * median_scale

        # Wire incoming edges into new state
        if incoming_edges:
            for src_id, val in incoming_edges.items():
                if val < 0.0:
                    raise ValueError(f"Negative incoming edge weight {val} from '{src_id}'")
                if src_id not in self._id_to_index:
                    raise KeyError(f"Unknown incoming source state '{src_id}'")
                s_idx = self._id_to_index[src_id]
                if s_idx == new_idx:
                    continue
                if incoming_as_fraction and 0.0 < val < 1.0:
                    base_sum = float(np.sum(new_w[s_idx, :old_n]))
                    added_w = (val / (1.0 - val)) * max(base_sum, 1e-6)
                elif incoming_as_fraction:
                    base_sum = float(np.sum(new_w[s_idx, :old_n]))
                    added_w = float(val) * max(base_sum, 1e-6)
                else:
                    added_w = float(val)
                new_w[s_idx, new_idx] = added_w

        self._weights = new_w
        self._transition_matrix = np.zeros_like(new_w)
        self._recompute_transitions()
        return new_idx

    def clone(self) -> TransitionSpace:
        return TransitionSpace(self._states, self._weights)

    def to_dict(self) -> dict[str, Any]:
        return {
            "states": [s.to_dict() for s in self._states],
            "weights": self._weights.tolist(),
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> TransitionSpace:
        states = [StateNode.from_dict(item) for item in data["states"]]
        weights = np.asarray(data["weights"], dtype=np.float64)
        return cls(states=states, weights=weights)
