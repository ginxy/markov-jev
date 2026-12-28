"""Dynamic frontier expanders for growing T_t -> T_{t+1} online."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from typing import Any

import numpy as np

from markov_jev.builders.base import StateEncoder
from markov_jev.state_space import TransitionSpace
from markov_jev.types import Context, DecisionOutput, StateNode


class LatentPerturbationExpander:
    """Content-agnostic latent frontier expander for vector contexts.

    When the Decision Model reports insufficient confidence across all currently reachable
    states in T_t, synthesizes new state(s) in embedding space aligned with the novel
    context signal (or orthogonal exploratory directions if context.vector is absent),
    checks novelty against existing states to prevent duplicates, and wires them into T_t.
    """

    def __init__(
        self,
        max_new_states_per_trigger: int = 1,
        context_blend: float = 0.85,
        noise_scale: float = 0.08,
        min_novelty_distance: float = 0.20,
        incoming_prob_mass: float = 0.30,
        neighbor_links: int = 3,
        unit_normalize: bool = True,
        max_total_states: int | None = 64,
    ) -> None:
        if max_new_states_per_trigger < 1:
            raise ValueError("max_new_states_per_trigger must be >= 1")
        if not (0.0 <= context_blend <= 1.0):
            raise ValueError("context_blend must be in [0, 1]")
        if not (0.0 < incoming_prob_mass < 0.95):
            raise ValueError("incoming_prob_mass must be in (0, 0.95)")

        self.max_new_states_per_trigger = int(max_new_states_per_trigger)
        self.context_blend = float(context_blend)
        self.noise_scale = float(noise_scale)
        self.min_novelty_distance = float(min_novelty_distance)
        self.incoming_prob_mass = float(incoming_prob_mass)
        self.neighbor_links = int(neighbor_links)
        self.unit_normalize = bool(unit_normalize)
        self.max_total_states = max_total_states
        self._counter = 0

    def _synthesize_vector(
        self,
        current_emb: np.ndarray,
        context_vec: np.ndarray | None,
        rng: np.random.Generator,
    ) -> np.ndarray:
        dim = current_emb.shape[0]
        noise = rng.normal(0.0, self.noise_scale, size=dim)
        if context_vec is not None and context_vec.shape == (dim,):
            raw = self.context_blend * context_vec + (1.0 - self.context_blend) * current_emb + noise
        else:
            # Orthogonal exploratory direction away from current_emb
            rand_dir = rng.normal(0.0, 1.0, size=dim)
            denom = float(np.dot(current_emb, current_emb))
            if denom > 1e-12:
                rand_dir = rand_dir - (float(np.dot(rand_dir, current_emb)) / denom) * current_emb
            raw = current_emb + rand_dir * max(self.noise_scale, 0.25)

        if self.unit_normalize:
            norm = float(np.linalg.norm(raw))
            if norm > 1e-12:
                raw = raw / norm
        return raw

    def expand(
        self,
        space: TransitionSpace,
        current_state: StateNode,
        context: Context,
        decision: DecisionOutput,
        step: int,
        rng: np.random.Generator,
    ) -> list[StateNode]:
        if self.max_total_states is not None and space.num_states >= self.max_total_states:
            return []

        added: list[StateNode] = []
        for _ in range(self.max_new_states_per_trigger):
            if self.max_total_states is not None and space.num_states >= self.max_total_states:
                break

            candidate_vec = self._synthesize_vector(current_state.embedding, context.vector, rng)
            existing_embs = space.embeddings_matrix()
            dists = np.linalg.norm(existing_embs - candidate_vec[None, :], axis=1)
            if float(np.min(dists)) < self.min_novelty_distance:
                continue

            self._counter += 1
            new_id = f"expanded_{step}_{self._counter}"
            while space.has_state(new_id):
                self._counter += 1
                new_id = f"expanded_{step}_{self._counter}"

            node = StateNode(
                state_id=new_id,
                label=f"Frontier State {self._counter} (t={step})",
                embedding=candidate_vec,
                payload={
                    "synthesized_from": current_state.state_id,
                    "trigger_confidence": float(decision.confidence),
                    "trigger_step": int(step),
                },
                created_at_step=int(step),
                origin="expanded",
            )

            # Connect incoming edges from current_state + nearest neighbors so new state integrates cleanly
            incoming: dict[str, float] = {current_state.state_id: self.incoming_prob_mass}
            if self.neighbor_links > 0:
                nearest = np.argsort(dists)[: self.neighbor_links]
                neighbor_mass = self.incoming_prob_mass * 0.5
                for n_idx in nearest:
                    nid = space.states[int(n_idx)].state_id
                    if nid not in incoming:
                        incoming[nid] = neighbor_mass

            space.add_state(
                node=node,
                incoming_edges=incoming,
                outgoing_edges=None,
                self_loop_weight=0.15,
                incoming_as_fraction=True,
            )
            added.append(node)

        return added


SemanticGeneratorFn = Callable[
    [TransitionSpace, StateNode, Context, int],
    Sequence[tuple[str, str, dict[str, Any]]],
]


class SemanticCallbackExpander:
    """Content-agnostic semantic frontier expander delegating state synthesis to a callback or SLM."""

    def __init__(
        self,
        generator_fn: SemanticGeneratorFn,
        encoder: StateEncoder,
        incoming_prob_mass: float = 0.35,
        neighbor_links: int = 2,
    ) -> None:
        self.generator_fn = generator_fn
        self.encoder = encoder
        self.incoming_prob_mass = float(incoming_prob_mass)
        self.neighbor_links = int(neighbor_links)

    def expand(
        self,
        space: TransitionSpace,
        current_state: StateNode,
        context: Context,
        decision: DecisionOutput,
        step: int,
        rng: np.random.Generator,
    ) -> list[StateNode]:
        proposals = self.generator_fn(space, current_state, context, step)
        added: list[StateNode] = []
        for state_id, label, payload in proposals:
            if space.has_state(state_id):
                continue
            emb = np.asarray(self.encoder.encode(label, payload), dtype=np.float64)
            existing_embs = space.embeddings_matrix()
            dists = np.linalg.norm(existing_embs - emb[None, :], axis=1)

            enriched_payload = dict(payload)
            enriched_payload.setdefault("synthesized_from", current_state.state_id)
            enriched_payload.setdefault("trigger_confidence", float(decision.confidence))

            node = StateNode(
                state_id=state_id,
                label=label,
                embedding=emb,
                payload=enriched_payload,
                created_at_step=int(step),
                origin="expanded",
            )

            incoming: dict[str, float] = {current_state.state_id: self.incoming_prob_mass}
            if self.neighbor_links > 0:
                nearest = np.argsort(dists)[: self.neighbor_links]
                for n_idx in nearest:
                    nid = space.states[int(n_idx)].state_id
                    if nid not in incoming:
                        incoming[nid] = self.incoming_prob_mass * 0.45

            space.add_state(
                node=node,
                incoming_edges=incoming,
                outgoing_edges=None,
                self_loop_weight=0.15,
                incoming_as_fraction=True,
            )
            added.append(node)

        return added
