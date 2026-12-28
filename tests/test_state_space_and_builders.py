"""Unit tests for TransitionSpace, builders, frontier expanders, and plasticity."""

from __future__ import annotations

import numpy as np
import pytest

from markov_jev.builders import (
    EmbeddingKernelBuilder,
    EmpiricalTraceBuilder,
    LatentPerturbationExpander,
    ProceduralFactorBuilder,
    SemanticCallbackExpander,
)
from markov_jev.plasticity import PlasticityMode, TransitionUpdater
from markov_jev.state_space import TransitionSpace
from markov_jev.types import Context, DecisionOutput, StateNode


def _make_seed_states(n: int = 5, dim: int = 8, seed: int = 0) -> list[StateNode]:
    rng = np.random.default_rng(seed)
    nodes = []
    for i in range(n):
        vec = rng.normal(0.0, 1.0, size=dim)
        vec /= np.linalg.norm(vec)
        nodes.append(StateNode(state_id=f"s{i}", label=f"State {i}", embedding=vec, payload={"idx": i}))
    return nodes


def test_builders_produce_row_stochastic_spaces() -> None:
    states = _make_seed_states(6, dim=6, seed=1)

    emb_space = EmbeddingKernelBuilder(states, bandwidth=1.0, top_k_neighbors=3).build()
    p_emb = emb_space.transition_matrix
    assert p_emb.shape == (6, 6)
    assert np.all(p_emb >= 0.0)
    assert np.allclose(p_emb.sum(axis=1), 1.0)

    traces = [["s0", "s1", "s2", "s3", "s0"], ["s0", "s1", "s1", "s4"]]
    trace_space = EmpiricalTraceBuilder(states, trajectories=traces, smoothing=0.05).build()
    p_trace = trace_space.transition_matrix
    assert np.allclose(p_trace.sum(axis=1), 1.0)
    assert p_trace[0, 1] > p_trace[0, 5]

    proc_space = ProceduralFactorBuilder(
        factors={"mode": ["low", "high"], "policy": ["a", "b", "c"]},
        max_hamming_step=1,
    ).build()
    assert proc_space.num_states == 6
    assert np.allclose(proc_space.transition_matrix.sum(axis=1), 1.0)


def test_dynamic_add_state_and_serialization() -> None:
    states = _make_seed_states(4, dim=6, seed=2)
    space = EmbeddingKernelBuilder(states, bandwidth=1.0).build()

    new_emb = np.ones(6, dtype=np.float64) / np.sqrt(6.0)
    new_node = StateNode(
        state_id="s_new",
        label="Expanded State",
        embedding=new_emb,
        origin="expanded",
        created_at_step=5,
    )
    new_idx = space.add_state(new_node, incoming_edges={"s0": 0.4})
    assert new_idx == 4
    assert space.num_states == 5
    p = space.transition_matrix
    assert p.shape == (5, 5)
    assert np.all(p >= 0.0)
    assert np.allclose(p.sum(axis=1), 1.0)
    # Exact incoming mass check from s0 -> s_new
    assert np.isclose(p[0, 4], 0.4, atol=1e-6)

    # Validation checks
    with pytest.raises(ValueError):
        space.add_state(new_node)
    with pytest.raises(ValueError):
        space.add_state(StateNode(state_id="bad_dim", label="Bad", embedding=np.ones(3)))

    # Roundtrip serialization
    restored = TransitionSpace.from_dict(space.to_dict())
    assert restored.num_states == space.num_states
    assert np.allclose(restored.transition_matrix, space.transition_matrix)


def test_plasticity_dirichlet_and_posterior_ema() -> None:
    states = _make_seed_states(4, dim=6, seed=3)
    space_dir = EmbeddingKernelBuilder(states, bandwidth=1.0).build()
    p_before = space_dir.row_probabilities("s0")

    updater_dir = TransitionUpdater(
        mode=PlasticityMode.DIRICHLET, learning_rate=0.35, decay=0.01, rejection_penalty=0.4
    )
    updater_dir.update(
        space=space_dir,
        source_id="s0",
        proposed_id="s1",
        chosen_id="s2",
        candidate_ids=["s0", "s1", "s2", "s3"],
        posterior_probs=np.array([0.05, 0.05, 0.85, 0.05]),
        accepted=False,
    )
    p_after = space_dir.row_probabilities("s0")
    assert np.isclose(np.sum(p_after), 1.0)
    assert p_after[2] > p_before[2]
    assert p_after[1] < p_before[1]

    space_ema = EmbeddingKernelBuilder(states, bandwidth=1.0).build()
    p_ema_before = space_ema.row_probabilities("s0")
    updater_ema = TransitionUpdater(mode=PlasticityMode.POSTERIOR_EMA, learning_rate=0.5)
    updater_ema.update(
        space=space_ema,
        source_id="s0",
        proposed_id="s1",
        chosen_id="s3",
        candidate_ids=["s0", "s1", "s2", "s3"],
        posterior_probs=np.array([0.0, 0.0, 0.0, 1.0]),
        accepted=False,
    )
    p_ema_after = space_ema.row_probabilities("s0")
    assert np.isclose(np.sum(p_ema_after), 1.0)
    assert p_ema_after[3] > p_ema_before[3]


def test_latent_and_semantic_expanders() -> None:
    dim = 8
    rng = np.random.default_rng(7)
    # Seed states restricted strictly to first 3 axes
    seed_states = []
    for i in range(3):
        vec = np.zeros(dim, dtype=np.float64)
        vec[i] = 1.0
        seed_states.append(StateNode(state_id=f"seed_{i}", label=f"Seed {i}", embedding=vec))
    space = EmbeddingKernelBuilder(seed_states, bandwidth=1.0).build()

    # Unseen orthogonal context along axis 6
    novel_ctx_vec = np.zeros(dim, dtype=np.float64)
    novel_ctx_vec[6] = 1.0
    ctx = Context(vector=novel_ctx_vec, step=10)
    dummy_dec = DecisionOutput(
        accept_prob=0.1,
        candidate_probs=np.array([0.4, 0.3, 0.3]),
        candidate_utilities=np.array([0.1, 0.0, 0.0]),
        confidence=0.12,
    )

    expander = LatentPerturbationExpander(min_novelty_distance=0.3, noise_scale=0.02)
    added = expander.expand(space, space.get_state("seed_0"), ctx, dummy_dec, step=10, rng=rng)
    assert len(added) == 1
    assert space.num_states == 4
    assert float(np.dot(added[0].embedding, novel_ctx_vec)) > 0.75

    # Repeating expansion at exact same context should suppress near-duplicates
    added_dup = expander.expand(space, space.get_state("seed_0"), ctx, dummy_dec, step=11, rng=rng)
    assert len(added_dup) == 0

    # SemanticCallbackExpander test
    class _StubEncoder:
        def encode(self, label: str, payload: dict) -> np.ndarray:
            v = np.zeros(dim, dtype=np.float64)
            v[7] = 1.0
            return v

    sem_expander = SemanticCallbackExpander(
        generator_fn=lambda sp, cur, c, st: [("sem_new", "Edge Scrubbing", {"severity": "high"})],
        encoder=_StubEncoder(),
    )
    sem_added = sem_expander.expand(space, space.get_state("seed_0"), ctx, dummy_dec, step=12, rng=rng)
    assert len(sem_added) == 1
    assert space.has_state("sem_new")
    assert np.allclose(space.transition_matrix.sum(axis=1), 1.0)
