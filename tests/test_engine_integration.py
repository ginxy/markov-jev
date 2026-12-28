"""Integration tests for MarkovJevEngine across coupling modes, expansion, and metrics."""

from __future__ import annotations

import numpy as np

from markov_jev.builders import EmbeddingKernelBuilder, LatentPerturbationExpander
from markov_jev.decision import NeuralEnergyJevModel
from markov_jev.engine import CouplingMode, EngineConfig, MarkovJevEngine
from markov_jev.metrics import aggregate_multi_seed, summarize_trajectory
from markov_jev.plasticity import PlasticityMode, TransitionUpdater
from markov_jev.types import Context, StateNode


def _make_two_phase_setup(dim: int = 10) -> tuple:
    # 6 initial states spanning axes 0..2
    states = []
    rng = np.random.default_rng(7)
    for axis in range(3):
        for v_idx in range(2):
            vec = np.zeros(dim, dtype=np.float64)
            vec[axis] = 1.0
            vec += rng.normal(0.0, 0.12, size=dim)
            vec /= np.linalg.norm(vec)
            states.append(StateNode(state_id=f"r{axis}_v{v_idx}", label=f"Regime {axis} v{v_idx}", embedding=vec))

    space = EmbeddingKernelBuilder(states, bandwidth=1.0, top_k_neighbors=6).build()
    model, _ = NeuralEnergyJevModel.from_metric_calibration(
        embedding_dim=dim, n_episodes=200, device="cpu", seed=17
    )

    contexts: list[Context] = []
    for t in range(40):
        c = np.zeros(dim, dtype=np.float64)
        # First half: seen axis 0/1; second half: unseen orthogonal axis 7
        axis = (t // 10) % 2 if t < 20 else 7
        c[axis] = 1.0
        contexts.append(Context(vector=c, step=t))

    def reward_fn(node: StateNode, ctx: Context, history: list[str]) -> float:
        assert ctx.vector is not None
        align = float(np.dot(node.embedding, ctx.vector))
        repeat_pen = 0.25 if (history and history[-1] == node.state_id) else 0.0
        return align - repeat_pen

    return space, model, contexts, reward_fn


def test_all_coupling_modes_and_reproducibility() -> None:
    base_space, model, contexts, reward_fn = _make_two_phase_setup()

    for mode in (
        CouplingMode.PURE_MARKOV,
        CouplingMode.PURE_GREEDY_DECISION,
        CouplingMode.PROPOSAL_GATE,
        CouplingMode.POSTERIOR_FUSION,
    ):
        cfg = EngineConfig(coupling_mode=mode, enable_expansion=False, seed=99)
        e1 = MarkovJevEngine(base_space.clone(), None if mode == CouplingMode.PURE_MARKOV else model, cfg)
        e2 = MarkovJevEngine(base_space.clone(), None if mode == CouplingMode.PURE_MARKOV else model, cfg)

        r1 = e1.rollout("r0_v0", contexts[:20], reward_fn=reward_fn)
        r2 = e2.rollout("r0_v0", contexts[:20], reward_fn=reward_fn)

        assert len(r1) == 20
        assert [x.chosen_id for x in r1] == [x.chosen_id for x in r2]
        summary = summarize_trajectory(r1, initial_space=base_space, final_space=e1.space)
        assert summary.num_steps == 20
        assert summary.visitation_entropy >= 0.0


def test_online_frontier_expansion_and_plasticity_improve_unseen_regime() -> None:
    base_space, model, contexts, reward_fn = _make_two_phase_setup()

    static_engine = MarkovJevEngine(
        space=base_space.clone(),
        decision_model=model,
        config=EngineConfig(
            coupling_mode=CouplingMode.PROPOSAL_GATE,
            enable_expansion=False,
            seed=21,
        ),
    )
    static_records = static_engine.rollout("r0_v0", contexts, reward_fn=reward_fn)
    static_summary = summarize_trajectory(static_records, phase_split=20)

    dynamic_space = base_space.clone()
    dynamic_engine = MarkovJevEngine(
        space=dynamic_space,
        decision_model=model,
        config=EngineConfig(
            coupling_mode=CouplingMode.PROPOSAL_GATE,
            enable_expansion=True,
            expansion_confidence_threshold=0.45,
            seed=21,
        ),
        expander=LatentPerturbationExpander(min_novelty_distance=0.25, incoming_prob_mass=0.35),
        updater=TransitionUpdater(mode=PlasticityMode.DIRICHLET, learning_rate=0.25),
    )
    dynamic_records = dynamic_engine.rollout("r0_v0", contexts, reward_fn=reward_fn)
    dynamic_summary = summarize_trajectory(
        dynamic_records,
        initial_space=base_space,
        final_space=dynamic_space,
        phase_split=20,
    )

    assert dynamic_summary.num_expansions >= 1
    assert dynamic_summary.final_num_states > base_space.num_states
    assert dynamic_summary.phase2_mean_reward > static_summary.phase2_mean_reward + 0.30
    assert dynamic_summary.mean_transition_kl > 0.0

    agg = aggregate_multi_seed([static_summary, dynamic_summary])
    assert "mean_reward" in agg and "ci95" in agg["mean_reward"]
