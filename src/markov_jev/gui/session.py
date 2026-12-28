"""Thread-safe interactive simulation session backing Markov-JEV Studio GUI."""

from __future__ import annotations

import threading
from typing import Any

import numpy as np

from markov_jev.builders import (
    EmbeddingKernelBuilder,
    FrontierExpander,
    LatentPerturbationExpander,
    SemanticCallbackExpander,
)
from markov_jev.decision import (
    DecisionModel,
    LocalServerLogitJevModel,
    NeuralEnergyJevModel,
    probe_local_server,
)
from markov_jev.engine import CouplingMode, EngineConfig, MarkovJevEngine
from markov_jev.metrics import summarize_trajectory
from markov_jev.plasticity import PlasticityMode, TransitionUpdater
from markov_jev.state_space import TransitionSpace
from markov_jev.types import Context, StateNode, StepRecord
from markov_jev.utils import device_summary

INCIDENT_DIM = 6


class _IncidentCapabilityEncoder:
    """Maps operational state payloads into normalized R^6 capability vectors."""

    def encode(self, label: str, payload: dict[str, Any]) -> np.ndarray:
        vec = np.asarray(payload.get("capability_vec", np.zeros(INCIDENT_DIM)), dtype=np.float64)
        norm = float(np.linalg.norm(vec))
        return vec / norm if norm > 1e-12 else vec


def _build_incident_space(encoder: _IncidentCapabilityEncoder) -> TransitionSpace:
    seed_defs = [
        (
            "passive_telemetry",
            "Passive Telemetry",
            {
                "risk": "low",
                "summary": "Collect distributed traces and baseline latency metrics.",
                "capability_vec": [0.95, 0.25, 0.10, 0.05, 0.05, 0.0],
            },
        ),
        (
            "adaptive_rate_limit",
            "Adaptive Rate-Limiting",
            {
                "risk": "low",
                "summary": "Throttle bursty API clients dynamically at ingress.",
                "capability_vec": [0.35, 0.92, 0.15, 0.05, 0.10, 0.0],
            },
        ),
        (
            "replica_failover",
            "Replica Failover",
            {
                "risk": "medium",
                "summary": "Promote healthy read-replica and drain contended primary.",
                "capability_vec": [0.10, 0.15, 0.96, 0.15, 0.20, 0.0],
            },
        ),
        (
            "canary_rollback",
            "Canary Rollback",
            {
                "risk": "medium",
                "summary": "Revert recent canary release and restore previous stable build.",
                "capability_vec": [0.15, 0.10, 0.25, 0.95, 0.15, 0.0],
            },
        ),
        (
            "readonly_degraded",
            "Read-Only Degraded",
            {
                "risk": "high",
                "summary": "Shed mutating writes to preserve core read availability.",
                "capability_vec": [0.05, 0.25, 0.30, 0.15, 0.92, 0.0],
            },
        ),
    ]
    nodes = [
        StateNode(
            state_id=sid,
            label=label,
            embedding=encoder.encode(label, payload),
            payload=payload,
            created_at_step=0,
            origin="seed",
        )
        for sid, label, payload in seed_defs
    ]
    return EmbeddingKernelBuilder(
        states=nodes,
        bandwidth=0.95,
        top_k_neighbors=5,
        self_loop_prob=0.12,
        prior_concentration=8.0,
    ).build()


def _incident_frontier_generator(
    space: TransitionSpace,
    current_state: StateNode,
    context: Context,
    step: int,
) -> list[tuple[str, str, dict[str, Any]]]:
    catalog = [
        (
            "edge_signature_scrub",
            "Edge Signature Scrubbing",
            {
                "risk": "medium",
                "summary": "Purge poisoned CDN cache keys and enforce strict signed header verification.",
                "capability_vec": [0.10, 0.20, 0.05, 0.05, 0.05, 0.97],
            },
        ),
        (
            "crypto_token_challenge",
            "Crypto Token Challenge",
            {
                "risk": "medium",
                "summary": "Issue stateless proof-of-possession token-bucket challenges at edge PoPs.",
                "capability_vec": [0.10, 0.30, 0.05, 0.05, 0.10, 0.94],
            },
        ),
    ]
    return [item for item in catalog if not space.has_state(item[0])]


def _train_incident_neural_jev(seed: int = 42) -> NeuralEnergyJevModel:
    rng = np.random.default_rng(seed)
    model = NeuralEnergyJevModel(embedding_dim=INCIDENT_DIM, hidden_dim=48, seed=seed)
    source_embs, cand_embs_list, markov_probs_list = [], [], []
    context_vecs, best_indices, accept_targets_list = [], [], []

    for ep in range(220):
        k = int(rng.integers(4, 7))
        ctx = np.zeros(INCIDENT_DIM, dtype=np.float64)
        active = int(rng.integers(0, 5))
        ctx[active] = 1.0
        ctx[:5] += rng.normal(0.0, 0.14, size=5)
        ctx /= max(float(np.linalg.norm(ctx)), 1e-8)

        src = np.zeros(INCIDENT_DIM, dtype=np.float64)
        src[active if ep % 2 == 0 else int(rng.integers(0, 5))] = 1.0

        mismatch = (ep % 4 == 0)
        cands = np.zeros((k, INCIDENT_DIM), dtype=np.float64)
        for j in range(k):
            if j == 0 and not mismatch and ep % 2 == 0:
                cands[j] = src.copy()
                continue
            v = np.zeros(INCIDENT_DIM, dtype=np.float64)
            if mismatch:
                v[(active + 1 + (j % 4)) % 5] = 1.0
            elif j < 2:
                v[active] = 1.0
            else:
                v[int(rng.integers(0, 5))] = 1.0
            v[:5] += rng.normal(0.0, 0.15, size=5)
            v /= max(float(np.linalg.norm(v)), 1e-8)
            cands[j] = v

        mprobs = rng.dirichlet(np.ones(k))
        align = cands @ ctx
        best_idx = int(np.argmax(align))
        acc_p = 1.0 / (1.0 + np.exp(-9.0 * (align - 0.55)))
        acc_y = (rng.random(k) < acc_p).astype(np.float64)

        source_embs.append(src)
        cand_embs_list.append(cands)
        markov_probs_list.append(mprobs)
        context_vecs.append(ctx)
        best_indices.append(best_idx)
        accept_targets_list.append(acc_y)

    model.fit_rlcd(
        source_embs=source_embs,
        cand_embs_list=cand_embs_list,
        markov_probs_list=markov_probs_list,
        context_vecs=context_vecs,
        best_indices=best_indices,
        accept_targets_list=accept_targets_list,
        epochs=35,
        seed=seed,
    )
    return model


def _build_nonstationary_assets(
    seed: int = 42,
) -> tuple[TransitionSpace, NeuralEnergyJevModel, np.ndarray]:
    dim = 16
    rng = np.random.default_rng(0)
    q, _ = np.linalg.qr(rng.normal(0.0, 1.0, size=(dim, 6)))
    centroids = q.T  # (6, 16)

    rng_s = np.random.default_rng(10)
    states: list[StateNode] = []
    for r in range(3):
        for v in range(4):
            noise = rng_s.normal(0.0, 0.18, size=dim)
            for unseen in range(3, 6):
                noise -= float(np.dot(noise, centroids[unseen])) * centroids[unseen]
            emb = centroids[r] + noise
            emb /= float(np.linalg.norm(emb))
            states.append(
                StateNode(
                    state_id=f"r{r}_v{v}",
                    label=f"R{r}·V{v}",
                    embedding=emb,
                    payload={"regime": r, "variant": v},
                    created_at_step=0,
                    origin="seed",
                )
            )
    space = EmbeddingKernelBuilder(
        states=states, bandwidth=0.85, top_k_neighbors=8, self_loop_prob=0.10, prior_concentration=10.0
    ).build()

    # Train compact shared RLCD neural JEV model strictly on regimes 0..2
    model = NeuralEnergyJevModel(embedding_dim=dim, hidden_dim=48, seed=seed)
    rng_t = np.random.default_rng(seed)
    known = centroids[:3]
    source_embs, cand_embs_list, markov_probs_list = [], [], []
    context_vecs, best_indices, accept_targets_list = [], [], []
    for ep in range(220):
        k = int(rng_t.integers(5, 9))
        active_r = int(rng_t.integers(0, 3))
        ctx = known[active_r] + rng_t.normal(0.0, 0.06, size=dim)
        ctx = (known @ ctx) @ known
        ctx /= max(float(np.linalg.norm(ctx)), 1e-8)

        src = known[active_r if ep % 2 == 0 else int(rng_t.integers(0, 3))] + rng_t.normal(0.0, 0.18, size=dim)
        src /= max(float(np.linalg.norm(src)), 1e-8)

        mismatch = (ep % 4 == 0)
        cands = np.zeros((k, dim), dtype=np.float64)
        for j in range(k):
            if j == 0 and not mismatch and ep % 2 == 0:
                cands[j] = src.copy()
                continue
            if mismatch:
                vec = known[(active_r + 1 + (j % 2)) % 3] + rng_t.normal(0.0, 0.18, size=dim)
            elif j < 3:
                vec = known[active_r] + rng_t.normal(0.0, 0.20, size=dim)
            else:
                vec = known[int(rng_t.integers(0, 3))] + rng_t.normal(0.0, 0.22, size=dim)
            vec /= max(float(np.linalg.norm(vec)), 1e-8)
            cands[j] = vec

        mprobs = rng_t.dirichlet(np.ones(k))
        align = cands @ ctx
        best_idx = int(np.argmax(align))
        acc_p = 1.0 / (1.0 + np.exp(-10.0 * (align - 0.58)))
        acc_y = (rng_t.random(k) < acc_p).astype(np.float64)

        source_embs.append(src)
        cand_embs_list.append(cands)
        markov_probs_list.append(mprobs)
        context_vecs.append(ctx)
        best_indices.append(best_idx)
        accept_targets_list.append(acc_y)

    model.fit_rlcd(
        source_embs=source_embs,
        cand_embs_list=cand_embs_list,
        markov_probs_list=markov_probs_list,
        context_vecs=context_vecs,
        best_indices=best_indices,
        accept_targets_list=accept_targets_list,
        epochs=35,
        seed=seed,
    )
    return space, model, centroids


class MarkovJevStudioSession:
    """Stateful, thread-safe interactive simulation controller for Markov-JEV Studio."""

    def __init__(self, scenario: str = "incident", seed: int = 2026) -> None:
        self._lock = threading.Lock()
        self._seed = int(seed)
        self._incident_encoder = _IncidentCapabilityEncoder()
        self._cached_models: dict[str, NeuralEnergyJevModel] = {}
        self._cached_centroids: np.ndarray | None = None

        # Active mutable configuration
        self.scenario: str = scenario
        self.backend_kind: str = "neural"
        self.server_url: str = "http://127.0.0.1:8080/v1"
        self.server_model: str = "local-model"
        self.plasticity_mode: PlasticityMode = PlasticityMode.DIRICHLET
        self.plasticity_lr: float = 0.35

        self._initial_space: TransitionSpace
        self._space: TransitionSpace
        self._engine: MarkovJevEngine
        self._decision_model: DecisionModel
        self._expander: FrontierExpander
        self._updater: TransitionUpdater
        self._current_state_id: str = ""
        self._history_ids: list[str] = []
        self._records: list[StepRecord] = []
        self._contexts: list[Context] = []
        self._visit_counts: dict[str, int] = {}
        self._injected_queue: list[str] = []
        self._ctx_rng = np.random.default_rng(self._seed)
        self._last_error: str | None = None

        self.reset(scenario=scenario)

    def _get_neural_model(self, scenario: str) -> NeuralEnergyJevModel:
        if scenario not in self._cached_models:
            if scenario == "incident":
                self._cached_models[scenario] = _train_incident_neural_jev(seed=42)
            else:
                _, model, centroids = _build_nonstationary_assets(seed=42)
                self._cached_models[scenario] = model
                self._cached_centroids = centroids
        return self._cached_models[scenario]

    def _resolve_decision_model(self) -> DecisionModel:
        if self.backend_kind == "local_server":
            return LocalServerLogitJevModel(
                model=self.server_model,
                base_url=self.server_url,
                timeout=15.0,
            )
        return self._get_neural_model(self.scenario)

    def reset(self, scenario: str | None = None) -> dict[str, Any]:
        with self._lock:
            if scenario is not None:
                if scenario not in {"incident", "nonstationary"}:
                    raise ValueError(f"Unsupported scenario '{scenario}'")
                self.scenario = scenario

            self._ctx_rng = np.random.default_rng(self._seed)
            self._injected_queue.clear()
            self._last_error = None

            if self.scenario == "incident":
                self._initial_space = _build_incident_space(self._incident_encoder)
                self._expander = SemanticCallbackExpander(
                    generator_fn=_incident_frontier_generator,
                    encoder=self._incident_encoder,
                    incoming_prob_mass=0.40,
                    neighbor_links=2,
                )
                start_id = "passive_telemetry"
                exp_thresh = 0.48
            else:
                base_space, model, centroids = _build_nonstationary_assets(seed=42)
                self._cached_models["nonstationary"] = model
                self._cached_centroids = centroids
                self._initial_space = base_space
                self._expander = LatentPerturbationExpander(
                    max_new_states_per_trigger=2,
                    context_blend=0.92,
                    noise_scale=0.16,
                    min_novelty_distance=0.22,
                    incoming_prob_mass=0.35,
                    neighbor_links=3,
                    max_total_states=30,
                )
                start_id = "r0_v0"
                exp_thresh = 0.45

            self._space = self._initial_space.clone()
            self._decision_model = self._resolve_decision_model()
            self._updater = TransitionUpdater(
                mode=self.plasticity_mode,
                learning_rate=self.plasticity_lr,
                decay=0.015,
                rejection_penalty=0.35,
            )
            cfg = EngineConfig(
                coupling_mode=CouplingMode.PROPOSAL_GATE,
                beta=0.50,
                lam=1.0,
                top_k_candidates=None,
                stochastic_gate=True,
                deterministic_override=False,
                enable_expansion=True,
                expansion_confidence_threshold=exp_thresh,
                seed=self._seed,
            )
            self._engine = MarkovJevEngine(
                space=self._space,
                decision_model=self._decision_model,
                config=cfg,
                expander=self._expander,
                updater=self._updater,
            )
            self._current_state_id = start_id
            self._history_ids = [start_id]
            self._records = []
            self._contexts = []
            self._visit_counts = {s.state_id: (1 if s.state_id == start_id else 0) for s in self._space.states}
            return self._snapshot_unlocked()

    def update_config(self, params: dict[str, Any]) -> dict[str, Any]:
        with self._lock:
            cfg = self._engine.config
            if "coupling_mode" in params:
                cfg.coupling_mode = CouplingMode(str(params["coupling_mode"]))
            if "beta" in params:
                cfg.beta = float(np.clip(float(params["beta"]), 0.0, 2.5))
            if "lam" in params:
                cfg.lam = float(np.clip(float(params["lam"]), 0.0, 3.0))
            if "expansion_confidence_threshold" in params:
                cfg.expansion_confidence_threshold = float(
                    np.clip(float(params["expansion_confidence_threshold"]), 0.05, 0.95)
                )
            if "enable_expansion" in params:
                cfg.enable_expansion = bool(params["enable_expansion"])
            if "stochastic_gate" in params:
                cfg.stochastic_gate = bool(params["stochastic_gate"])
            if "deterministic_override" in params:
                cfg.deterministic_override = bool(params["deterministic_override"])
            if "plasticity_mode" in params:
                self.plasticity_mode = PlasticityMode(str(params["plasticity_mode"]))
                self._updater.mode = self.plasticity_mode
            if "learning_rate" in params:
                self.plasticity_lr = float(np.clip(float(params["learning_rate"]), 0.0, 1.0))
                self._updater.learning_rate = self.plasticity_lr

            backend_changed = False
            if "backend_kind" in params:
                kind = str(params["backend_kind"])
                if kind not in {"neural", "local_server"}:
                    raise ValueError(f"Unsupported backend_kind '{kind}'")
                self.backend_kind = kind
                backend_changed = True
            if "server_url" in params:
                self.server_url = str(params["server_url"]).strip() or "http://127.0.0.1:8080/v1"
                backend_changed = True
            if "server_model" in params:
                self.server_model = str(params["server_model"]).strip() or "local-model"
                backend_changed = True

            if backend_changed:
                self._decision_model = self._resolve_decision_model()
                self._engine.decision_model = self._decision_model
                self._last_error = None

            return self._snapshot_unlocked()

    def inject_context(self, preset: str, duration: int = 4) -> dict[str, Any]:
        with self._lock:
            self._injected_queue = [str(preset)] * max(1, int(duration))
            return self._snapshot_unlocked()

    def _next_context(self, step_idx: int) -> Context:
        override = self._injected_queue.pop(0) if self._injected_queue else None

        if self.scenario == "incident":
            def _u(vals: list[float]) -> np.ndarray:
                arr = np.asarray(vals, dtype=np.float64)
                return arr / float(np.linalg.norm(arr))

            mode = override
            if mode is None:
                phase_slot = (step_idx % 24)
                if phase_slot < 8:
                    mode = "nominal"
                elif phase_slot < 12:
                    mode = "db_contention"
                elif phase_slot < 16:
                    mode = "canary_fault"
                else:
                    mode = "novel_cascade"

            if mode == "nominal":
                vec = _u([0.85, 0.50, 0.10, 0.05, 0.05, 0.0]) if step_idx % 2 == 0 else _u([0.55, 0.82, 0.10, 0.05, 0.05, 0.0])
                text = "Nominal traffic with minor ingress micro-bursts; DB and error budgets healthy."
                phase = "I: Nominal"
            elif mode == "db_contention":
                vec = _u([0.10, 0.15, 0.97, 0.15, 0.15, 0.0])
                text = "Primary DB write-lock contention spiking p99 latency > 1800ms; replicas healthy."
                phase = "II: DB Contention"
            elif mode == "canary_fault":
                vec = _u([0.15, 0.10, 0.20, 0.96, 0.10, 0.0])
                text = "Newly deployed canary v4.18 throwing 502 serialization errors on checkout path."
                phase = "II: Canary Fault"
            else:
                vec = _u([0.05, 0.15, 0.05, 0.05, 0.05, 0.98])
                text = (
                    "NOVEL CASCADE: Coordinated credential-stuffing + poisoned CDN edge cache "
                    "headers bypassing rate-limits; requires cryptographic edge defense."
                )
                phase = "III: Novel Cascade"

            return Context(vector=vec, text=text, step=step_idx, metadata={"phase": phase, "preset": mode})

        # Non-stationary 16D unit-sphere scenario
        assert self._cached_centroids is not None
        if override == "unseen_regime":
            regime_idx = 3 + ((step_idx // 4) % 3)
            phase = f"Injected Unseen Regime {regime_idx}"
        elif override == "known_regime":
            regime_idx = (step_idx // 4) % 3
            phase = f"Injected Known Regime {regime_idx}"
        else:
            slot = step_idx % 48
            if slot < 24:
                regime_idx = (slot // 8) % 3
                phase = f"Phase I · Known Regime {regime_idx}"
            else:
                regime_idx = 3 + ((slot - 24) // 8) % 3
                phase = f"Phase II · Unseen Regime {regime_idx}"

        vec = self._cached_centroids[regime_idx] + self._ctx_rng.normal(0.0, 0.015, size=16)
        vec /= float(np.linalg.norm(vec))
        return Context(
            vector=vec,
            text=f"16D latent environment context aligned with orthogonal regime centroid μ_{regime_idx}.",
            step=step_idx,
            metadata={"phase": phase, "true_regime": regime_idx},
        )

    def _compute_reward(self, node: StateNode, ctx: Context) -> float:
        if ctx.vector is None:
            return 0.0
        align = float(np.dot(node.embedding, ctx.vector))
        repeat_pen = 0.25 if (self._history_ids and self._history_ids[-1] == node.state_id) else 0.0
        recent = self._history_ids[-4:]
        staleness = 0.12 * (recent.count(node.state_id) / max(len(recent), 1))
        return align - repeat_pen - staleness

    def step(self, count: int = 1) -> dict[str, Any]:
        with self._lock:
            n_steps = max(1, min(int(count), 50))
            self._last_error = None
            for _ in range(n_steps):
                t = len(self._records)
                ctx = self._next_context(t)
                try:
                    next_id, rec = self._engine.step(self._current_state_id, ctx, step_idx=t)
                except Exception as exc:
                    self._last_error = f"{type(exc).__name__}: {exc}"
                    break
                chosen_node = self._space.get_state(next_id)
                rec.reward = self._compute_reward(chosen_node, ctx)
                rec.metadata["context_text"] = ctx.text or ""
                rec.metadata["context_phase"] = str(ctx.metadata.get("phase", ""))

                self._records.append(rec)
                self._contexts.append(ctx)
                self._history_ids.append(next_id)
                self._current_state_id = next_id
                for s in self._space.states:
                    self._visit_counts.setdefault(s.state_id, 0)
                self._visit_counts[next_id] = self._visit_counts.get(next_id, 0) + 1

            return self._snapshot_unlocked()

    def get_snapshot(self) -> dict[str, Any]:
        with self._lock:
            return self._snapshot_unlocked()

    def _snapshot_unlocked(self) -> dict[str, Any]:
        p_curr = self._space.transition_matrix
        p_init = self._initial_space.transition_matrix
        n = self._space.num_states
        n0 = self._initial_space.num_states

        p_init_pad = np.zeros((n, n), dtype=np.float64)
        p_init_pad[:n0, :n0] = p_init
        p_delta = p_curr - p_init_pad

        last_rec = self._records[-1] if self._records else None
        proposed_id = last_rec.proposed_id if last_rec else None
        chosen_id = last_rec.chosen_id if last_rec else None

        nodes = []
        for idx, s in enumerate(self._space.states):
            outgoing = [
                {
                    "target_id": self._space.states[j].state_id,
                    "target_label": self._space.states[j].label,
                    "prob": round(float(p_curr[idx, j]), 4),
                    "delta": round(float(p_delta[idx, j]), 4),
                }
                for j in np.argsort(p_curr[idx])[::-1][:5]
                if p_curr[idx, j] >= 0.01
            ]
            nodes.append(
                {
                    "id": s.state_id,
                    "label": s.label,
                    "origin": s.origin,
                    "created_at_step": s.created_at_step,
                    "payload": {k: v for k, v in s.payload.items() if k != "capability_vec"},
                    "visit_count": int(self._visit_counts.get(s.state_id, 0)),
                    "is_current": s.state_id == self._current_state_id,
                    "is_proposed": s.state_id == proposed_id,
                    "is_chosen": s.state_id == chosen_id,
                    "outgoing_top": outgoing,
                }
            )

        edges = []
        for i in range(n):
            for j in range(n):
                if i == j:
                    continue
                prob = float(p_curr[i, j])
                if prob >= 0.04:
                    edges.append(
                        {
                            "source": self._space.states[i].state_id,
                            "target": self._space.states[j].state_id,
                            "prob": round(prob, 4),
                            "delta": round(float(p_delta[i, j]), 4),
                            "is_expanded": (
                                self._space.states[i].origin == "expanded"
                                or self._space.states[j].origin == "expanded"
                            ),
                        }
                    )

        last_step_obj: dict[str, Any] | None = None
        if last_rec is not None:
            mode = last_rec.metadata.get("mode", "")
            if mode == CouplingMode.PURE_MARKOV.value:
                verdict = "pure_markov"
            elif mode == CouplingMode.PURE_GREEDY_DECISION.value:
                verdict = "pure_greedy"
            elif last_rec.expanded_state_ids:
                verdict = (
                    "expanded_and_accepted"
                    if last_rec.accepted_proposal
                    else "expanded_and_overridden"
                )
            elif last_rec.accepted_proposal:
                verdict = "accepted"
            else:
                verdict = "overridden"

            last_step_obj = {
                "step": last_rec.step,
                "context_phase": last_rec.metadata.get("context_phase", ""),
                "context_text": last_rec.metadata.get("context_text", ""),
                "source_id": last_rec.source_id,
                "source_label": last_rec.metadata.get("source_label", last_rec.source_id),
                "proposed_id": last_rec.proposed_id,
                "proposed_label": last_rec.metadata.get("proposed_label", last_rec.proposed_id),
                "chosen_id": last_rec.chosen_id,
                "chosen_label": last_rec.metadata.get("chosen_label", last_rec.chosen_id),
                "accepted_proposal": last_rec.accepted_proposal,
                "verdict": verdict,
                "accept_prob": round(last_rec.accept_prob, 4),
                "confidence": round(last_rec.confidence, 4),
                "expansion_threshold": round(
                    float(
                        last_rec.metadata.get(
                            "expansion_threshold",
                            self._engine.config.expansion_confidence_threshold,
                        )
                    ),
                    4,
                ),
                "proposed_markov_prob": round(last_rec.proposed_markov_prob, 4),
                "chosen_posterior_prob": round(last_rec.chosen_posterior_prob, 4),
                "expanded_state_ids": list(last_rec.expanded_state_ids),
                "reward": round(float(last_rec.reward or 0.0), 4),
                "candidates_breakdown": last_rec.metadata.get("candidates_breakdown", []),
            }

        summary = (
            summarize_trajectory(
                self._records,
                initial_space=self._initial_space,
                final_space=self._space,
            ).to_dict()
            if self._records
            else {
                "num_steps": 0,
                "mean_reward": 0.0,
                "cumulative_reward": 0.0,
                "visitation_entropy": 0.0,
                "effective_visited_states": 1.0,
                "unique_states_visited": 1,
                "repeat_rate": 0.0,
                "proposal_acceptance_rate": 0.0,
                "num_expansions": 0,
                "final_num_states": n,
                "mean_transition_kl": 0.0,
            }
        )

        audit_log = [
            {
                "step": r.step,
                "phase": r.metadata.get("context_phase", ""),
                "source_label": r.metadata.get("source_label", r.source_id),
                "proposed_label": r.metadata.get("proposed_label", r.proposed_id),
                "chosen_label": r.metadata.get("chosen_label", r.chosen_id),
                "proposed_p": round(r.proposed_markov_prob, 3),
                "accept_prob": round(r.accept_prob, 3),
                "confidence": round(r.confidence, 3),
                "accepted": r.accepted_proposal,
                "expanded": list(r.expanded_state_ids),
                "reward": round(float(r.reward or 0.0), 3),
                "num_states": r.num_states_in_T,
            }
            for r in reversed(self._records[-40:])
        ]

        cfg = self._engine.config
        return {
            "scenario": self.scenario,
            "step_count": len(self._records),
            "last_error": self._last_error,
            "queued_injection": self._injected_queue[0] if self._injected_queue else None,
            "device_info": device_summary(),
            "config": {
                "coupling_mode": cfg.coupling_mode.value,
                "beta": cfg.beta,
                "lam": cfg.lam,
                "expansion_confidence_threshold": cfg.expansion_confidence_threshold,
                "enable_expansion": cfg.enable_expansion,
                "stochastic_gate": cfg.stochastic_gate,
                "deterministic_override": cfg.deterministic_override,
                "plasticity_mode": self.plasticity_mode.value,
                "learning_rate": self.plasticity_lr,
                "backend_kind": self.backend_kind,
                "server_url": self.server_url,
                "server_model": self.server_model,
            },
            "nodes": nodes,
            "edges": edges,
            "matrices": {
                "state_ids": [s.state_id for s in self._space.states],
                "labels": [s.label for s in self._space.states],
                "p_current": np.round(p_curr, 4).tolist(),
                "p_initial_padded": np.round(p_init_pad, 4).tolist(),
                "p_delta": np.round(p_delta, 4).tolist(),
            },
            "last_step": last_step_obj,
            "series": {
                "steps": [r.step for r in self._records],
                "rewards": [round(float(r.reward or 0.0), 4) for r in self._records],
                "confidences": [round(r.confidence, 4) for r in self._records],
                "accept_probs": [round(r.accept_prob, 4) for r in self._records],
                "num_states": [r.num_states_in_T for r in self._records],
                "expanded_steps": [r.step for r in self._records if r.expanded_state_ids],
            },
            "summary": summary,
            "audit_log": audit_log,
        }

    def probe_backend_server(self, base_url: str | None = None) -> dict[str, Any]:
        target = base_url or self.server_url
        return probe_local_server(base_url=target, timeout=0.8)
