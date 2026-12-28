"""Semantic Case Study: Adaptive Autonomous Incident Controller under Evolving Threats.

Demonstrates how a partial initial state-transition graph T_0 (5 operational regimes)
coupled with a Decision Model ('JEV') and Semantic Frontier Expansion handles:
  - Phase I   (t = 0..7)  : Nominal & micro-burst load (stochastic healthy probing accepted)
  - Phase II  (t = 8..15) : Database contention & canary regression (JEV overrides complacent proposals)
  - Phase III (t = 16..23): Unseen coordinated cache-poisoning + credential-stuffing cascade
                            absent from T_0 -> low confidence triggers Semantic Frontier Expansion,
                            minting novel defensive states into T_t and rewiring P_t via plasticity.

Supports three local decision backends:
  - Default (offline deterministic): RLCD-calibrated NeuralEnergyJevModel on semantic capability axes
  - --hf-model <id>                : TransformersLogitJevModel (local HuggingFace causal LM on GPU)
  - --server-url <url> --model <m> : LocalServerLogitJevModel (llama.cpp Vulkan/ROCm or Ollama)
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from markov_jev.builders import EmbeddingKernelBuilder, SemanticCallbackExpander
from markov_jev.decision import (
    DecisionModel,
    LocalServerLogitJevModel,
    NeuralEnergyJevModel,
    TransformersLogitJevModel,
)
from markov_jev.engine import CouplingMode, EngineConfig, MarkovJevEngine
from markov_jev.plasticity import PlasticityMode, TransitionUpdater
from markov_jev.state_space import TransitionSpace
from markov_jev.types import Context, StateNode, StepRecord

# Semantic capability axes:
# [0: observability, 1: traffic_shaping, 2: db_resilience,
#  3: release_safety, 4: graceful_degradation, 5: edge_crypto_defense (unrepresented in T_0!)]
CAPABILITY_DIM = 6


class CapabilityEncoder:
    """Content-agnostic semantic encoder mapping state payload capability profiles into R^6."""

    def encode(self, label: str, payload: dict[str, Any]) -> np.ndarray:
        vec = np.asarray(payload.get("capability_vec", np.zeros(CAPABILITY_DIM)), dtype=np.float64)
        norm = float(np.linalg.norm(vec))
        return vec / norm if norm > 1e-12 else vec


def build_initial_incident_space(encoder: CapabilityEncoder) -> TransitionSpace:
    """Create initial partial operational state space T_0 (5 seed states, 0 edge-crypto states)."""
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


def build_incident_timeline() -> list[Context]:
    """24-step evolving operational narrative spanning nominal, known incident, and novel cascade."""
    def _unit(v: list[float]) -> np.ndarray:
        arr = np.asarray(v, dtype=np.float64)
        return arr / float(np.linalg.norm(arr))

    timeline: list[Context] = []
    for t in range(24):
        if t < 8:
            # Phase I: Nominal operation with mild traffic bursts
            vec = _unit([0.85, 0.50, 0.10, 0.05, 0.05, 0.0]) if t % 2 == 0 else _unit([0.55, 0.82, 0.10, 0.05, 0.05, 0.0])
            text = "Nominal traffic with minor ingress micro-bursts; DB and error budgets healthy."
            phase = "I: Nominal"
        elif t < 12:
            # Phase IIa: Database lock contention
            vec = _unit([0.10, 0.15, 0.97, 0.15, 0.15, 0.0])
            text = "Primary DB write-lock contention spiking p99 latency > 1800ms; read replicas healthy."
            phase = "II: DB Contention"
        elif t < 16:
            # Phase IIb: Canary regression
            vec = _unit([0.15, 0.10, 0.20, 0.96, 0.10, 0.0])
            text = "Newly deployed canary v4.18 throwing 502 serialization errors on checkout path."
            phase = "II: Canary Fault"
        else:
            # Phase III: Unseen coordinated edge cache-poisoning + credential-stuffing cascade!
            vec = _unit([0.05, 0.15, 0.05, 0.05, 0.05, 0.98])
            text = (
                "NOVEL CASCADE: Coordinated distributed credential-stuffing + poisoned CDN edge cache "
                "headers bypassing standard rate-limits; requires cryptographic edge mitigation."
            )
            phase = "III: Novel Cascade"

        timeline.append(
            Context(
                vector=vec,
                text=text,
                step=t,
                metadata={"phase": phase},
            )
        )
    return timeline


def semantic_frontier_generator(
    space: TransitionSpace,
    current_state: StateNode,
    context: Context,
    step: int,
) -> list[tuple[str, str, dict[str, Any]]]:
    """Synthesize novel operational defensive states when T_t lacks edge cryptographic defenses."""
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


def build_offline_semantic_jev(device: str | None = None, seed: int = 42) -> NeuralEnergyJevModel:
    """Train a calibrated local PyTorch decision model strictly on the 5 initial capability axes."""
    rng = np.random.default_rng(seed)
    model = NeuralEnergyJevModel(embedding_dim=CAPABILITY_DIM, hidden_dim=48, device=device, seed=seed)

    source_embs, cand_embs_list, markov_probs_list = [], [], []
    context_vecs, best_indices, accept_targets_list = [], [], []

    for ep in range(260):
        k = int(rng.integers(4, 7))
        # Context drawn strictly from the first 5 known capability dimensions
        ctx = np.zeros(CAPABILITY_DIM, dtype=np.float64)
        active = int(rng.integers(0, 5))
        ctx[active] = 1.0
        ctx[:5] += rng.normal(0.0, 0.15, size=5)
        ctx /= max(float(np.linalg.norm(ctx)), 1e-8)

        src = np.zeros(CAPABILITY_DIM, dtype=np.float64)
        src[int(rng.integers(0, 5))] = 1.0

        mismatch = (ep % 4 == 0)
        cands = np.zeros((k, CAPABILITY_DIM), dtype=np.float64)
        for j in range(k):
            v = np.zeros(CAPABILITY_DIM, dtype=np.float64)
            if mismatch:
                axis = (active + 1 + (j % 4)) % 5
                v[axis] = 1.0
            elif j < 2:
                v[active] = 1.0
            else:
                v[int(rng.integers(0, 5))] = 1.0
            v[:5] += rng.normal(0.0, 0.16, size=5)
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
        epochs=40,
        seed=seed,
    )
    return model


def plot_state_graph_evolution(
    initial_space: TransitionSpace,
    final_space: TransitionSpace,
    out_path: Path,
) -> None:
    """Plot side-by-side comparison of Initial Seed Graph T_0 vs. Evolved Graph T_final."""
    fig, axes = plt.subplots(1, 2, figsize=(13.0, 5.8), dpi=220)

    def _draw_space(ax: Any, space: TransitionSpace, title: str, show_expanded: bool) -> None:
        n = space.num_states
        p = space.transition_matrix
        angles = np.linspace(0.0, 2.0 * np.pi, n, endpoint=False) + np.pi / 2.0
        coords = np.column_stack([np.cos(angles), np.sin(angles)]) * 1.15

        # Draw directed edges above threshold with width/alpha proportional to transition prob
        for i in range(n):
            for j in range(n):
                prob = float(p[i, j])
                if i == j or prob < 0.08:
                    continue
                x1, y1 = coords[i]
                x2, y2 = coords[j]
                is_new_edge = (space.states[i].origin == "expanded") or (space.states[j].origin == "expanded")
                edge_color = "#1b8a5a" if (show_expanded and is_new_edge) else "#5d6d7e"
                ax.annotate(
                    "",
                    xy=(x2, y2),
                    xytext=(x1, y1),
                    arrowprops=dict(
                        arrowstyle="-|>",
                        color=edge_color,
                        alpha=min(0.88, 0.22 + prob * 1.4),
                        lw=0.8 + prob * 4.2,
                        shrinkA=22,
                        shrinkB=22,
                        connectionstyle="arc3,rad=0.14",
                    ),
                    zorder=1,
                )

        # Draw state nodes
        for i, node in enumerate(space.states):
            x, y = coords[i]
            is_exp = node.origin == "expanded"
            fill = "#1b8a5a" if is_exp else "#2e86c1"
            edge = "#0e4d32" if is_exp else "#1b4f72"
            ax.scatter([x], [y], s=680, color=fill, edgecolors=edge, linewidths=2.0, zorder=3)
            # Place labels cleanly outside nodes without overlapping circles
            if abs(x) < 0.35:
                lx, ly, ha = x, y * 1.38, "center"
            elif x > 0:
                lx, ly, ha = x + 0.24, y * 1.15, "left"
            else:
                lx, ly, ha = x - 0.24, y * 1.15, "right"
            tag = f"{node.label}\n(t={node.created_at_step}, NEW)" if is_exp else node.label
            ax.text(
                lx,
                ly,
                tag,
                ha=ha,
                va="center",
                fontsize=8.3,
                fontweight="bold" if is_exp else "normal",
                color="#0e4d32" if is_exp else "#1c2833",
                bbox=dict(boxstyle="round,pad=0.24", facecolor="white", edgecolor=edge, alpha=0.92, lw=0.8),
                zorder=4,
            )

        ax.set_title(title, fontsize=11.0, fontweight="bold", pad=12)
        ax.set_xlim(-2.65, 2.75)
        ax.set_ylim(-1.85, 1.95)
        ax.set_aspect("equal")
        ax.axis("off")

    _draw_space(axes[0], initial_space, f"Initial Seed Space $\\mathcal{{T}}_0$ ($|S_0| = {initial_space.num_states}$)", False)
    _draw_space(
        axes[1],
        final_space,
        f"Evolved Space $\\mathcal{{T}}_{{24}}$ ($|S_{{24}}| = {final_space.num_states}$, Expanded + Plastic $P_t$)",
        True,
    )

    fig.suptitle(
        "Semantic Case Study: Markov-JEV State-Space Evolution Under Novel Threat Cascade",
        fontsize=12.5,
        fontweight="bold",
        y=0.98,
    )
    fig.tight_layout(rect=(0.0, 0.0, 1.0, 0.94))
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=220)
    plt.close(fig)


def write_trace_markdown(
    records: list[StepRecord],
    contexts: list[Context],
    initial_space: TransitionSpace,
    final_space: TransitionSpace,
    backend_desc: str,
    out_path: Path,
) -> None:
    accepted_count = sum(1 for r in records if r.accepted_proposal)
    overridden_count = len(records) - accepted_count
    expanded_events = [(r.step, r.expanded_state_ids) for r in records if r.expanded_state_ids]

    lines = [
        "# Semantic Case Study Trace: Adaptive Incident Controller",
        "",
        f"- **Decision Model Backend:** `{backend_desc}`",
        f"- **Initial States |S_0|:** {initial_space.num_states} -> **Final States |S_24|:** {final_space.num_states}",
        f"- **Markov Proposals Accepted:** {accepted_count}/{len(records)} | **JEV Overrides:** {overridden_count}/{len(records)}",
        f"- **Frontier Expansion Events:** {expanded_events}",
        "",
        "| Step | Phase | Current State | Markov Proposal (P_T) | JEV Accept Prob | Confidence | Outcome | Chosen Next State | |S_t| |",
        "| :---: | :--- | :--- | :--- | :---: | :---: | :--- | :--- | :---: |",
    ]
    for r, ctx in zip(records, contexts):
        phase = ctx.metadata.get("phase", "")
        src_lbl = r.metadata.get("source_label", r.source_id)
        prop_lbl = r.metadata.get("proposed_label", r.proposed_id)
        chosen_lbl = r.metadata.get("chosen_label", r.chosen_id)
        if r.expanded_state_ids:
            outcome = f"**EXPANDED** (+{len(r.expanded_state_ids)}) & {'Accepted' if r.accepted_proposal else 'Overridden'}"
        elif r.accepted_proposal:
            outcome = "Accepted Markov"
        else:
            outcome = "JEV Override"
        lines.append(
            f"| {r.step} | {phase} | {src_lbl} | {prop_lbl} ({r.proposed_markov_prob:.2f}) | "
            f"{r.accept_prob:.2f} | {r.confidence:.2f} | {outcome} | **{chosen_lbl}** | {r.num_states_in_T} |"
        )
    lines.append("")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text("\n".join(lines), encoding="utf-8")


def run_case_study(
    hf_model: str | None = None,
    server_url: str | None = None,
    server_model: str = "local-model",
    device: str | None = None,
    output_dir: Path = Path("outputs"),
) -> None:
    encoder = CapabilityEncoder()
    initial_space = build_initial_incident_space(encoder)
    active_space = initial_space.clone()
    contexts = build_incident_timeline()

    decision_model: DecisionModel
    if hf_model:
        decision_model = TransformersLogitJevModel.from_pretrained(hf_model, device=device)
        backend_desc = f"TransformersLogitJevModel({hf_model})"
    elif server_url:
        decision_model = LocalServerLogitJevModel(model=server_model, base_url=server_url)
        backend_desc = f"LocalServerLogitJevModel({server_model} @ {server_url})"
    else:
        decision_model = build_offline_semantic_jev(device=device, seed=42)
        backend_desc = f"NeuralEnergyJevModel(RLCD-calibrated, device={decision_model.device})"

    expander = SemanticCallbackExpander(
        generator_fn=semantic_frontier_generator,
        encoder=encoder,
        incoming_prob_mass=0.40,
        neighbor_links=2,
    )
    updater = TransitionUpdater(
        mode=PlasticityMode.DIRICHLET,
        learning_rate=0.35,
        decay=0.015,
        rejection_penalty=0.35,
    )
    engine = MarkovJevEngine(
        space=active_space,
        decision_model=decision_model,
        config=EngineConfig(
            coupling_mode=CouplingMode.PROPOSAL_GATE,
            beta=0.45,
            lam=1.0,
            top_k_candidates=None,
            stochastic_gate=True,
            deterministic_override=False,
            enable_expansion=True,
            expansion_confidence_threshold=0.48,
            seed=2026,
        ),
        expander=expander,
        updater=updater,
    )

    records = engine.rollout("passive_telemetry", contexts)

    trace_path = output_dir / "case_study_trace.md"
    graph_path = output_dir / "case_study_graph.png"
    write_trace_markdown(records, contexts, initial_space, active_space, backend_desc, trace_path)
    plot_state_graph_evolution(initial_space, active_space, graph_path)

    print(trace_path.read_text(encoding="utf-8"))
    print(f"Saved trace : {trace_path}")
    print(f"Saved graph : {graph_path}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Markov-JEV adaptive incident semantic case study.")
    parser.add_argument("--hf-model", type=str, default=None, help="Optional local/HF causal LM name or path")
    parser.add_argument("--server-url", type=str, default=None, help="Optional OpenAI-compatible local server URL")
    parser.add_argument("--model", type=str, default="local-model", help="Model name for --server-url")
    parser.add_argument("--device", type=str, default=None, help="PyTorch device ('auto', 'cuda', 'cpu')")
    parser.add_argument("--out", type=Path, default=Path("outputs"), help="Output directory")
    args = parser.parse_args()
    run_case_study(
        hf_model=args.hf_model,
        server_url=args.server_url,
        server_model=args.model,
        device=args.device,
        output_dir=args.out,
    )


if __name__ == "__main__":
    main()
