"""Quantitative Scientific Benchmark: Non-Stationary Regime Shift & Hidden Frontier Discovery.

Compares five ablation configurations of the Markov-JEV framework across 20 Monte Carlo seeds:
  1. Pure Markov (Static T0)
  2. Pure Greedy JEV (Static T0)
  3. Markov-JEV Coupled (Static T0)
  4. Markov-JEV + Dynamic Frontier (Fixed P)
  5. Markov-JEV + Dynamic Frontier + Plastic T (Full System)

Outputs (in outputs/):
  - benchmark_results.png  : 2x2 publication-grade figure
  - benchmark_summary.json : Full aggregated numerical metrics & calibration statistics
  - benchmark_table.md     : Ready-to-publish Markdown ablation table
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from markov_jev.builders import EmbeddingKernelBuilder, LatentPerturbationExpander
from markov_jev.decision import NeuralEnergyJevModel
from markov_jev.engine import CouplingMode, EngineConfig, MarkovJevEngine
from markov_jev.metrics import TrajectorySummary, aggregate_multi_seed, summarize_trajectory
from markov_jev.plasticity import PlasticityMode, TransitionUpdater
from markov_jev.state_space import TransitionSpace
from markov_jev.types import Context, StateNode
from markov_jev.utils import device_summary


def build_orthogonal_regimes(dim: int = 16, num_regimes: int = 6, seed: int = 0) -> np.ndarray:
    """Create num_regimes mutually orthonormal regime centroids in R^dim."""
    rng = np.random.default_rng(seed)
    mat = rng.normal(0.0, 1.0, size=(dim, num_regimes))
    q, _ = np.linalg.qr(mat)
    return q.T  # shape (num_regimes, dim)


def build_seed_space(
    centroids: np.ndarray,
    num_known_regimes: int = 3,
    variants_per_regime: int = 4,
    seed: int = 10,
) -> TransitionSpace:
    """Construct T_0 containing ONLY micro-states for the first num_known_regimes."""
    rng = np.random.default_rng(seed)
    dim = centroids.shape[1]
    states: list[StateNode] = []
    for r in range(num_known_regimes):
        base = centroids[r]
        for v in range(variants_per_regime):
            # Perturb slightly off-centroid so each regime has 4 distinct, mutually viable micro-states
            noise = rng.normal(0.0, 0.18, size=dim)
            # Keep perturbations orthogonal to unseen regime centroids to avoid leaking future regimes
            for unseen in range(num_known_regimes, centroids.shape[0]):
                noise -= float(np.dot(noise, centroids[unseen])) * centroids[unseen]
            emb = base + noise
            emb /= float(np.linalg.norm(emb))
            states.append(
                StateNode(
                    state_id=f"r{r}_v{v}",
                    label=f"Regime {r} Variant {v}",
                    embedding=emb,
                    payload={"regime": r, "variant": v},
                    created_at_step=0,
                    origin="seed",
                )
            )
    return EmbeddingKernelBuilder(
        states=states,
        bandwidth=0.85,
        top_k_neighbors=8,
        self_loop_prob=0.10,
        prior_concentration=10.0,
    ).build()


def train_shared_jev_model(
    centroids: np.ndarray,
    num_known_regimes: int = 3,
    device: str | None = None,
    seed: int = 42,
) -> tuple[NeuralEnergyJevModel, Any]:
    """Train a single stateless RLCD-calibrated NeuralEnergyJevModel ONLY on known regimes."""
    dim = centroids.shape[1]
    rng = np.random.default_rng(seed)
    model = NeuralEnergyJevModel(embedding_dim=dim, hidden_dim=64, device=device, seed=seed)

    source_embs: list[np.ndarray] = []
    cand_embs_list: list[np.ndarray] = []
    markov_probs_list: list[np.ndarray] = []
    context_vecs: list[np.ndarray] = []
    best_indices: list[int] = []
    accept_targets_list: list[np.ndarray] = []

    known_basis = centroids[:num_known_regimes]  # (3, dim)

    for ep in range(320):
        k = int(rng.integers(5, 10))
        active_r = int(rng.integers(0, num_known_regimes))
        ctx = known_basis[active_r] + rng.normal(0.0, 0.08, size=dim)
        # Project context strictly inside known subspace during training
        coeffs = known_basis @ ctx
        ctx = coeffs @ known_basis
        ctx /= max(float(np.linalg.norm(ctx)), 1e-8)

        src_r = active_r if (ep % 2 == 0) else int(rng.integers(0, num_known_regimes))
        src = known_basis[src_r] + rng.normal(0.0, 0.18, size=dim)
        src /= max(float(np.linalg.norm(src)), 1e-8)

        # Include negative/mismatched episodes (25%) so the gate head learns calibrated OOD rejection
        all_mismatched = (ep % 4 == 0)
        cands = np.zeros((k, dim), dtype=np.float64)
        for j in range(k):
            if j == 0 and not all_mismatched and (ep % 2 == 0):
                vec = src.copy()
            elif all_mismatched:
                other_r = (active_r + 1 + (j % (num_known_regimes - 1))) % num_known_regimes
                vec = known_basis[other_r] + rng.normal(0.0, 0.18, size=dim)
            elif j < 3:
                vec = known_basis[active_r] + rng.normal(0.0, 0.20, size=dim)
            else:
                other_r = int(rng.integers(0, num_known_regimes))
                vec = known_basis[other_r] + rng.normal(0.0, 0.22, size=dim)
            vec /= max(float(np.linalg.norm(vec)), 1e-8)
            cands[j] = vec

        mprobs = rng.dirichlet(np.ones(k))
        # Stateless compatibility objective: pure alignment with context (no staleness awareness)
        cos_align = cands @ ctx
        best_idx = int(np.argmax(cos_align))
        accept_p = 1.0 / (1.0 + np.exp(-10.0 * (cos_align - 0.58)))
        accept_y = (rng.random(k) < accept_p).astype(np.float64)

        source_embs.append(src)
        cand_embs_list.append(cands)
        markov_probs_list.append(mprobs)
        context_vecs.append(ctx)
        best_indices.append(best_idx)
        accept_targets_list.append(accept_y)

    cal_metrics = model.fit_rlcd(
        source_embs=source_embs,
        cand_embs_list=cand_embs_list,
        markov_probs_list=markov_probs_list,
        context_vecs=context_vecs,
        best_indices=best_indices,
        accept_targets_list=accept_targets_list,
        epochs=40,
        lr=3e-3,
        brier_weight=2.0,
        seed=seed,
    )
    return model, cal_metrics


def generate_nonstationary_contexts(
    centroids: np.ndarray,
    num_steps: int = 200,
    phase_split: int = 100,
    switch_interval: int = 20,
    seed: int = 0,
) -> list[Context]:
    """Generate a 2-phase context stream: Phase 1 in regimes {0,1,2}, Phase 2 in unseen {3,4,5}."""
    rng = np.random.default_rng(seed)
    dim = centroids.shape[1]
    contexts: list[Context] = []
    for t in range(num_steps):
        if t < phase_split:
            regime_idx = (t // switch_interval) % 3
            phase = 1
        else:
            regime_idx = 3 + ((t - phase_split) // switch_interval) % 3
            phase = 2
        vec = centroids[regime_idx] + rng.normal(0.0, 0.012, size=dim)
        vec /= float(np.linalg.norm(vec))
        contexts.append(
            Context(
                vector=vec,
                text=f"Phase {phase} active regime {regime_idx}",
                step=t,
                metadata={"phase": phase, "true_regime": regime_idx},
            )
        )
    return contexts


def environment_reward(node: StateNode, ctx: Context, history: list[str]) -> float:
    """Context alignment minus realistic staleness/rigidity penalty for repetitive lock-in."""
    assert ctx.vector is not None
    alignment = float(np.dot(node.embedding, ctx.vector))
    immediate_repeat = 0.35 if (history and history[-1] == node.state_id) else 0.0
    recent = history[-4:]
    concentration = recent.count(node.state_id) / max(len(recent), 1)
    staleness = 0.15 * concentration
    return alignment - immediate_repeat - staleness


def rolling_mean(arr: np.ndarray, window: int = 12) -> np.ndarray:
    """Compute centered/causal rolling mean along axis=-1."""
    kernel = np.ones(window, dtype=np.float64) / float(window)
    out = np.empty_like(arr, dtype=np.float64)
    for i in range(arr.shape[0]):
        padded = np.pad(arr[i], (window - 1, 0), mode="edge")
        out[i] = np.convolve(padded, kernel, mode="valid")
    return out


def plot_benchmark_results(
    curves: dict[str, dict[str, np.ndarray]],
    agg_stats: dict[str, dict[str, dict[str, float]]],
    phase_split: int,
    out_path: Path,
) -> None:
    """Generate a clean 2x2 publication-ready figure comparing all 5 ablation methods."""
    plt.rcParams.update(
        {
            "font.size": 9.5,
            "axes.titlesize": 10.5,
            "axes.titleweight": "bold",
            "axes.labelsize": 9.5,
            "legend.fontsize": 8.0,
            "axes.spines.top": False,
            "axes.spines.right": False,
        }
    )

    palette = {
        "Pure Markov (Static T0)": "#7f8c8d",
        "Pure Greedy JEV (Static T0)": "#c0392b",
        "Markov-JEV Coupled (Static T0)": "#e67e22",
        "Markov-JEV + Frontier (Fixed P)": "#2980b9",
        "Markov-JEV + Frontier + Plastic T": "#1b8a5a",
    }
    short_labels = {
        "Pure Markov (Static T0)": "Pure Markov",
        "Pure Greedy JEV (Static T0)": "Greedy JEV",
        "Markov-JEV Coupled (Static T0)": "M-JEV Static",
        "Markov-JEV + Frontier (Fixed P)": "M-JEV + Frontier",
        "Markov-JEV + Frontier + Plastic T": "M-JEV Full (Plastic)",
    }

    fig, axes = plt.subplots(2, 2, figsize=(12.2, 8.6), dpi=220)
    steps = np.arange(curves["Pure Markov (Static T0)"]["reward"].shape[1])

    # Panel A: Rolling Context-Aligned Reward over time
    ax = axes[0, 0]
    for name, data in curves.items():
        sm = rolling_mean(data["reward"], window=10)
        mean = sm.mean(axis=0)
        ci = 1.96 * sm.std(axis=0, ddof=1) / np.sqrt(sm.shape[0])
        color = palette[name]
        ax.plot(steps, mean, label=short_labels[name], color=color, linewidth=1.9)
        ax.fill_between(steps, mean - ci, mean + ci, color=color, alpha=0.14)
    ax.axvline(phase_split, color="#2c3e50", linestyle="--", linewidth=1.2)
    ax.text(phase_split + 2, 0.90, "Unseen Regimes\n(t = 100)", fontsize=8.0, color="#2c3e50", va="top")
    ax.set_title("(A) Rolling Context-Aligned Reward (Mean ± 95% CI)")
    ax.set_xlabel("Step t")
    ax.set_ylabel("Rolling Reward")
    ax.set_ylim(-0.25, 1.0)
    ax.grid(alpha=0.22, linestyle=":")
    ax.legend(loc="lower left", frameon=True, framealpha=0.9)

    # Panel B: Dynamic State-Space Size |S_t|
    ax = axes[0, 1]
    for name, data in curves.items():
        sz = data["num_states"]
        mean = sz.mean(axis=0)
        ci = 1.96 * sz.std(axis=0, ddof=1) / np.sqrt(sz.shape[0])
        color = palette[name]
        ax.plot(steps, mean, label=short_labels[name], color=color, linewidth=1.9)
        ax.fill_between(steps, mean - ci, mean + ci, color=color, alpha=0.14)
    ax.axvline(phase_split, color="#2c3e50", linestyle="--", linewidth=1.2)
    ax.set_title("(B) Dynamic State-Space Growth $|S_t|$")
    ax.set_xlabel("Step $t$")
    ax.set_ylabel("Number of States $|S_t|$")
    ax.grid(alpha=0.22, linestyle=":")
    ax.legend(loc="upper left", frameon=True, framealpha=0.9)

    # Panel C: Pareto Frontier (Mean Reward vs. Visitation Entropy)
    ax = axes[1, 0]
    for name in palette:
        m_rew = agg_stats[name]["mean_reward"]["mean"]
        ci_rew = agg_stats[name]["mean_reward"]["ci95"]
        m_ent = agg_stats[name]["visitation_entropy"]["mean"]
        ci_ent = agg_stats[name]["visitation_entropy"]["ci95"]
        color = palette[name]
        ax.errorbar(
            m_ent,
            m_rew,
            xerr=ci_ent,
            yerr=ci_rew,
            fmt="o",
            color=color,
            markersize=8,
            capsize=3.5,
            elinewidth=1.4,
            label=short_labels[name],
        )
    ax.set_title("(C) Utility vs. Stochastic Diversity Pareto Frontier")
    ax.set_xlabel("State Visitation Entropy H(S) [nats]")
    ax.set_ylabel("Overall Mean Reward")
    ax.grid(alpha=0.22, linestyle=":")
    ax.legend(loc="upper left", frameon=True, framealpha=0.9)

    # Panel D: Markov Proposal Acceptance Rate (Fixed P vs. Plastic P_t)
    ax = axes[1, 1]
    for name in (
        "Markov-JEV Coupled (Static T0)",
        "Markov-JEV + Frontier (Fixed P)",
        "Markov-JEV + Frontier + Plastic T",
    ):
        acc = rolling_mean(curves[name]["accepted"], window=16)
        mean = acc.mean(axis=0)
        ci = 1.96 * acc.std(axis=0, ddof=1) / np.sqrt(acc.shape[0])
        color = palette[name]
        ax.plot(steps, mean, label=short_labels[name], color=color, linewidth=2.0)
        ax.fill_between(steps, mean - ci, mean + ci, color=color, alpha=0.15)
    ax.axvline(phase_split, color="#2c3e50", linestyle="--", linewidth=1.2)
    ax.set_title("(D) Rolling Markov Proposal Acceptance Rate")
    ax.set_xlabel("Step t")
    ax.set_ylabel("Proposal Acceptance Rate")
    ax.set_ylim(0.0, 1.05)
    ax.grid(alpha=0.22, linestyle=":")
    ax.legend(loc="lower left", frameon=True, framealpha=0.9)

    fig.suptitle(
        "Markov-JEV Quantitative Ablation: Non-Stationary Regime Shift & Frontier Discovery (20 Seeds)",
        fontsize=12.0,
        fontweight="bold",
        y=0.985,
    )
    fig.tight_layout(rect=(0.0, 0.0, 1.0, 0.96))
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=220)
    plt.close(fig)


def format_markdown_table(
    agg_stats: dict[str, dict[str, dict[str, float]]],
    cal_info: dict[str, Any],
    dev_info: dict[str, Any],
    num_seeds: int,
) -> str:
    lines = [
        "# Markov-JEV Non-Stationary Benchmark Ablation Results",
        "",
        f"- **Compute Backend:** `{dev_info['backend']}` (`{dev_info['name']}`, PyTorch `{dev_info['torch_version']}`)",
        f"- **Monte Carlo Seeds:** {num_seeds} | **Horizon:** 200 steps (Unseen Regime Shift at t = 100)",
        f"- **Shared JEV Calibration (RLCD Val Split):** Brier = `{cal_info['val_gate_brier']:.4f}`, ECE = `{cal_info['val_gate_ece']:.4f}`",
        "",
        "| Method | Mean Reward | Phase 1 Reward | Phase 2 Reward | Visitation Entropy H(S) | Repeat Rate | Late Accept Rate | Final |S_t| |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    for name, stats in agg_stats.items():
        lines.append(
            f"| {name} | "
            f"{stats['mean_reward']['mean']:.3f} ± {stats['mean_reward']['ci95']:.3f} | "
            f"{stats['phase1_mean_reward']['mean']:.3f} | "
            f"{stats['phase2_mean_reward']['mean']:.3f} | "
            f"{stats['visitation_entropy']['mean']:.3f} | "
            f"{stats['repeat_rate']['mean']:.3f} | "
            f"{stats['late_acceptance_rate']['mean']:.3f} | "
            f"{stats['final_num_states']['mean']:.1f} |"
        )
    lines.append("")
    return "\n".join(lines)


def run_benchmark(
    num_seeds: int = 20,
    num_steps: int = 200,
    phase_split: int = 100,
    device: str | None = None,
    output_dir: Path = Path("outputs"),
) -> dict[str, Any]:
    dev_info = device_summary(device)
    centroids = build_orthogonal_regimes(dim=16, num_regimes=6, seed=0)
    base_space = build_seed_space(centroids, num_known_regimes=3, variants_per_regime=4, seed=10)
    jev_model, cal_metrics = train_shared_jev_model(
        centroids, num_known_regimes=3, device=device, seed=42
    )

    method_specs = [
        ("Pure Markov (Static T0)", CouplingMode.PURE_MARKOV, False, PlasticityMode.NONE),
        ("Pure Greedy JEV (Static T0)", CouplingMode.PURE_GREEDY_DECISION, False, PlasticityMode.NONE),
        ("Markov-JEV Coupled (Static T0)", CouplingMode.PROPOSAL_GATE, False, PlasticityMode.NONE),
        ("Markov-JEV + Frontier (Fixed P)", CouplingMode.PROPOSAL_GATE, True, PlasticityMode.NONE),
        ("Markov-JEV + Frontier + Plastic T", CouplingMode.PROPOSAL_GATE, True, PlasticityMode.DIRICHLET),
    ]

    summaries_by_method: dict[str, list[TrajectorySummary]] = {m[0]: [] for m in method_specs}
    curves: dict[str, dict[str, np.ndarray]] = {
        m[0]: {
            "reward": np.zeros((num_seeds, num_steps), dtype=np.float64),
            "num_states": np.zeros((num_seeds, num_steps), dtype=np.float64),
            "accepted": np.zeros((num_seeds, num_steps), dtype=np.float64),
        }
        for m in method_specs
    }

    for s_idx in range(num_seeds):
        seed_val = 1000 + s_idx * 17
        contexts = generate_nonstationary_contexts(
            centroids, num_steps=num_steps, phase_split=phase_split, switch_interval=20, seed=seed_val
        )

        for name, mode, use_expansion, plast_mode in method_specs:
            space = base_space.clone()
            cfg = EngineConfig(
                coupling_mode=mode,
                beta=0.55,
                lam=1.0,
                top_k_candidates=None,
                stochastic_gate=True,
                deterministic_override=False,
                enable_expansion=use_expansion,
                expansion_confidence_threshold=0.45,
                seed=seed_val,
            )
            expander = (
                LatentPerturbationExpander(
                    max_new_states_per_trigger=2,
                    context_blend=0.92,
                    noise_scale=0.16,
                    min_novelty_distance=0.22,
                    incoming_prob_mass=0.35,
                    neighbor_links=3,
                    max_total_states=40,
                )
                if use_expansion
                else None
            )
            updater = (
                TransitionUpdater(
                    mode=plast_mode,
                    learning_rate=0.40,
                    decay=0.02,
                    rejection_penalty=0.40,
                )
                if plast_mode != PlasticityMode.NONE
                else None
            )

            engine = MarkovJevEngine(
                space=space,
                decision_model=None if mode == CouplingMode.PURE_MARKOV else jev_model,
                config=cfg,
                expander=expander,
                updater=updater,
            )
            records = engine.rollout("r0_v0", contexts, reward_fn=environment_reward)
            summary = summarize_trajectory(
                records, initial_space=base_space, final_space=space, phase_split=phase_split
            )
            summaries_by_method[name].append(summary)

            curves[name]["reward"][s_idx] = [float(r.reward or 0.0) for r in records]
            curves[name]["num_states"][s_idx] = [float(r.num_states_in_T) for r in records]
            curves[name]["accepted"][s_idx] = [1.0 if r.accepted_proposal else 0.0 for r in records]

    agg_stats = {name: aggregate_multi_seed(slist) for name, slist in summaries_by_method.items()}

    output_dir.mkdir(parents=True, exist_ok=True)
    plot_path = output_dir / "benchmark_results.png"
    json_path = output_dir / "benchmark_summary.json"
    md_path = output_dir / "benchmark_table.md"

    plot_benchmark_results(curves, agg_stats, phase_split=phase_split, out_path=plot_path)

    cal_info = {
        "initial_loss": cal_metrics.initial_loss,
        "final_loss": cal_metrics.final_loss,
        "val_gate_brier": cal_metrics.val_gate_brier,
        "val_gate_ece": cal_metrics.val_gate_ece,
        "choice_temperature": cal_metrics.choice_temperature,
        "gate_temperature": cal_metrics.gate_temperature,
    }
    payload = {
        "device": dev_info,
        "num_seeds": num_seeds,
        "num_steps": num_steps,
        "phase_split": phase_split,
        "calibration": cal_info,
        "results": agg_stats,
    }
    json_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    md_table = format_markdown_table(agg_stats, cal_info, dev_info, num_seeds=num_seeds)
    md_path.write_text(md_table, encoding="utf-8")

    print(md_table)
    print(f"Saved figure : {plot_path}")
    print(f"Saved JSON   : {json_path}")
    print(f"Saved table  : {md_path}")
    return payload


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Markov-JEV non-stationary ablation benchmark.")
    parser.add_argument("--seeds", type=int, default=20, help="Number of Monte Carlo seeds")
    parser.add_argument("--steps", type=int, default=200, help="Episode length")
    parser.add_argument("--device", type=str, default=None, help="PyTorch device ('auto', 'cuda', 'cpu')")
    parser.add_argument("--out", type=Path, default=Path("outputs"), help="Output directory")
    args = parser.parse_args()
    run_benchmark(
        num_seeds=args.seeds,
        num_steps=args.steps,
        phase_split=args.steps // 2,
        device=args.device,
        output_dir=args.out,
    )


if __name__ == "__main__":
    main()
