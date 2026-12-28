"""Scientific trajectory evaluation metrics and multi-seed ablation aggregation."""

from __future__ import annotations

from collections import Counter, defaultdict
from collections.abc import Sequence
from dataclasses import asdict, dataclass

import numpy as np

from markov_jev.state_space import TransitionSpace
from markov_jev.types import StepRecord
from markov_jev.utils.math_ops import effective_support_size, row_kl_divergence, shannon_entropy


@dataclass
class TrajectorySummary:
    """Quantitative summary of a single Markov-JEV trajectory."""

    num_steps: int
    mean_reward: float
    cumulative_reward: float
    phase1_mean_reward: float
    phase2_mean_reward: float
    visitation_entropy: float
    effective_visited_states: float
    unique_states_visited: int
    empirical_transition_entropy: float
    repeat_rate: float
    proposal_acceptance_rate: float
    early_acceptance_rate: float
    late_acceptance_rate: float
    num_expansions: int
    final_num_states: int
    mean_transition_kl: float

    def to_dict(self) -> dict[str, float | int]:
        return asdict(self)


def summarize_trajectory(
    records: Sequence[StepRecord],
    initial_space: TransitionSpace | None = None,
    final_space: TransitionSpace | None = None,
    phase_split: int | None = None,
) -> TrajectorySummary:
    """Compute utility, diversity, gating, expansion, and plasticity metrics for a rollout."""
    if not records:
        raise ValueError("Cannot summarize an empty trajectory")

    n = len(records)
    rewards = np.array([0.0 if r.reward is None else float(r.reward) for r in records], dtype=np.float64)
    split = phase_split if phase_split is not None else n // 2
    split = max(1, min(split, n - 1)) if n > 1 else n

    phase1_reward = float(np.mean(rewards[:split]))
    phase2_reward = float(np.mean(rewards[split:])) if split < n else phase1_reward

    # State visitation distribution & entropy
    visited = [r.chosen_id for r in records]
    counts = Counter(visited)
    visit_probs = np.array(list(counts.values()), dtype=np.float64) / float(n)
    vis_entropy = shannon_entropy(visit_probs)
    eff_states = effective_support_size(visit_probs)

    # Empirical conditional transition entropy H(S_{t+1} | S_t)
    trans_counts: dict[str, Counter[str]] = defaultdict(Counter)
    for r in records:
        trans_counts[r.source_id][r.chosen_id] += 1
    row_entropies: list[float] = []
    row_weights: list[float] = []
    for src, dst_counter in trans_counts.items():
        c_arr = np.array(list(dst_counter.values()), dtype=np.float64)
        total = float(np.sum(c_arr))
        row_entropies.append(shannon_entropy(c_arr / total))
        row_weights.append(total)
    emp_trans_entropy = (
        float(np.average(row_entropies, weights=row_weights)) if row_entropies else 0.0
    )

    # Repeat / rigidity rate (immediate repeat s_{t+1} == s_t)
    repeats = sum(1 for r in records if r.chosen_id == r.source_id)
    repeat_rate = float(repeats / n)

    # Acceptance dynamics (overall, early quarter, late quarter)
    acc_flags = np.array([1.0 if r.accepted_proposal else 0.0 for r in records], dtype=np.float64)
    q = max(1, n // 4)
    acc_rate = float(np.mean(acc_flags))
    early_acc = float(np.mean(acc_flags[:q]))
    late_acc = float(np.mean(acc_flags[-q:]))

    num_expansions = sum(len(r.expanded_state_ids) for r in records)
    final_num_states = int(records[-1].num_states_in_T)

    # Transition-matrix KL drift over original states S_0
    mean_kl = 0.0
    if initial_space is not None and final_space is not None:
        p0 = initial_space.transition_matrix
        pf = final_space.transition_matrix
        n0 = initial_space.num_states
        kls: list[float] = []
        for i in range(n0):
            # Pad p0 row with zeros if S_t expanded
            if pf.shape[1] > n0:
                p0_row = np.zeros(pf.shape[1], dtype=np.float64)
                p0_row[:n0] = p0[i]
            else:
                p0_row = p0[i]
            kls.append(row_kl_divergence(pf[i], p0_row))
        mean_kl = float(np.mean(kls)) if kls else 0.0

    return TrajectorySummary(
        num_steps=n,
        mean_reward=float(np.mean(rewards)),
        cumulative_reward=float(np.sum(rewards)),
        phase1_mean_reward=phase1_reward,
        phase2_mean_reward=phase2_reward,
        visitation_entropy=vis_entropy,
        effective_visited_states=eff_states,
        unique_states_visited=len(counts),
        empirical_transition_entropy=emp_trans_entropy,
        repeat_rate=repeat_rate,
        proposal_acceptance_rate=acc_rate,
        early_acceptance_rate=early_acc,
        late_acceptance_rate=late_acc,
        num_expansions=num_expansions,
        final_num_states=final_num_states,
        mean_transition_kl=mean_kl,
    )


def aggregate_multi_seed(
    summaries: Sequence[TrajectorySummary],
) -> dict[str, dict[str, float]]:
    """Aggregate metrics across multiple Monte Carlo seeds with mean, std, and 95% CI."""
    if not summaries:
        raise ValueError("summaries must be non-empty")

    keys = list(summaries[0].to_dict().keys())
    result: dict[str, dict[str, float]] = {}
    n = len(summaries)
    for k in keys:
        vals = np.array([float(s.to_dict()[k]) for s in summaries], dtype=np.float64)
        mean = float(np.mean(vals))
        std = float(np.std(vals, ddof=1)) if n > 1 else 0.0
        ci95 = float(1.96 * std / np.sqrt(n)) if n > 1 else 0.0
        result[k] = {"mean": mean, "std": std, "ci95": ci95}
    return result
