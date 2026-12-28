"""Coupled Markov-JEV Stochastic Decision Engine."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass
from enum import Enum

import numpy as np

from markov_jev.builders.base import FrontierExpander
from markov_jev.decision.base import DecisionModel
from markov_jev.plasticity import TransitionUpdater
from markov_jev.state_space import TransitionSpace
from markov_jev.types import Context, DecisionQuery, StateNode, StepRecord
from markov_jev.utils.math_ops import fuse_prior_likelihood


class CouplingMode(str, Enum):
    """Coupling regime between the Markov process over T_t and the Decision Model D."""

    PROPOSAL_GATE = "proposal_gate"
    POSTERIOR_FUSION = "posterior_fusion"
    PURE_MARKOV = "pure_markov"
    PURE_GREEDY_DECISION = "pure_greedy_decision"


@dataclass
class EngineConfig:
    """Configuration controlling coupling, stochastic gating, and dynamic expansion."""

    coupling_mode: CouplingMode = CouplingMode.PROPOSAL_GATE
    beta: float = 0.5
    lam: float = 1.0
    top_k_candidates: int | None = 8
    stochastic_gate: bool = True
    accept_threshold: float = 0.5
    deterministic_override: bool = False
    enable_expansion: bool = True
    expansion_confidence_threshold: float = 0.45
    seed: int = 42


RewardFn = Callable[[StateNode, Context, list[str]], float]


class MarkovJevEngine:
    """Runs the coupled stochastic process between TransitionSpace T_t and DecisionModel D."""

    def __init__(
        self,
        space: TransitionSpace,
        decision_model: DecisionModel | None,
        config: EngineConfig | None = None,
        expander: FrontierExpander | None = None,
        updater: TransitionUpdater | None = None,
    ) -> None:
        self.space = space
        self.decision_model = decision_model
        self.config = config or EngineConfig()
        self.expander = expander
        self.updater = updater
        self.rng = np.random.default_rng(self.config.seed)

        if self.config.coupling_mode != CouplingMode.PURE_MARKOV and self.decision_model is None:
            raise ValueError(
                f"decision_model is required for coupling_mode={self.config.coupling_mode.value}"
            )

    def step(
        self,
        current_state_id: str,
        context: Context,
        step_idx: int = 0,
    ) -> tuple[str, StepRecord]:
        """Execute a single transition step s_t -> s_{t+1} under context c_t."""
        cfg = self.config
        proposal = self.space.propose(
            current_state_id=current_state_id,
            rng=self.rng,
            top_k=cfg.top_k_candidates,
        )

        # Limiting case 1: Pure Markov chain (context-blind stochastic drift)
        if cfg.coupling_mode == CouplingMode.PURE_MARKOV:
            chosen = proposal.proposed_state
            breakdown = [
                {
                    "state_id": cand.state_id,
                    "label": cand.label,
                    "origin": cand.origin,
                    "is_proposed": idx == proposal.proposed_index,
                    "is_chosen": idx == proposal.proposed_index,
                    "markov_prior": float(proposal.markov_probs[idx]),
                    "jev_likelihood": float(proposal.markov_probs[idx]),
                    "fused_posterior": float(proposal.markov_probs[idx]),
                    "utility": 0.0,
                }
                for idx, cand in enumerate(proposal.candidates)
            ]
            record = StepRecord(
                step=step_idx,
                source_id=proposal.source_state.state_id,
                proposed_id=proposal.proposed_state.state_id,
                chosen_id=chosen.state_id,
                accepted_proposal=True,
                expanded_state_ids=[],
                accept_prob=1.0,
                confidence=1.0,
                proposed_markov_prob=float(proposal.markov_probs[proposal.proposed_index]),
                chosen_posterior_prob=float(proposal.markov_probs[proposal.proposed_index]),
                num_states_in_T=self.space.num_states,
                metadata={
                    "mode": cfg.coupling_mode.value,
                    "chosen_label": chosen.label,
                    "proposed_label": proposal.proposed_state.label,
                    "source_label": proposal.source_state.label,
                    "num_candidates": len(proposal.candidates),
                    "expansion_threshold": float(cfg.expansion_confidence_threshold),
                    "candidates_breakdown": breakdown,
                },
            )
            return chosen.state_id, record

        assert self.decision_model is not None
        decision = self.decision_model.evaluate(DecisionQuery(proposal=proposal, context=context))

        # Dynamic Frontier Expansion when existing states in T_t have insufficient confidence
        expanded_ids: list[str] = []
        if (
            cfg.enable_expansion
            and self.expander is not None
            and decision.confidence < cfg.expansion_confidence_threshold
        ):
            new_nodes = self.expander.expand(
                space=self.space,
                current_state=proposal.source_state,
                context=context,
                decision=decision,
                step=step_idx,
                rng=self.rng,
            )
            if new_nodes:
                expanded_ids = [n.state_id for n in new_nodes]
                proposal = self.space.propose(
                    current_state_id=current_state_id,
                    rng=self.rng,
                    top_k=cfg.top_k_candidates,
                    required_state_ids=expanded_ids,
                )
                decision = self.decision_model.evaluate(
                    DecisionQuery(proposal=proposal, context=context)
                )

        # Select transition according to CouplingMode
        if cfg.coupling_mode == CouplingMode.PURE_GREEDY_DECISION:
            posterior = fuse_prior_likelihood(
                proposal.markov_probs, decision.candidate_probs, beta=0.0, lam=1.0
            )
            chosen_idx = int(np.argmax(posterior))
            accepted = (chosen_idx == proposal.proposed_index)

        elif cfg.coupling_mode == CouplingMode.PROPOSAL_GATE:
            posterior = fuse_prior_likelihood(
                proposal.markov_probs,
                decision.candidate_probs,
                beta=cfg.beta,
                lam=cfg.lam,
            )
            if cfg.stochastic_gate:
                accepted = bool(self.rng.random() < decision.accept_prob)
            else:
                accepted = bool(decision.accept_prob >= cfg.accept_threshold)

            if accepted:
                chosen_idx = proposal.proposed_index
            elif len(proposal.candidates) > 1:
                alt_probs = posterior.copy()
                alt_probs[proposal.proposed_index] = 0.0
                alt_sum = float(np.sum(alt_probs))
                if alt_sum > 1e-12:
                    alt_probs = alt_probs / alt_sum
                else:
                    alt_probs = posterior
                if cfg.deterministic_override:
                    chosen_idx = int(np.argmax(alt_probs))
                else:
                    chosen_idx = int(self.rng.choice(len(proposal.candidates), p=alt_probs))
            else:
                chosen_idx = 0

        elif cfg.coupling_mode == CouplingMode.POSTERIOR_FUSION:
            posterior = fuse_prior_likelihood(
                proposal.markov_probs,
                decision.candidate_probs,
                beta=cfg.beta,
                lam=cfg.lam,
            )
            chosen_idx = int(self.rng.choice(len(proposal.candidates), p=posterior))
            accepted = (chosen_idx == proposal.proposed_index)

        else:
            raise ValueError(f"Unsupported coupling_mode: {cfg.coupling_mode}")

        chosen_state = proposal.candidates[chosen_idx]
        candidate_ids = [c.state_id for c in proposal.candidates]

        if self.updater is not None:
            self.updater.update(
                space=self.space,
                source_id=proposal.source_state.state_id,
                proposed_id=proposal.proposed_state.state_id,
                chosen_id=chosen_state.state_id,
                candidate_ids=candidate_ids,
                posterior_probs=posterior,
                accepted=accepted,
            )

        breakdown = [
            {
                "state_id": cand.state_id,
                "label": cand.label,
                "origin": cand.origin,
                "is_proposed": idx == proposal.proposed_index,
                "is_chosen": idx == chosen_idx,
                "markov_prior": float(proposal.markov_probs[idx]),
                "jev_likelihood": float(decision.candidate_probs[idx]),
                "fused_posterior": float(posterior[idx]),
                "utility": float(decision.candidate_utilities[idx]),
            }
            for idx, cand in enumerate(proposal.candidates)
        ]

        record = StepRecord(
            step=step_idx,
            source_id=proposal.source_state.state_id,
            proposed_id=proposal.proposed_state.state_id,
            chosen_id=chosen_state.state_id,
            accepted_proposal=accepted,
            expanded_state_ids=expanded_ids,
            accept_prob=float(decision.accept_prob),
            confidence=float(decision.confidence),
            proposed_markov_prob=float(proposal.markov_probs[proposal.proposed_index]),
            chosen_posterior_prob=float(posterior[chosen_idx]),
            num_states_in_T=self.space.num_states,
            metadata={
                "mode": cfg.coupling_mode.value,
                "chosen_label": chosen_state.label,
                "proposed_label": proposal.proposed_state.label,
                "source_label": proposal.source_state.label,
                "num_candidates": len(proposal.candidates),
                "expansion_threshold": float(cfg.expansion_confidence_threshold),
                "candidates_breakdown": breakdown,
            },
        )
        return chosen_state.state_id, record

    def rollout(
        self,
        initial_state_id: str,
        contexts: Sequence[Context],
        reward_fn: RewardFn | None = None,
    ) -> list[StepRecord]:
        """Run a multi-step trajectory over a sequence of contexts."""
        current_id = initial_state_id
        history: list[str] = [current_id]
        records: list[StepRecord] = []

        for t, ctx in enumerate(contexts):
            next_id, rec = self.step(current_id, ctx, step_idx=t)
            if reward_fn is not None:
                chosen_node = self.space.get_state(next_id)
                rec.reward = float(reward_fn(chosen_node, ctx, history))
            history.append(next_id)
            records.append(rec)
            current_id = next_id

        return records
