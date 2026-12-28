"""PyTorch local-GPU Neural Energy & Calibrated Gate Decision Model ('JEV').

Formulates decision scoring as a variable-cardinality relational transition network
f_theta(phi(s_t), phi(s'_i), P_t(s'_i | s_t), psi(c_t)) applied in parallel across
arbitrary candidate sets N_t(s_t). Because the architecture does not rely on a fixed
N-way output layer, new states added to T_t are scored zero-shot without modifying
or retraining the network.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from markov_jev.types import DecisionOutput, DecisionQuery
from markov_jev.utils.device import resolve_device
from markov_jev.utils.math_ops import brier_score, expected_calibration_error

RELATIONAL_FEATURE_DIM = 10


@dataclass
class RLCDTrainingMetrics:
    """Summary of Reinforcement Learning / Proper-Scoring Calibration training."""

    initial_loss: float
    final_loss: float
    val_gate_brier: float
    val_gate_ece: float
    choice_temperature: float
    gate_temperature: float
    device: str


class _RelationalJevNet(nn.Module):
    """Residual LayerNorm+SiLU energy and calibrated acceptance gate network."""

    def __init__(
        self,
        embedding_dim: int,
        context_dim: int | None = None,
        hidden_dim: int = 64,
        include_raw_embeddings: bool = False,
    ) -> None:
        super().__init__()
        self.embedding_dim = int(embedding_dim)
        self.context_dim = int(context_dim if context_dim is not None else embedding_dim)
        self.include_raw_embeddings = bool(include_raw_embeddings)

        if self.context_dim != self.embedding_dim:
            self.context_proj: nn.Module = nn.Linear(self.context_dim, self.embedding_dim)
        else:
            self.context_proj = nn.Identity()

        in_dim = RELATIONAL_FEATURE_DIM
        if self.include_raw_embeddings:
            in_dim += 4 * self.embedding_dim

        self.input_proj = nn.Sequential(
            nn.Linear(in_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.SiLU(),
        )
        self.res_block = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
        )
        self.utility_head = nn.Linear(hidden_dim, 1)
        self.gate_head = nn.Linear(hidden_dim, 1)

        # Positive temperature scalars calibrated via proper scoring rules
        self.log_choice_temp = nn.Parameter(torch.zeros(()))
        self.log_gate_temp = nn.Parameter(torch.zeros(()))

    @property
    def choice_temp(self) -> torch.Tensor:
        return torch.clamp(torch.exp(self.log_choice_temp), min=0.1, max=10.0)

    @property
    def gate_temp(self) -> torch.Tensor:
        return torch.clamp(torch.exp(self.log_gate_temp), min=0.1, max=10.0)

    def build_features(
        self,
        source_emb: torch.Tensor,
        cand_embs: torch.Tensor,
        markov_probs: torch.Tensor,
        context_vec: torch.Tensor,
    ) -> torch.Tensor:
        """Build rotation-invariant relational transition features of shape (K, F)."""
        k = cand_embs.shape[0]
        ctx_proj = self.context_proj(context_vec)

        src = source_emb.unsqueeze(0).expand(k, -1)
        ctx = ctx_proj.unsqueeze(0).expand(k, -1)

        eps = 1e-8
        cand_unit = cand_embs / torch.clamp(torch.norm(cand_embs, dim=-1, keepdim=True), min=eps)
        src_unit = src / torch.clamp(torch.norm(src, dim=-1, keepdim=True), min=eps)
        ctx_unit = ctx / torch.clamp(torch.norm(ctx, dim=-1, keepdim=True), min=eps)

        cand_cos_ctx = (cand_unit * ctx_unit).sum(dim=-1, keepdim=True)
        cand_dist_ctx = torch.norm(cand_embs - ctx, dim=-1, keepdim=True)
        cand_dot_ctx = (cand_embs * ctx).sum(dim=-1, keepdim=True)
        src_cos_ctx = (src_unit * ctx_unit).sum(dim=-1, keepdim=True)
        align_gain = cand_cos_ctx - src_cos_ctx
        step_dist = torch.norm(cand_embs - src, dim=-1, keepdim=True)
        cand_cos_src = (cand_unit * src_unit).sum(dim=-1, keepdim=True)
        log_prior = torch.log(torch.clamp(markov_probs, min=1e-8)).unsqueeze(-1)
        raw_prior = markov_probs.unsqueeze(-1)
        is_self = (step_dist < 1e-5).to(cand_embs.dtype)

        feats = [
            cand_cos_ctx,
            cand_dist_ctx,
            cand_dot_ctx,
            src_cos_ctx,
            align_gain,
            step_dist,
            cand_cos_src,
            log_prior,
            raw_prior,
            is_self,
        ]
        if self.include_raw_embeddings:
            feats.extend([src, cand_embs, ctx, cand_embs * ctx])

        return torch.cat(feats, dim=-1)

    def forward(
        self,
        source_emb: torch.Tensor,
        cand_embs: torch.Tensor,
        markov_probs: torch.Tensor,
        context_vec: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        x = self.build_features(source_emb, cand_embs, markov_probs, context_vec)
        h = self.input_proj(x)
        h = F.silu(h + self.res_block(h))
        utility_logits = self.utility_head(h).squeeze(-1)
        gate_logits = self.gate_head(h).squeeze(-1)
        return utility_logits, gate_logits


class NeuralEnergyJevModel:
    """Local-GPU PyTorch Decision Model trained with proper-scoring (RLCD) calibration."""

    def __init__(
        self,
        embedding_dim: int,
        context_dim: int | None = None,
        hidden_dim: int = 64,
        include_raw_embeddings: bool = False,
        device: str | torch.device | None = None,
        seed: int = 42,
    ) -> None:
        torch.manual_seed(int(seed))
        self.device = resolve_device(device)
        self.embedding_dim = int(embedding_dim)
        self.context_dim = int(context_dim if context_dim is not None else embedding_dim)
        self.net = _RelationalJevNet(
            embedding_dim=self.embedding_dim,
            context_dim=self.context_dim,
            hidden_dim=hidden_dim,
            include_raw_embeddings=include_raw_embeddings,
        ).to(self.device)
        self.net.eval()

    def _to_tensor(self, arr: np.ndarray) -> torch.Tensor:
        return torch.as_tensor(np.asarray(arr, dtype=np.float32), dtype=torch.float32, device=self.device)

    def fit_rlcd(
        self,
        source_embs: Sequence[np.ndarray],
        cand_embs_list: Sequence[np.ndarray],
        markov_probs_list: Sequence[np.ndarray],
        context_vecs: Sequence[np.ndarray],
        best_indices: Sequence[int],
        accept_targets_list: Sequence[np.ndarray],
        epochs: int = 35,
        lr: float = 3e-3,
        weight_decay: float = 1e-4,
        brier_weight: float = 2.0,
        bce_weight: float = 1.0,
        val_fraction: float = 0.2,
        seed: int = 42,
    ) -> RLCDTrainingMetrics:
        """Train and temperature-calibrate the relational decision model using proper scoring rules.

        Minimizes Choice Cross-Entropy + Gate BCE + Gate Brier score, followed by post-hoc
        temperature scaling on a held-out validation split.
        """
        n_total = len(source_embs)
        if n_total < 4:
            raise ValueError("fit_rlcd requires at least 4 training episodes")

        rng = np.random.default_rng(seed)
        perm = rng.permutation(n_total)
        n_val = max(1, int(round(n_total * val_fraction)))
        n_train = n_total - n_val
        train_idx = perm[:n_train]
        val_idx = perm[n_train:]

        # Pre-stage tensors onto target GPU/CPU device for fast training
        staged = [
            (
                self._to_tensor(source_embs[i]),
                self._to_tensor(cand_embs_list[i]),
                self._to_tensor(markov_probs_list[i]),
                self._to_tensor(context_vecs[i]),
                torch.tensor(int(best_indices[i]), dtype=torch.long, device=self.device),
                self._to_tensor(accept_targets_list[i]),
            )
            for i in range(n_total)
        ]

        # Freeze temperatures during backbone optimization, then calibrate them on val split
        backbone_params = [
            p for name, p in self.net.named_parameters() if name not in {"log_choice_temp", "log_gate_temp"}
        ]
        optimizer = torch.optim.AdamW(backbone_params, lr=lr, weight_decay=weight_decay)

        def compute_batch_loss(indices: np.ndarray) -> torch.Tensor:
            total = torch.zeros((), dtype=torch.float32, device=self.device)
            for idx in indices:
                src, cands, mprobs, ctx, best_y, acc_y = staged[int(idx)]
                u_logits, g_logits = self.net(src, cands, mprobs, ctx)
                ce = F.cross_entropy(u_logits.unsqueeze(0) / self.net.choice_temp, best_y.unsqueeze(0))
                g_probs = torch.sigmoid(g_logits / self.net.gate_temp)
                bce = F.binary_cross_entropy_with_logits(g_logits / self.net.gate_temp, acc_y)
                brier = torch.mean((g_probs - acc_y) ** 2)
                total = total + ce + bce_weight * bce + brier_weight * brier
            return total / float(len(indices))

        self.net.train()
        with torch.no_grad():
            initial_loss = float(compute_batch_loss(train_idx).item())

        batch_size = min(32, max(8, n_train // 4))
        final_loss = initial_loss
        for _ in range(epochs):
            shuffled = rng.permutation(train_idx)
            for start in range(0, len(shuffled), batch_size):
                batch = shuffled[start : start + batch_size]
                optimizer.zero_grad()
                loss = compute_batch_loss(batch)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(backbone_params, max_norm=5.0)
                optimizer.step()
            with torch.no_grad():
                final_loss = float(compute_batch_loss(train_idx).item())

        # Post-hoc temperature calibration on validation split (RLCD proper scoring)
        self.net.eval()
        with torch.no_grad():
            val_u_list: list[torch.Tensor] = []
            val_g_list: list[torch.Tensor] = []
            val_best_list: list[torch.Tensor] = []
            val_acc_list: list[torch.Tensor] = []
            for idx in val_idx:
                src, cands, mprobs, ctx, best_y, acc_y = staged[int(idx)]
                u_logits, g_logits = self.net(src, cands, mprobs, ctx)
                val_u_list.append(u_logits)
                val_g_list.append(g_logits)
                val_best_list.append(best_y)
                val_acc_list.append(acc_y)

        temp_opt = torch.optim.Adam([self.net.log_choice_temp, self.net.log_gate_temp], lr=0.05)
        for _ in range(60):
            temp_opt.zero_grad()
            cal_loss = torch.zeros((), dtype=torch.float32, device=self.device)
            for u_l, g_l, by, ay in zip(val_u_list, val_g_list, val_best_list, val_acc_list):
                ce = F.cross_entropy(u_l.unsqueeze(0) / self.net.choice_temp, by.unsqueeze(0))
                gp = torch.sigmoid(g_l / self.net.gate_temp)
                bce = F.binary_cross_entropy_with_logits(g_l / self.net.gate_temp, ay)
                brier = torch.mean((gp - ay) ** 2)
                cal_loss = cal_loss + ce + bce + brier_weight * brier
            cal_loss = cal_loss / float(len(val_u_list))
            cal_loss.backward()
            temp_opt.step()

        # Compute validation calibration metrics
        all_gate_probs: list[np.ndarray] = []
        all_gate_targets: list[np.ndarray] = []
        with torch.no_grad():
            for g_l, ay in zip(val_g_list, val_acc_list):
                gp = torch.sigmoid(g_l / self.net.gate_temp).cpu().numpy()
                all_gate_probs.append(gp)
                all_gate_targets.append(ay.cpu().numpy())

        flat_probs = np.concatenate(all_gate_probs)
        flat_targets = np.concatenate(all_gate_targets)
        val_brier = brier_score(flat_probs, flat_targets)
        val_ece = expected_calibration_error(flat_probs, (flat_targets >= 0.5).astype(np.float64), n_bins=10)

        return RLCDTrainingMetrics(
            initial_loss=initial_loss,
            final_loss=final_loss,
            val_gate_brier=val_brier,
            val_gate_ece=val_ece,
            choice_temperature=float(self.net.choice_temp.item()),
            gate_temperature=float(self.net.gate_temp.item()),
            device=str(self.device),
        )

    @classmethod
    def from_metric_calibration(
        cls,
        embedding_dim: int,
        n_episodes: int = 240,
        alignment_threshold: float = 0.55,
        self_loop_penalty: float = 0.25,
        device: str | torch.device | None = None,
        seed: int = 42,
    ) -> tuple[NeuralEnergyJevModel, RLCDTrainingMetrics]:
        """Factory creating a ready-to-use RLCD-calibrated metric decision model on the unit sphere."""
        rng = np.random.default_rng(seed)
        model = cls(embedding_dim=embedding_dim, device=device, seed=seed)

        source_embs: list[np.ndarray] = []
        cand_embs_list: list[np.ndarray] = []
        markov_probs_list: list[np.ndarray] = []
        context_vecs: list[np.ndarray] = []
        best_indices: list[int] = []
        accept_targets_list: list[np.ndarray] = []

        for ep in range(n_episodes):
            k = int(rng.integers(4, 9))
            ctx = rng.normal(0.0, 1.0, size=embedding_dim)
            ctx /= max(float(np.linalg.norm(ctx)), 1e-8)

            src = rng.normal(0.0, 1.0, size=embedding_dim)
            src /= max(float(np.linalg.norm(src)), 1e-8)

            cands = np.zeros((k, embedding_dim), dtype=np.float64)
            # Mix in-distribution episodes (some aligned candidates) and OOD episodes (none aligned)
            is_ood = (ep % 4 == 0)
            for j in range(k):
                if j == 0:
                    vec = src.copy()
                elif not is_ood and j <= 2:
                    vec = ctx + rng.normal(0.0, 0.28, size=embedding_dim)
                else:
                    # Orthogonal / unrelated candidate
                    vec = rng.normal(0.0, 1.0, size=embedding_dim)
                    if is_ood:
                        vec = vec - float(np.dot(vec, ctx)) * ctx
                vec /= max(float(np.linalg.norm(vec)), 1e-8)
                cands[j] = vec

            raw_p = rng.dirichlet(np.ones(k))
            cos_align = cands @ ctx
            is_self = (np.linalg.norm(cands - src[None, :], axis=1) < 1e-5).astype(np.float64)
            true_utility = cos_align - self_loop_penalty * is_self
            best_idx = int(np.argmax(true_utility))
            # Soft calibrated acceptability target: high when alignment exceeds threshold and not stale
            accept_probs = 1.0 / (1.0 + np.exp(-8.0 * (cos_align - alignment_threshold - 0.15 * is_self)))
            accept_targets = (rng.random(k) < accept_probs).astype(np.float64)

            source_embs.append(src)
            cand_embs_list.append(cands)
            markov_probs_list.append(raw_p)
            context_vecs.append(ctx)
            best_indices.append(best_idx)
            accept_targets_list.append(accept_targets)

        metrics = model.fit_rlcd(
            source_embs=source_embs,
            cand_embs_list=cand_embs_list,
            markov_probs_list=markov_probs_list,
            context_vecs=context_vecs,
            best_indices=best_indices,
            accept_targets_list=accept_targets_list,
            epochs=35,
            seed=seed,
        )
        return model, metrics

    def evaluate(self, query: DecisionQuery) -> DecisionOutput:
        """Evaluate all candidate transitions in a single batched GPU/CPU forward pass."""
        proposal = query.proposal
        ctx = query.context
        if ctx.vector is not None:
            ctx_vec = ctx.vector
        else:
            # Neutral fallback vector when only text context is supplied
            ctx_vec = np.zeros(self.context_dim, dtype=np.float64)

        cand_embs = np.vstack([c.embedding for c in proposal.candidates])

        self.net.eval()
        with torch.no_grad():
            src_t = self._to_tensor(proposal.source_state.embedding)
            cands_t = self._to_tensor(cand_embs)
            mprobs_t = self._to_tensor(proposal.markov_probs)
            ctx_t = self._to_tensor(ctx_vec)

            utility_logits, gate_logits = self.net(src_t, cands_t, mprobs_t, ctx_t)
            gate_probs = torch.sigmoid(gate_logits / self.net.gate_temp)
            cand_probs = torch.softmax(utility_logits / self.net.choice_temp, dim=0)

            accept_prob = float(gate_probs[proposal.proposed_index].item())
            confidence = float(torch.max(gate_probs).item())
            cand_probs_np = cand_probs.cpu().numpy().astype(np.float64)
            utilities_np = utility_logits.cpu().numpy().astype(np.float64)
            gate_probs_np = gate_probs.cpu().numpy().astype(np.float64)

        return DecisionOutput(
            accept_prob=accept_prob,
            candidate_probs=cand_probs_np,
            candidate_utilities=utilities_np,
            confidence=confidence,
            metadata={
                "backend": "neural_energy_jev",
                "device": str(self.device),
                "gate_probs": gate_probs_np.tolist(),
            },
        )
