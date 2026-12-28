"""Numerically stable probabilistic, calibration, and information-theoretic utilities."""

from __future__ import annotations

import numpy as np
from scipy.special import softmax as scipy_softmax


def stable_softmax(logits: np.ndarray, temperature: float = 1.0) -> np.ndarray:
    """Compute temperature-scaled softmax stably in float64."""
    if temperature <= 0.0:
        raise ValueError(f"temperature must be strictly positive, got {temperature}")
    arr = np.asarray(logits, dtype=np.float64)
    if arr.ndim != 1 or arr.size == 0:
        raise ValueError(f"logits must be a non-empty 1D array, got shape {arr.shape}")
    scaled = arr / float(temperature)
    scaled = scaled - np.max(scaled)
    probs = scipy_softmax(scaled)
    total = float(np.sum(probs))
    if not np.isfinite(total) or total <= 0.0:
        return np.full(arr.shape, 1.0 / arr.size, dtype=np.float64)
    return probs / total


def fuse_prior_likelihood(
    prior: np.ndarray,
    likelihood: np.ndarray,
    beta: float = 1.0,
    lam: float = 1.0,
    eps: float = 1e-12,
) -> np.ndarray:
    """Compute normalized posterior pi_i proportional to prior_i^beta * likelihood_i^lam in log-space.

    Computing in log-space prevents 0**0, underflow, and NaN issues at boundary exponents
    such as beta=0 (pure decision model) or lam=0 (pure Markov prior).
    """
    p = np.asarray(prior, dtype=np.float64)
    l = np.asarray(likelihood, dtype=np.float64)
    if p.ndim != 1 or l.ndim != 1 or p.shape != l.shape or p.size == 0:
        raise ValueError(
            f"prior and likelihood must be non-empty 1D arrays of matching shape, got {p.shape} and {l.shape}"
        )

    log_w = np.zeros_like(p, dtype=np.float64)
    if beta != 0.0:
        log_w += float(beta) * np.log(np.clip(p, eps, 1.0))
    if lam != 0.0:
        log_w += float(lam) * np.log(np.clip(l, eps, 1.0))

    return stable_softmax(log_w, temperature=1.0)


def shannon_entropy(probs: np.ndarray, eps: float = 1e-12) -> float:
    """Compute Shannon entropy H(p) = -sum_i p_i log(p_i) in nats."""
    p = np.asarray(probs, dtype=np.float64)
    if p.size == 0:
        return 0.0
    total = float(np.sum(p))
    if total <= 0.0:
        return 0.0
    p = p / total
    mask = p > eps
    return float(-np.sum(p[mask] * np.log(p[mask])))


def effective_support_size(probs: np.ndarray, eps: float = 1e-12) -> float:
    """Compute perplexity / effective number of states exp(H(p))."""
    return float(np.exp(shannon_entropy(probs, eps=eps)))


def brier_score(pred_probs: np.ndarray, targets: np.ndarray) -> float:
    """Compute Brier score for binary (N,) or multiclass (N, C) probability predictions.

    For multiclass predictions of shape (N, C), ``targets`` may be either integer class
    indices of shape (N,) or one-hot / soft probability targets of shape (N, C).
    """
    p = np.asarray(pred_probs, dtype=np.float64)
    y = np.asarray(targets, dtype=np.float64)

    if p.ndim == 1:
        if y.shape != p.shape:
            raise ValueError(f"Binary targets shape {y.shape} must match predictions {p.shape}")
        return float(np.mean((p - y) ** 2))

    if p.ndim == 2:
        n, c = p.shape
        if y.ndim == 1 and y.shape == (n,):
            y_onehot = np.zeros((n, c), dtype=np.float64)
            y_onehot[np.arange(n), y.astype(np.int64)] = 1.0
            y = y_onehot
        elif y.shape != p.shape:
            raise ValueError(f"Multiclass targets shape {y.shape} incompatible with {p.shape}")
        return float(np.mean(np.sum((p - y) ** 2, axis=1)))

    raise ValueError(f"pred_probs must be 1D or 2D, got shape {p.shape}")


def expected_calibration_error(
    confidences: np.ndarray,
    accuracies: np.ndarray,
    n_bins: int = 10,
) -> float:
    """Compute Expected Calibration Error (ECE) in [0, 1]."""
    conf = np.clip(np.asarray(confidences, dtype=np.float64), 0.0, 1.0)
    acc = np.asarray(accuracies, dtype=np.float64)
    if conf.shape != acc.shape or conf.ndim != 1 or conf.size == 0:
        raise ValueError("confidences and accuracies must be matching non-empty 1D arrays")
    if n_bins < 1:
        raise ValueError("n_bins must be >= 1")

    bin_edges = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    n = float(conf.size)
    for b in range(n_bins):
        lo, hi = bin_edges[b], bin_edges[b + 1]
        if b == 0:
            mask = (conf >= lo) & (conf <= hi)
        else:
            mask = (conf > lo) & (conf <= hi)
        count = int(np.sum(mask))
        if count > 0:
            avg_conf = float(np.mean(conf[mask]))
            avg_acc = float(np.mean(acc[mask]))
            ece += (count / n) * abs(avg_acc - avg_conf)
    return float(ece)


def row_kl_divergence(p: np.ndarray, q: np.ndarray, eps: float = 1e-12) -> float:
    """Compute KL divergence D_KL(p || q) between two 1D probability vectors."""
    p_arr = np.asarray(p, dtype=np.float64)
    q_arr = np.asarray(q, dtype=np.float64)
    if p_arr.shape != q_arr.shape or p_arr.ndim != 1:
        raise ValueError(f"p and q must be matching 1D arrays, got {p_arr.shape} and {q_arr.shape}")
    p_norm = np.clip(p_arr, eps, 1.0)
    p_norm = p_norm / np.sum(p_norm)
    q_norm = np.clip(q_arr, eps, 1.0)
    q_norm = q_norm / np.sum(q_norm)
    return float(np.sum(p_norm * np.log(p_norm / q_norm)))
