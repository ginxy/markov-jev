"""Unit tests for numerically stable math utilities and local GPU/CPU device resolution."""

from __future__ import annotations

import numpy as np
import pytest
import torch

from markov_jev.utils import (
    brier_score,
    device_summary,
    effective_support_size,
    expected_calibration_error,
    fuse_prior_likelihood,
    resolve_device,
    row_kl_divergence,
    shannon_entropy,
    stable_softmax,
)


def test_stable_softmax_extreme_logits() -> None:
    logits = np.array([1000.0, 1001.0, 999.0])
    probs = stable_softmax(logits, temperature=1.0)
    assert np.all(np.isfinite(probs))
    assert np.isclose(np.sum(probs), 1.0)
    assert np.argmax(probs) == 1

    with pytest.raises(ValueError):
        stable_softmax(logits, temperature=0.0)


def test_fuse_prior_likelihood_boundary_exponents_and_zeros() -> None:
    prior = np.array([0.0, 0.7, 0.3])
    likelihood = np.array([0.8, 0.2, 0.0])

    # beta=0 reduces purely to likelihood
    p_only_like = fuse_prior_likelihood(prior, likelihood, beta=0.0, lam=1.0)
    assert np.all(np.isfinite(p_only_like))
    assert np.isclose(np.sum(p_only_like), 1.0)
    assert np.allclose(p_only_like, likelihood, atol=1e-6)

    # lam=0 reduces purely to prior
    p_only_prior = fuse_prior_likelihood(prior, likelihood, beta=1.0, lam=0.0)
    assert np.all(np.isfinite(p_only_prior))
    assert np.allclose(p_only_prior, prior, atol=1e-6)

    # Coupled mode balances both and favors index 1 (only entry nonzero in both)
    p_coupled = fuse_prior_likelihood(prior, likelihood, beta=1.0, lam=1.0)
    assert np.all(np.isfinite(p_coupled))
    assert np.isclose(np.sum(p_coupled), 1.0)
    assert int(np.argmax(p_coupled)) == 1


def test_entropy_and_effective_support() -> None:
    uniform = np.full(4, 0.25)
    assert np.isclose(shannon_entropy(uniform), np.log(4.0))
    assert np.isclose(effective_support_size(uniform), 4.0)

    degenerate = np.array([1.0, 0.0, 0.0, 0.0])
    assert np.isclose(shannon_entropy(degenerate), 0.0)
    assert np.isclose(effective_support_size(degenerate), 1.0)


def test_brier_and_ece_calibration_metrics() -> None:
    # Perfect binary calibration
    probs = np.array([0.0, 1.0, 1.0, 0.0])
    targets = np.array([0.0, 1.0, 1.0, 0.0])
    assert np.isclose(brier_score(probs, targets), 0.0)
    assert np.isclose(expected_calibration_error(probs, targets, n_bins=5), 0.0)

    # Multiclass Brier with integer labels
    mc_probs = np.array([[0.8, 0.2], [0.1, 0.9]])
    mc_targets = np.array([0, 1])
    expected_mc = np.mean([0.2**2 + 0.2**2, 0.1**2 + 0.1**2])
    assert np.isclose(brier_score(mc_probs, mc_targets), expected_mc)

    # KL divergence is 0 for identical distributions and positive otherwise
    assert np.isclose(row_kl_divergence(np.array([0.5, 0.5]), np.array([0.5, 0.5])), 0.0)
    assert row_kl_divergence(np.array([0.9, 0.1]), np.array([0.5, 0.5])) > 0.0


def test_device_resolution_and_summary() -> None:
    auto_dev = resolve_device("auto")
    assert isinstance(auto_dev, torch.device)

    cpu_dev = resolve_device("cpu")
    assert cpu_dev == torch.device("cpu")

    summary = device_summary(cpu_dev)
    assert summary["backend"] == "cpu"
    assert summary["device"] == "cpu"
    assert "torch_version" in summary
