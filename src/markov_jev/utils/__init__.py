"""Utility subpackage for device resolution and numerically stable math."""

from markov_jev.utils.device import device_summary, resolve_device
from markov_jev.utils.math_ops import (
    brier_score,
    effective_support_size,
    expected_calibration_error,
    fuse_prior_likelihood,
    row_kl_divergence,
    shannon_entropy,
    stable_softmax,
)

__all__ = [
    "resolve_device",
    "device_summary",
    "stable_softmax",
    "fuse_prior_likelihood",
    "shannon_entropy",
    "effective_support_size",
    "brier_score",
    "expected_calibration_error",
    "row_kl_divergence",
]
