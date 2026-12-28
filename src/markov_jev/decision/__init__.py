"""Pluggable local-GPU Decision Model ('JEV' abstraction) backends."""

from markov_jev.decision.base import DecisionModel
from markov_jev.decision.neural import NeuralEnergyJevModel, RLCDTrainingMetrics
from markov_jev.decision.slm import (
    LocalServerLogitJevModel,
    SinglePassPromptFormatter,
    TransformersLogitJevModel,
    probe_local_server,
)

__all__ = [
    "DecisionModel",
    "NeuralEnergyJevModel",
    "RLCDTrainingMetrics",
    "SinglePassPromptFormatter",
    "TransformersLogitJevModel",
    "LocalServerLogitJevModel",
    "probe_local_server",
]
