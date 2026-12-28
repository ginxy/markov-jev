"""Protocol definition for pluggable Decision Models ('JEV' pars pro toto)."""

from __future__ import annotations

from typing import Protocol

from markov_jev.types import DecisionOutput, DecisionQuery


class DecisionModel(Protocol):
    """Evaluates a Markov transition proposal and candidate neighborhood under context c_t."""

    def evaluate(self, query: DecisionQuery) -> DecisionOutput:
        ...
