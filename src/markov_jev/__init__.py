"""markov-jev: Content-agnostic Markov-coupled dynamic decision framework."""

from markov_jev.builders import (
    EmbeddingKernelBuilder,
    EmpiricalTraceBuilder,
    FrontierExpander,
    LatentPerturbationExpander,
    ProceduralFactorBuilder,
    SemanticCallbackExpander,
    StateEncoder,
    StateSpaceBuilder,
)
from markov_jev.decision import (
    DecisionModel,
    LocalServerLogitJevModel,
    NeuralEnergyJevModel,
    RLCDTrainingMetrics,
    SinglePassPromptFormatter,
    TransformersLogitJevModel,
    probe_local_server,
)
from markov_jev.engine import CouplingMode, EngineConfig, MarkovJevEngine
from markov_jev.metrics import TrajectorySummary, aggregate_multi_seed, summarize_trajectory
from markov_jev.plasticity import PlasticityMode, TransitionUpdater
from markov_jev.state_space import TransitionSpace
from markov_jev.types import (
    Context,
    DecisionOutput,
    DecisionQuery,
    StateNode,
    StepRecord,
    TransitionProposal,
)
from markov_jev.utils import device_summary, resolve_device

__version__ = "0.1.0"

__all__ = [
    "__version__",
    "StateNode",
    "Context",
    "TransitionProposal",
    "DecisionQuery",
    "DecisionOutput",
    "StepRecord",
    "TransitionSpace",
    "PlasticityMode",
    "TransitionUpdater",
    "StateEncoder",
    "StateSpaceBuilder",
    "FrontierExpander",
    "EmbeddingKernelBuilder",
    "EmpiricalTraceBuilder",
    "ProceduralFactorBuilder",
    "LatentPerturbationExpander",
    "SemanticCallbackExpander",
    "DecisionModel",
    "NeuralEnergyJevModel",
    "RLCDTrainingMetrics",
    "SinglePassPromptFormatter",
    "TransformersLogitJevModel",
    "LocalServerLogitJevModel",
    "probe_local_server",
    "CouplingMode",
    "EngineConfig",
    "MarkovJevEngine",
    "TrajectorySummary",
    "summarize_trajectory",
    "aggregate_multi_seed",
    "resolve_device",
    "device_summary",
]
