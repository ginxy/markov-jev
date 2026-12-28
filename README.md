# `markov-jev`

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25728448.svg)](https://doi.org/10.5281/zenodo.25728448)
[![Software License: PolyForm Noncommercial 1.0.0](https://img.shields.io/badge/code%20license-PolyForm%20Noncommercial%201.0.0-f59e0b.svg)](LICENSE)
[![Paper License: CC BY-NC 4.0](https://img.shields.io/badge/paper%20license-CC%20BY--NC%204.0-2563eb.svg)](paper/Markov_JEV_Stochastic_Decision_Processes.pdf)

A content-agnostic, reusable Python framework that couples a dynamic **Markov state-transition process** over an evolving state space $\mathcal{T}_t = (S_t, W_t, P_t, \phi)$ with a pluggable local-GPU **Decision Model** ("JEV" *pars pro toto*).

- **Preprint PDF:** [paper/Markov_JEV_Stochastic_Decision_Processes.pdf](paper/Markov_JEV_Stochastic_Decision_Processes.pdf)
- **Zenodo DOIs:** Version `v0.1.0`: [`10.5281/zenodo.25728448`](https://doi.org/10.5281/zenodo.25728448) · Latest-version Concept DOI: [`10.5281/zenodo.25728447`](https://doi.org/10.5281/zenodo.25728447)
- **Paper Sources:** [paper/markov_jev_paper.typ](paper/markov_jev_paper.typ) & [paper/markov_jev_paper.tex](paper/markov_jev_paper.tex)
- **Author:** Fabrizio Esposito (`esposito.fabi@gmail.com`)

![Markov-JEV Studio Interactive Inspector](outputs/studio_gui_screenshot.png)

## Core Concept

Discriminative ("System-1") decision models output fast, calibrated probabilities over closed option sets, but on their own they are **stateless and static**: identical contexts collapse into repetitive deterministic choices, and fixed option sets cannot adapt when novel regimes emerge. Pure Markov chains provide stochastic exploration and temporal momentum, but drift blindly without semantic context.

`markov-jev` couples them into a **semantically guided, dynamically extensible stochastic process**:
1. **Construct $\mathcal{T}_0$:** Bootstrap an initially undefined state-transition space via embedding-kernel induction (`EmbeddingKernelBuilder`), empirical sequence traces (`EmpiricalTraceBuilder`), or factorized local moves (`ProceduralFactorBuilder`).
2. **Propose & Gate / Fuse:** At each step, the Markov chain proposes a stochastic transition $s'_{\text{prop}} \sim P_t(\cdot \mid s_t)$ alongside reachable neighbors and probabilities. The pluggable Decision Model evaluates the transition under live context $c_t$ and either accepts the stochastic proposal or overrides via a log-space fused posterior $\pi_t(s') \propto P_t(s' \mid s_t)^\beta L_D(s' \mid s_t, c_t)^\lambda$.
3. **Dynamic Frontier Expansion:** When the Decision Model's sufficiency confidence drops below threshold $\tau$ (signaling an unseen regime absent from $S_t$), a `FrontierExpander` mints new state(s) into $S_{t+1}$ and wires them into $P_{t+1}$. Both decision backends evaluate variable-cardinality relational queries and score newly expanded states **zero-shot** without retraining.
4. **Optional Transition Plasticity:** `TransitionUpdater` (`DIRICHLET` or `POSTERIOR_EMA`) adapts $P_t$ online from JEV accepts and overrides.

See [docs/ARTICLE_FORMALISM.md](docs/ARTICLE_FORMALISM.md) for the complete mathematical specification and publication outline.

---

## Installation

Requires Python 3.11+ (pinned to `3.12` via `.python-version` for optimal Windows & AMD ROCm wheel compatibility) and [`uv`](https://docs.astral.sh/uv/):

```powershell
uv sync --extra dev
```

Verify the installation and run the test suite:

```powershell
uv run pytest -v
```

---

## Local GPU Acceleration (Including AMD Radeon AI PRO R9700 on Windows)

`markov-jev` automatically selects the fastest local PyTorch backend via `markov_jev.resolve_device()` in priority order: **CUDA / AMD ROCm (HIP)** $\to$ **Intel XPU** $\to$ **Apple MPS** $\to$ **Windows DirectML (`torch_directml`)** $\to$ **CPU**.

### Option 1: Native PyTorch GPU (ROCm on Windows for Radeon AI PRO R9700 `gfx1201`)
Because `.python-version` targets Python `3.12`, you can install AMD's official Windows ROCm PyTorch wheels directly into `.venv`. On ROCm, PyTorch exposes HIP through the `torch.cuda` interface, so `resolve_device("auto")` detects your Radeon AI PRO R9700 automatically with zero code changes.

### Option 2: Connecting to `llm.asm` (AMD R9700 Vulkan / ROCm) or Ollama
If you use **`llm.asm`**'s portable AMD host (`variants/portable/deploy.ps1`, serving `Qwen4-35B-A3B` at 2,500–2,900 tok/s prefill on an AMD Radeon AI PRO R9700 via `llama-vulkan-qwen4` or `amd-rocm` on `:8080`), `LocalServerLogitJevModel` connects directly out of the box—supporting both OpenAI `/v1/completions` and native `llama.cpp` `/completion` (`n_probs`) logprob extraction:

```powershell
# 1. Start llm.asm portable server on :8080 (from your llm.asm repo):
#    .\variants\portable\deploy.ps1
# 2. Point markov-jev (CLI or GUI) at http://127.0.0.1:8080/v1:
uv run python examples/case_study_adaptive_incident.py --server-url http://127.0.0.1:8080/v1 --model Qwen4-35B-A3B
```

> **Design Note (`markov-jev` vs. `llm.asm/05-ebpf-jev`):** In `05-ebpf-jev`, temporal state is compressed implicitly into a 32-byte hidden vector `h[32]` alongside an `uncertainty` head. In `markov-jev`, temporal dynamics are lifted out into an **explicit, inspectable, dynamically extensible Markov transition space $\mathcal{T}_t$**, where low sufficiency confidence ($\kappa_t$, dual to `uncertainty`) triggers online state-space growth.

### Option 3: Direct HuggingFace Local Model on GPU
```powershell
uv run python examples/case_study_adaptive_incident.py --hf-model Qwen/Qwen2.5-1.5B-Instruct
```

---

## Interactive Visual GUI (`Markov-JEV Studio`)

Launch the zero-dependency interactive web studio to inspect the live dataflow—Markov proposals, JEV accept/override decisions, per-candidate Prior vs. Likelihood vs. Posterior probability bars, dynamic graph expansion, and transition-matrix plasticity heatmaps:

```powershell
uv run markov-jev-gui
# or:
uv run python examples/run_gui.py --port 8765 --scenario incident
```

Key GUI features (designed for both live exploration and publication screenshots):
- **Paper Light / Studio Dark Theme Toggle:** Switch between an academic white-background layout (ideal for article figures/screenshots) and dark mode.
- **5-Stage Live Pipeline Strip:** Traces `Context c_t` $\to$ `Markov Proposal` $\to$ `JEV Kernel (α, κ)` $\to$ `Frontier Gate (κ < τ)` $\to$ `Verdict & Plasticity ΔP_t` step-by-step.
- **Interactive SVG State-Transition Graph $\mathcal{T}_t$:** Click any state node to inspect its payload and outgoing probabilities; watch newly expanded frontier states appear in green and edge thicknesses adapt in real time.
- **Candidate Breakdown & Live Sliders:** Compare `Markov Prior P_t`, `JEV Likelihood L_D`, and `Fused Posterior π_t` side-by-side while tuning $\beta$, $\lambda$, $\tau$, and plasticity mode, or click **⚡ Unseen Regime** to trigger frontier expansion on demand.
- **`llm.asm :8080` Live Probe:** Auto-detects a running local `llm.asm` / `llama-server` instance on `:8080` so you can toggle between the fast PyTorch RLCD Neural backend and a live 35B/74B GPU server in one click.

---

## Quickstart API

```python
import numpy as np
from markov_jev import (
    Context,
    CouplingMode,
    EmbeddingKernelBuilder,
    EngineConfig,
    LatentPerturbationExpander,
    MarkovJevEngine,
    NeuralEnergyJevModel,
    PlasticityMode,
    StateNode,
    TransitionUpdater,
)

# 1. Bootstrap T_0 from seed states
states = [
    StateNode(state_id=f"s{i}", label=f"Mode {i}", embedding=np.eye(8)[i])
    for i in range(4)
]
space = EmbeddingKernelBuilder(states, bandwidth=0.9).build()

# 2. Instantiate a calibrated local-GPU Neural JEV decision model
jev, cal_metrics = NeuralEnergyJevModel.from_metric_calibration(embedding_dim=8)

# 3. Run the coupled stochastic decision process with dynamic frontier expansion & plasticity
engine = MarkovJevEngine(
    space=space,
    decision_model=jev,
    config=EngineConfig(coupling_mode=CouplingMode.PROPOSAL_GATE, beta=0.55, lam=1.0),
    expander=LatentPerturbationExpander(),
    updater=TransitionUpdater(mode=PlasticityMode.DIRICHLET),
)

next_state_id, record = engine.step("s0", Context(vector=np.eye(8)[6], step=0))
print(next_state_id, record.accepted_proposal, record.expanded_state_ids, record.num_states_in_T)
```

---

## Reproducing Article Benchmarks & Case Study

### 1. Quantitative Non-Stationary Ablation Benchmark (20 Seeds)
```powershell
uv run python examples/benchmark_nonstationary.py
```
Generates:
- `outputs/benchmark_results.png` — 2×2 publication figure (rolling reward, $|S_t|$ growth, reward-vs-entropy Pareto frontier, acceptance-rate adaptation)
- `outputs/benchmark_table.md` — Markdown ablation summary table
- `outputs/benchmark_summary.json` — Complete JSON metrics & RLCD calibration diagnostics

### 2. Semantic Adaptive Incident Controller Case Study
```powershell
uv run python examples/case_study_adaptive_incident.py
```
Generates:
- `outputs/case_study_trace.md` — Annotated 24-step trace showing Markov proposals, JEV overrides, and online semantic frontier expansion
- `outputs/case_study_graph.png` — Side-by-side graph evolution from $\mathcal{T}_0$ to $\mathcal{T}_{24}$

---

## Project Structure

```text
src/markov_jev/
├── types.py                # StateNode, Context, TransitionProposal, DecisionQuery/Output, StepRecord
├── state_space.py          # Dynamic TransitionSpace T_t = (S_t, W_t, P_t, phi)
├── plasticity.py           # TransitionUpdater (NONE, DIRICHLET, POSTERIOR_EMA)
├── engine.py               # MarkovJevEngine (PROPOSAL_GATE, POSTERIOR_FUSION, PURE_MARKOV, PURE_GREEDY_DECISION)
├── metrics.py              # Entropy, acceptance dynamics, KL drift, multi-seed aggregation
├── builders/
│   ├── base.py             # StateEncoder, StateSpaceBuilder, FrontierExpander protocols
│   ├── constructors.py     # EmbeddingKernelBuilder, EmpiricalTraceBuilder, ProceduralFactorBuilder
│   └── expanders.py        # LatentPerturbationExpander, SemanticCallbackExpander
├── decision/
│   ├── base.py             # DecisionModel ('JEV') protocol
│   ├── neural.py           # PyTorch NeuralEnergyJevModel + RLCD proper-scoring trainer
│   └── slm.py              # Single-pass TransformersLogitJevModel & LocalServerLogitJevModel
└── utils/
    ├── device.py           # resolve_device() (ROCm/CUDA, XPU, MPS, DirectML, CPU)
    └── math_ops.py         # Log-space fusion, softmax, entropy, Brier, ECE, KL
```

---

## License & Commercial Use

- **Software & Code (`src/`, `examples/`, `tests/`):** Licensed under the **[PolyForm Noncommercial License 1.0.0](LICENSE)** — free for research, education, personal study, and noncommercial use.
- **Scientific Paper & Figures (`paper/`, `outputs/`):** Licensed under **Creative Commons Attribution-NonCommercial 4.0 International (CC BY-NC 4.0)**.
- **Commercial / Business Applications:** Require explicit prior written permission from the author: **Fabrizio Esposito** (`esposito.fabi@gmail.com`).

## Citation

```bibtex
@misc{esposito2026markovjev,
  author       = {Esposito, Fabrizio},
  title        = {Markov-JEV: Extending Discriminative Decision Models into Dynamically Extensible Stochastic Processes},
  year         = {2026},
  month        = dec,
  publisher    = {Zenodo},
  version      = {0.1.0},
  doi          = {10.5281/zenodo.25728448},
  url          = {https://doi.org/10.5281/zenodo.25728448}
}
```
