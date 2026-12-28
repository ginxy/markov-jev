# Mathematical Formalism & Scientific Article Companion (`markov-jev`)

This document provides the formal mathematical specification underlying `markov-jev` and maps every equation directly to its software implementation and empirical evaluation artifacts to support scientific publication.

---

## 1. Problem Formulation: Making Discriminative Decision Models Stochastic and Extensible

A discriminative ("System-1") decision model $D$ maps a context $c_t \in \mathcal{C}$ and a closed candidate set to calibrated probabilities. Taken alone, $D$ suffers from two structural limitations:
1. **Static Determinism:** Under greedy selection $s_{t+1} = \arg\max_{s' \in S} L_D(s' \mid s_t, c_t)$, identical or slowly varying contexts collapse trajectories into repetitive low-entropy loops.
2. **Closed-World Rigidity:** Conventional $N$-way classifiers rely on a fixed output dimension $|S_0| = N$ and cannot evaluate or discover novel states when the environment shifts outside $S_0$.

Conversely, a pure Markov chain $(S, P)$ induces rich stochastic dynamics over time but is context-blind. **`markov-jev`** couples both mechanisms into a **Semantically Steered, Dynamically Extensible Stochastic Process**.

---

## 2. Core Formal Objects

### 2.1 Evolving State-Transition Space $\mathcal{T}_t$
Implemented in `src/markov_jev/state_space.py` (`TransitionSpace`).

At discrete step $t \in \mathbb{N}_0$, the state-transition space is the quadruple:
$$\mathcal{T}_t = (S_t, W_t, P_t, \phi)$$
where:
- $S_t = \{s_1, \dots, s_{N_t}\}$ is a finite, dynamically extensible set of states ($S_t \subseteq S_{t+1}$).
- $\phi: S_t \to \mathbb{R}^d$ maps each state node (seed, induced, or newly synthesized) to a latent embedding, enabling zero-shot evaluation without modifying model architecture.
- $W_t \in \mathbb{R}_{\ge 0}^{N_t \times N_t}$ is a non-negative Dirichlet transition weight matrix with strictly positive row sums.
- $P_t(s_j \mid s_i) = \frac{(W_t)_{i,j}}{\sum_{k=1}^{N_t} (W_t)_{i,k}}$ is the row-stochastic Markov transition kernel.

### 2.2 Bootstrapping an Initially Undefined Space $\mathcal{T}_0$
Implemented in `src/markov_jev/builders/constructors.py`.

Because $\mathcal{T}$ is undefined at initialization, `markov-jev` provides three content-agnostic constructors:
1. **Embedding Kernel Induction (`EmbeddingKernelBuilder`):** Given seed embeddings $\{\phi(s_i)\}$, induces an ergodic prior kernel via RBF affinities $K_{ij} = \exp(-\|\phi(s_i)-\phi(s_j)\|_2^2 / 2\sigma^2)$ with self-loop inertia $\gamma$ and concentration $\kappa_0$.
2. **Empirical Trace Induction (`EmpiricalTraceBuilder`):** Estimates $W_0(s, s') = \alpha_0 + N_{\text{obs}}(s \to s')$ from historical sequences with Dirichlet smoothing $\alpha_0$.
3. **Procedural Factor Graphs (`ProceduralFactorBuilder`):** Constructs $S_0$ from compositional factor axes with edges between states within Hamming radius $r$.

---

## 3. Pluggable Decision Kernel $D$ ("JEV" *Pars Pro Toto*)

Implemented in `src/markov_jev/decision/`.

Given current state $s_t$, reachable candidate neighborhood $\mathcal{N}_t(s_t) \subseteq S_t$, Markov probabilities $p_t = \{P_t(s' \mid s_t)\}_{s' \in \mathcal{N}_t}$, stochastic proposal $s'_{\text{prop}} \sim p_t$, and live context $c_t$, any `DecisionModel` returns:
$$D(s_t, s'_{\text{prop}}, \mathcal{N}_t, p_t, c_t) = \big(\alpha_t,\; L_D(\cdot \mid s_t, c_t),\; U_D(\cdot),\; \kappa_t\big)$$
where:
- $\alpha_t \in [0, 1]$: calibrated acceptance probability (`noul` primitive) for the Markov-proposed transition $s_t \to s'_{\text{prop}}$.
- $L_D(\cdot \mid s_t, c_t) \in \Delta^{|\mathcal{N}_t|-1}$: calibrated likelihood/preference distribution (`choice` primitive) over $\mathcal{N}_t(s_t)$.
- $U_D(\cdot) \in \mathbb{R}^{|\mathcal{N}_t|}$: raw utilities / negative energies (`score` primitive).
- $\kappa_t \in [0, 1]$: sufficiency confidence measuring whether *at least one* state in $\mathcal{N}_t(s_t)$ adequately satisfies $c_t$.

### 3.1 Zero-Shot Extensibility via Relational Invariants (`NeuralEnergyJevModel`)
Rather than a fixed $N$-class linear head, `NeuralEnergyJevModel` scores each candidate transition $(s_t \to s'_i)$ in parallel via a shared residual network $f_\theta(x_i)$ over **rotation-invariant relational features**:
$$x_i = \Big[\cos(\phi(s'_i), \psi(c_t)),\; \|\phi(s'_i)-\psi(c_t)\|_2,\; \phi(s'_i)^\top \psi(c_t),\; \cos(\phi(s_t), \psi(c_t)),\; \Delta_{\text{align}},\; \|\phi(s'_i)-\phi(s_t)\|_2,\; \cos(\phi(s'_i), \phi(s_t)),\; \log P_t(s'_i \mid s_t),\; P_t(s'_i \mid s_t),\; \mathbb{I}[s'_i = s_t]\Big]$$

**Calibration Objective (Proper Scoring / RLCD):**
$$\mathcal{L}_{\text{RLCD}}(\theta) = \mathcal{L}_{\text{CE}}\big(\text{softmax}(U_\theta / T_c), y^*\big) + \alpha_{\text{bce}} \mathcal{L}_{\text{BCE}}\big(\sigma(g_\theta / T_g), y_{\text{acc}}\big) + \alpha_{\text{brier}} \frac{1}{K}\sum_{i=1}^K \big(\sigma(g_{\theta,i} / T_g) - y_{\text{acc},i}\big)^2$$
with post-hoc temperature scaling $(T_c, T_g)$ on a validation split. Because $x_i$ depends only on relative geometry and transition priors, the frozen network $f_\theta$ immediately detects out-of-distribution contexts ($\kappa_t = \max_i \sigma(g_{\theta,i} / T_g) < \tau$) and evaluates newly minted states zero-shot.

### 3.2 Single-Pass Non-Autoregressive Local SLM Logits (`TransformersLogitJevModel`, `LocalServerLogitJevModel`)
For rich semantic states, the SLM formats $\mathcal{N}_t(s_t)$ as closed single-letter options $\{A, \dots, K\}$ plus a reserved frontier token $Z$ (`NONE_SUITABLE / EXPAND_STATE_SPACE`) and performs **one forward pass** to read exact next-token logits $z_A, \dots, z_K, z_Z$, yielding $\kappa_t = 1 - P(Z)$ with zero generative hallucination or JSON parsing overhead.

---

## 4. Coupled Stochastic Transition Kernels

Implemented in `src/markov_jev/engine.py` (`MarkovJevEngine`).

Define the log-space **Prior–Likelihood Tilted Posterior** over $\mathcal{N}_t(s_t)$:
$$\pi_t(s' \mid s_t, c_t) = \frac{P_t(s' \mid s_t)^\beta \, L_D(s' \mid s_t, c_t)^\lambda}{\sum_{\tilde{s} \in \mathcal{N}_t(s_t)} P_t(\tilde{s} \mid s_t)^\beta \, L_D(\tilde{s} \mid s_t, c_t)^\lambda}$$

1. **Proposal-Gate Kernel (`PROPOSAL_GATE` — Semantic Metropolis–Hastings):**
   Draw $s'_{\text{prop}} \sim P_t(\cdot \mid s_t)$ and $u \sim \text{Uniform}(0, 1)$.
   - If $u < \alpha_t$, **accept** $s_{t+1} = s'_{\text{prop}}$.
   - Otherwise, **override** by sampling $s_{t+1}$ from $\pi_t(\cdot \mid s_t, c_t, s' \neq s'_{\text{prop}})$.
2. **Posterior Fusion Kernel (`POSTERIOR_FUSION`):** Sample $s_{t+1} \sim \pi_t(\cdot \mid s_t, c_t)$ directly.
3. **Limiting Ablations:**
   - $\lambda = 0$ (no gate) $\implies$ `PURE_MARKOV` (context-blind exploration).
   - $\beta = 0, \arg\max$, static $S_0$ $\implies$ `PURE_GREEDY_DECISION` (deterministic static classifier).

**Ergodicity & Bounded-Drift Remark:** For finite $S_t$, if $P_t$ is irreducible/aperiodic and $L_D$ is strictly positive and bounded away from zero on $\mathcal{N}_t(s_t)$ (guaranteed by temperature-calibrated softmax), the coupled kernel $\pi_t$ preserves irreducibility for any fixed context $c$ while concentrating stationary mass on high-likelihood states—producing controlled stochasticity within semantic guardrails.

---

## 5. Online Frontier Expansion & Transition Plasticity

1. **Frontier Expansion ($\mathcal{G}_{\text{expand}}$, `src/markov_jev/builders/expanders.py`):**
   Triggered whenever $\kappa_t < \tau_{\text{expand}}$. Synthesizes novel state(s) $s_{\text{new}}$ (via latent context-directed perturbation or semantic callback/SLM), verifies novelty $\min_{s \in S_t} \|\phi(s_{\text{new}}) - \phi(s)\|_2 \ge \delta_{\min}$, grafts $s_{\text{new}}$ into $W_{t+1}$ with exact incoming probability mass, and re-evaluates $D$ immediately.
2. **Dirichlet Plasticity ($\mathcal{U}$, `src/markov_jev/plasticity.py`):**
   $$W_{t+1}(s_t, \cdot) = (1 - \rho)\, W_t(s_t, \cdot) + \rho w_{\min} + \eta \bar{w}_t \mathbf{e}_{s_{t+1}}$$
   with multiplicative penalty $(1 - \zeta)$ on rejected proposals $s'_{\text{prop}} \neq s_{t+1}$, aligning future Markov proposals with JEV's learned preferences.

---

## 6. Suggested Paper Structure & Artifact Mapping

| Paper Section | Primary Evidence / Code Reference |
| :--- | :--- |
| **Sec. 2 — Architecture & Formalism** | This document + `src/markov_jev/{state_space,engine,plasticity}.py` |
| **Sec. 3 — Zero-Shot Extensible Local Decision Backends** | `src/markov_jev/decision/{neural,slm}.py` (RLCD calibration & single-pass SLM logits) |
| **Sec. 4 — Quantitative Ablation Benchmark** | `examples/benchmark_nonstationary.py` $\to$ `outputs/benchmark_results.png`, `outputs/benchmark_table.md` |
| **Sec. 5 — Qualitative Semantic Case Study** | `examples/case_study_adaptive_incident.py` $\to$ `outputs/case_study_graph.png`, `outputs/case_study_trace.md` |
