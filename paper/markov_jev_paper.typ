// Markov-JEV Scientific Preprint Manuscript (Typst Source)
// Compile from repository root via: .venv/Scripts/python.exe paper/build_pdf.py

#set document(
  title: "Markov-JEV: Extending Discriminative Decision Models into Dynamically Extensible Stochastic Processes",
  author: "Fabrizio Esposito",
  date: datetime(year: 2026, month: 12, day: 28),
)

#set page(
  paper: "a4",
  margin: (top: 1.85cm, bottom: 1.85cm, left: 1.95cm, right: 1.95cm),
  header: context {
    if counter(page).get().first() > 1 {
      set text(size: 8.1pt, fill: luma(95))
      grid(
        columns: (1fr, auto),
        [Markov–JEV: Dynamically Extensible Stochastic Decision Processes],
        [Esposito (2026)],
      )
      v(-5pt)
      line(length: 100%, stroke: 0.4pt + luma(195))
    }
  },
  footer: context {
    set text(size: 8.1pt, fill: luma(95))
    line(length: 100%, stroke: 0.4pt + luma(195))
    v(-5pt)
    grid(
      columns: (1fr, auto, 1fr),
      [Preprint · CC BY-NC 4.0],
      [#counter(page).display("1 / 1", both: true)],
      align(right)[DOI: 10.5281/zenodo.25728448],
    )
  },
)

#set text(font: "New Computer Modern", size: 9.6pt, lang: "en")
#set par(justify: true, leading: 0.55em)
#set heading(numbering: "1.1.")
#show heading.where(level: 1): it => {
  v(0.65em)
  set text(size: 11.5pt, weight: "bold", fill: rgb("#162231"))
  block(it)
  v(0.2em)
}
#show heading.where(level: 2): it => {
  v(0.45em)
  set text(size: 10.2pt, weight: "bold", fill: rgb("#1e3a5f"))
  block(it)
  v(0.12em)
}
#show table: set par(justify: false)
#show table: set text(size: 8.3pt)
#show figure.caption: it => {
  set text(size: 8.5pt, fill: luma(55))
  it
}
#set math.equation(numbering: "(1)")

#let callout(kind, title, body) = block(
  width: 100%,
  fill: rgb("#f6f8fb"),
  stroke: (left: 2.2pt + rgb("#2563eb"), rest: 0.5pt + rgb("#d8e1ec")),
  inset: (x: 9pt, y: 7pt),
  radius: 3pt,
  breakable: false,
)[
  #text(weight: "bold", fill: rgb("#1e3a8a"))[#kind (#title).] #body
]

// ==================== TITLE BLOCK ====================
#align(center)[
  #text(size: 16pt, weight: "bold", fill: rgb("#0f172a"))[
    Markov–JEV: Extending Discriminative Decision Models into Dynamically Extensible Stochastic Processes
  ]
  #v(0.55em)
  #text(size: 10.8pt, weight: "semibold")[Fabrizio Esposito]
  #v(0.15em)
  #text(size: 9.2pt, fill: luma(75))[
    Independent Researcher · #link("mailto:esposito.fabi@gmail.com")[`esposito.fabi@gmail.com`]
  ]
  #v(0.2em)
  #text(size: 8.5pt, fill: luma(85))[
    Preprint · December 28, 2026 ·
    DOI: #link("https://doi.org/10.5281/zenodo.25728448")[`10.5281/zenodo.25728448`] ·
    Code: #link("https://github.com/ginxy/markov-jev")[`github.com/ginxy/markov-jev`]
  ]
]

#v(0.45em)

// ==================== ABSTRACT ====================
#block(
  width: 100%,
  fill: rgb("#f8fafc"),
  stroke: 0.6pt + rgb("#cbd5e1"),
  inset: 10pt,
  radius: 4pt,
)[
  #align(center)[#text(weight: "bold", size: 9.8pt)[Abstract]]
  #v(0.2em)
  #set text(size: 9.0pt)
  Discriminative ("System-1") decision models map application state or context onto fast, calibrated probabilities over closed option sets without autoregressive text generation. Used in isolation, however, such models are stateless and structurally rigid: greedy selection under stationary or slowly varying contexts collapses into repetitive low-entropy trajectories, and fixed $N$-way output heads cannot represent or discover novel states when the environment shifts outside the initial option set. Conversely, pure Markov chains generate rich stochastic dynamics and temporal momentum but drift incoherently without semantic context. We introduce *Markov–JEV*, a content-agnostic mathematical framework and local-GPU software architecture that couples an evolving Markov state-transition space $cal(T)_t = (S_t, W_t, P_t, phi)$ with a pluggable calibrated decision kernel $D$ ("JEV" used _pars pro toto_ for any calibrated discriminative decision model). At each step, the Markov kernel proposes a stochastic transition and local neighborhood; the decision kernel outputs calibrated proposal acceptance, candidate preference likelihoods, and a sufficiency confidence score $kappa_t$. When $kappa_t$ drops below threshold $tau$, an online frontier expander synthesizes novel state(s) into $S_(t+1)$ that are evaluated zero-shot via rotation-invariant relational transition features or single-pass non-autoregressive local language-model logits, while optional Dirichlet plasticity updates $P_(t+1)$ from accept/override feedback. Across 20 Monte Carlo seeds on a 16-dimensional non-stationary regime-shift benchmark, coupling a stateless RLCD-calibrated neural decision model (validation Brier $= 0.0692$, ECE $= 0.0406$) with a Markov process increases Phase-1 reward by $+55\%$ ($0.449 -> 0.696$) and state visitation entropy by $+69\%$ ($1.385 -> 2.337$) over deterministic greedy selection. Under unseen orthogonal regime shifts, dynamic frontier expansion and Dirichlet plasticity recover Phase-2 utility from $-0.141$ to $+0.531$ while increasing late-phase Markov proposal acceptance from $0.191$ to $0.716$. We further demonstrate a semantic operational incident controller and release an interactive visual studio (`Markov-JEV Studio`) for step-by-step inspection of the underlying dataflow.
]

#v(0.35em)

// ==================== 1. INTRODUCTION ====================
= Introduction

Modern AI engineering increasingly separates open-ended deliberative generation ("System-2" autoregressive reasoning) from rapid, programmatic classification, routing, and gating ("System-1" discriminative decision models) [5]. Dedicated decision models—exemplified by calibrated System-1 classifiers such as Jev and local single-pass logit or energy networks—ingest unstructured or structured context $c_t$ alongside a closed set of typed options and return calibrated probability distributions in milliseconds with zero parsing errors. Throughout this work, we use the term *JEV* _pars pro toto_ to denote any calibrated discriminative decision model capable of evaluating structured transition queries on local GPU or CPU hardware.

Despite their speed and reliability, standalone discriminative decision models exhibit two fundamental limitations when deployed inside ongoing autonomous control loops:

1. *Deterministic Collapse and Staleness:* Because a stateless decision model maps a context $c_t$ deterministically to a score distribution $L_D (dot | c_t)$, greedy selection $s_(t+1) = op("arg max")_(s') L_D (s' | c_t)$ repeatedly locks onto a single maximizing option whenever the context remains locally stationary. In realistic control, exploration, negotiation, or adaptive defense regimes—where repeating identical actions incurs staleness, predictability, or diminishing returns—pure greedy selection produces brittle, low-entropy behavior.
2. *Closed-World Rigidity:* Standard $N$-way classifiers embed the cardinality $|S_0| = N$ directly into their final linear projection. When a non-stationary environment enters a novel regime absent from $S_0$, the decision model is forced to pick the least-bad stale state rather than recognizing insufficiency and extending its reachable state space.

A classical Markov chain $(S, P)$ exhibits the exact complementary strengths and weaknesses: it defines a stochastic process with temporal momentum, ergodic exploration, and tunable transition priors $P (s' | s)$, yet remains semantically blind to live context $c_t$ and quickly drifts into invalid or harmful states if left unguided.

In this paper, we ask: *Can we turn a stateless discriminative decision model into a context-steered, dynamically extensible stochastic process by coupling it with an evolving Markov state-transition space $cal(T)_t$?*

Our core mechanism is conceptually related to Metropolis–Hastings proposal-acceptance sampling [6, 4]: the Markov chain over $cal(T)_t$ continuously produces a varying stochastic field of candidate states and baseline transition probabilities, while the decision model inspects each proposed transition and reachable neighborhood, deciding whether to *accept* the Markov proposal or *override* it with an alternative from $cal(T)_t$. Because the state space $cal(T)$ is typically undefined at initialization, the framework treats the *construction* of $cal(T)_0$ and the *online frontier expansion* $S_t subset.eq S_(t+1)$ as first-class primitives.

It is instructive to contrast this design with implicit recurrent decision kernels such as fixed-point in-kernel recurrent gates (e.g., compact neural policies carrying an opaque fixed-width hidden state vector $h_t in RR^m$ alongside an uncertainty head). Whereas implicit recurrence compresses temporal history inside a fixed-dimensional latent register, *Markov–JEV* externalizes temporal state dynamics into an *explicit, human-inspectable, dynamically growing transition graph* $cal(T)_t$ whose transition matrix $P_t$ can be audited, visualized, constrained, and adapted online.

*Contributions.* This work makes four contributions:
- *Formal Framework:* A content-agnostic mathematical formulation of coupled Markov–JEV stochastic transition kernels (`PROPOSAL_GATE` and log-space `POSTERIOR_FUSION`) with exact ablation continuity linking pure Markov chains and deterministic greedy classifiers (Section 2).
- *Zero-Shot Extensible Local-GPU Backends:* Two pluggable local decision architectures—a rotation-invariant relational PyTorch energy/gate network trained via proper-scoring calibration (RLCD), and single-pass non-autoregressive local SLM logit evaluators supporting both PyTorch/Transformers and local Vulkan/ROCm `llama.cpp` servers—that score newly added states without architectural changes or retraining (Section 3).
- *Empirical Verification:* A 20-seed quantitative non-stationary regime-shift benchmark (Section 4) and a qualitative semantic incident-response case study (Section 5) demonstrating substantial gains in utility, stochastic diversity, unseen-regime recovery, and online Markov alignment.
- *Open-Source Reproducible Artifact & Visual Studio:* A tested Python library (`markov-jev`) and zero-dependency interactive web dashboard (`Markov-JEV Studio`) visualizing live Markov proposals, JEV gates, per-candidate prior/likelihood/posterior bars, frontier expansion, and transition-matrix plasticity.

// ==================== 2. MATHEMATICAL FORMALISM ====================
= Mathematical Formalism

We design *Markov–JEV* to be strictly content-agnostic: domain-specific semantics reside solely in state payloads and representation maps, while all probabilistic dynamics operate over four formal objects.

#callout("Definition 1", "Evolving State-Transition Space")[
  At discrete time $t in NN_0$, the state-transition space is the quadruple
  $ cal(T)_t = (S_t, W_t, P_t, phi), $
  where $S_t = {s_1, dots, s_(N_t)}$ is a finite, dynamically extensible set of states ($S_t subset.eq S_(t+1)$), $phi: S_t -> RR^d$ maps every state (seed, induced, or expanded) to a $d$-dimensional embedding, $W_t in RR_(>= 0)^(N_t times N_t)$ is a non-negative transition weight matrix with strictly positive row sums, and $P_t$ is the induced row-stochastic Markov kernel:
  $ P_t (s_j | s_i) = (W_t)_(i,j) / (sum_(k=1)^(N_t) (W_t)_(i,k)). $
]

== Bootstrapping an Initially Undefined Space $cal(T)_0$

Because a well-defined Markov space $cal(T)_0$ rarely exists beforehand, `markov-jev` provides three domain-agnostic constructors:
1. *Embedding-Kernel Induction (`EmbeddingKernelBuilder`):* Given seed embeddings ${phi(s_i)}_(i=1)^(N_0)$, initializes off-diagonal affinities via a radial basis kernel $K_(i j) = exp(-norm(phi(s_i) - phi(s_j))_2^2 / (2 sigma^2))$, optionally sparsified to top-$k$ neighbors, blended with self-loop inertia $gamma in [0, 1)$, and scaled by prior concentration $kappa_0 > 0$.
2. *Empirical Trace Induction (`EmpiricalTraceBuilder`):* Estimates $W_0 (s, s') = alpha_0 + N_("obs") (s -> s')$ from historical state sequences with Dirichlet smoothing $alpha_0 > 0$.
3. *Procedural Factor Graphs (`ProceduralFactorBuilder`):* Generates $S_0$ from Cartesian combinations of structured factor axes, wiring local neighbor transitions within Hamming distance $r >= 1$.

== Calibrated Decision Kernel $D$

At step $t$, from current state $s_t in S_t$, the Markov process extracts the active reachable neighborhood $cal(N)_t (s_t) = {s' in S_t : P_t (s' | s_t) > epsilon}$ (optionally restricted to top-$k$ probabilities), forms the locally normalized proposal vector $p_t (s') = (P_t (s' | s_t)) / (sum_(tilde(s) in cal(N)_t) P_t (tilde(s) | s_t))$, and samples a stochastic candidate transition $s'_("prop") tilde p_t (dot)$.

#callout("Definition 2", "Pluggable JEV Decision Kernel")[
  Given query $q_t = (s_t, s'_("prop"), cal(N)_t (s_t), p_t, c_t)$ under live context $c_t in cal(C)$, a decision model $D$ returns
  $ D (q_t) = (alpha_t, L_D (dot | s_t, c_t), U_D (dot), kappa_t), $
  where $alpha_t in [0, 1]$ is the calibrated acceptance probability (`noul` primitive) for $s_t -> s'_("prop")$, $L_D (dot | s_t, c_t) in Delta^(|cal(N)_t| - 1)$ is the calibrated preference likelihood (`choice` primitive), $U_D in RR^(|cal(N)_t|)$ are raw utilities / negative energies (`score` primitive), and $kappa_t in [0, 1]$ is the *sufficiency confidence* estimating whether at least one candidate in $cal(N)_t (s_t)$ adequately fits $c_t$.
]

== Coupled Stochastic Transition Kernels

We define the log-space *Prior–Likelihood Tilted Posterior* over $cal(N)_t (s_t)$ with coupling exponents $beta >= 0$ (Markov momentum) and $lambda >= 0$ (JEV control):
$ pi_t (s' | s_t, c_t) = op("softmax")_(s' in cal(N)_t) (beta log max(p_t (s'), epsilon) + lambda log max(L_D (s' | s_t, c_t), epsilon)). $

Computing in log-space eliminates $0^0$ and numerical underflow at boundary regimes. The engine supports two coupled stochastic transition modes:
- *Proposal-Gate Kernel (`PROPOSAL_GATE` — Semantic Metropolis–Hastings):* Draw $u tilde op("Uniform")(0, 1)$. If $u < alpha_t$, *accept* the Markov proposal ($s_(t+1) = s'_("prop")$). Otherwise, *override* by sampling $s_(t+1)$ from the normalized complement of $pi_t (dot | s_t, c_t)$ over $cal(N)_t (s_t) backslash {s'_("prop")}$.
- *Posterior-Fusion Kernel (`POSTERIOR_FUSION`):* Sample directly $s_(t+1) tilde pi_t (dot | s_t, c_t)$.

#callout("Proposition 1", "Ablation Continuity")[
  The coupled Markov–JEV kernel continuously interpolates between its two degenerate baselines: setting $lambda = 0$ (with unconditional acceptance $alpha_t equiv 1$) recovers the context-blind *Pure Markov* chain $P_t (dot | s_t)$, whereas setting $beta = 0$, static $S_0$, and replacing sampling with $op("arg max")$ recovers the stateless *Pure Greedy Decision Model* $s_(t+1) = op("arg max")_(s') L_D (s' | s_t, c_t)$.
]

#callout("Proposition 2", "Support Preservation and Controlled Ergodicity")[
  For any finite $S_t$ and fixed context $c$, if $P_t$ is irreducible and aperiodic on $S_t$ and the decision likelihood $L_D (s' | s, c)$ is produced by a finite-temperature softmax (hence strictly positive and bounded away from zero on $cal(N)_t (s)$), then the tilted Markov kernel $pi_t (s' | s, c)$ has identical transition support to $P_t$, preserves irreducibility and aperiodicity, and admits a unique stationary distribution concentrated on high-likelihood states without collapsing into absorbing deterministic cycles.
]

== Dynamic Frontier Expansion and Transition Plasticity

*Online Frontier Expansion ($cal(G)_("expand")$).* Whenever sufficiency confidence falls below threshold ($kappa_t < tau$), the existing state set $S_t$ is deemed inadequate for $c_t$. A content-agnostic `FrontierExpander` synthesizes one or more novel candidate states $s_("new")$ (via context-directed latent perturbation in $RR^d$ or a semantic generator callback), enforces a minimum novelty distance $min_(s in S_t) norm(phi(s_("new")) - phi(s))_2 >= delta_("min")$ to prevent duplicate nodes, and grafts $s_("new")$ into $W_(t+1) in RR^((N_t+1) times (N_t+1))$. To ensure newly minted states receive a scale-invariant incoming proposal probability mass $gamma_("in") in (0, 1)$ from $s_t$, we assign exact weight
$ (W_(t+1))_(s_t, s_("new")) = gamma_("in") / (1 - gamma_("in")) sum_(j=1)^(N_t) (W_t)_(s_t, s_j), $
initialize outgoing transitions via RBF similarity in embedding space, re-normalize $P_(t+1)$, and immediately re-evaluate $D$ over the expanded neighborhood.

*Dirichlet Transition Plasticity ($cal(U)$).* Optionally, every decision step adapts the source row of $W_t$ using a forgetting factor $rho in [0, 1)$, learning rate $eta in [0, 1]$, and rejection penalty $zeta in [0, 1)$:
$ W_(t+1) (s_t, dot) = (1 - rho) W_t (s_t, dot) + rho w_("min") + eta overline(w)_t bold(e)_(s_(t+1)), $
followed by scaling $(W_(t+1))_(s_t, s'_("prop")) <- max(w_("min"), (1 - zeta)(W_(t+1))_(s_t, s'_("prop")))$ whenever $s'_("prop")$ is rejected ($s'_("prop") != s_(t+1)$), where $overline(w)_t = sum_j W_t (s_t, s_j)$. Over repeated steps, rejected bad proposals decay while accepted and overridden paths gain proposal mass, teaching the Markov chain from JEV's judgments.

// ==================== 3. LOCAL-GPU DECISION ARCHITECTURES ====================
= Zero-Shot Extensible Local-GPU Decision Architectures

A central engineering requirement of *Markov–JEV* is that adding state $N_t + 1$ at runtime must require *zero changes* to the decision model's parameter shapes or weights. Figure 1 summarizes the end-to-end architecture across both local-GPU backends.

#figure(
  image("/outputs/architecture_pipeline.png", width: 98%),
  caption: [End-to-end *Markov–JEV* architecture. An initially undefined state space is bootstrapped into $cal(T)_0$; at each step $t$, stochastic Markov proposals are evaluated by a pluggable local-GPU decision kernel $D$ under context $c_t$, triggering zero-shot frontier expansion $cal(G)_("expand")$ when $kappa_t < tau$ and optional Dirichlet plasticity $cal(U)$ on $W_(t+1) -> P_(t+1)$.],
) <fig-arch>

== Rotation-Invariant Relational Neural Energy Model (`NeuralEnergyJevModel`)

Instead of a fixed $N$-class output head, `NeuralEnergyJevModel` applies a shared residual LayerNorm+SiLU network $f_theta: RR^(10) -> RR^2$ in parallel across every candidate $s'_i in cal(N)_t (s_t)$ using ten *rotation-invariant relational features*:
$ x_i = [cos(phi(s'_i), psi(c_t)), norm(phi(s'_i) - psi(c_t))_2, chevron.l phi(s'_i), psi(c_t) chevron.r, cos(phi(s_t), psi(c_t)), Delta_("align"), \ norm(phi(s'_i) - phi(s_t))_2, cos(phi(s'_i), phi(s_t)), log P_t (s'_i | s_t), P_t (s'_i | s_t), bb(I)[s'_i = s_t]], $
where $Delta_("align") = cos(phi(s'_i), psi(c_t)) - cos(phi(s_t), psi(c_t))$. Because $x_i$ depends solely on relative alignment geometry and Markov transition priors, $f_theta$ is invariant to orthogonal rotations of $RR^d$: even if trained exclusively on an initial subspace spanned by seed regimes $S_0$, it (i) outputs genuinely low sufficiency confidence $kappa_t = max_i sigma(g_(theta,i) / T_g)$ when $c_t$ enters an unseen orthogonal subspace, and (ii) immediately assigns high utility and acceptance probability to newly minted frontier states $s_("new")$ in that subspace zero-shot.

*Proper-Scoring Calibration (RLCD).* Following proper scoring rule theory [1, 2] and neural temperature calibration [3], `fit_rlcd` minimizes a combined choice cross-entropy, gate binary cross-entropy, and Brier calibration objective:
$ cal(L)_("RLCD") (theta) = cal(L)_("CE") (op("softmax")(u_theta / T_c), y^*) + alpha_("bce") cal(L)_("BCE") (sigma(g_theta / T_g), y_("acc")) + alpha_("brier") / K sum_(i=1)^K (sigma(g_(theta,i) / T_g) - y_("acc",i))^2, $
followed by post-hoc optimization of positive temperatures $(T_c, T_g)$ on a held-out validation split.

== Single-Pass Non-Autoregressive Local SLM Logits

For rich natural-language states, `TransformersLogitJevModel` and `LocalServerLogitJevModel` format $(s_t, cal(N)_t (s_t), p_t, c_t)$ into a structured choice prompt assigning single-letter tokens $A, B, dots, K$ to candidate transitions plus a reserved frontier token $Z$ (`NONE_SUITABLE / EXPAND_STATE_SPACE`). A *single non-autoregressive forward pass* (`max_tokens=1`) extracts exact next-token logits $(z_A, dots, z_K, z_Z)$, setting $kappa_t = 1 - P (Z)$ and computing candidate probabilities via temperature-scaled softmax with zero prose drift or JSON parsing failures. `LocalServerLogitJevModel` supports both OpenAI `/v1/completions` and native `llama.cpp` `/completion` (`n_probs`), enabling direct connection to local Vulkan/ROCm GPU servers (e.g., running 35B–74B quantized models on an AMD Radeon AI PRO R9700).

// ==================== 4. QUANTITATIVE EXPERIMENTS ====================
= Quantitative Evaluation: Non-Stationary Regime Shift & Hidden Frontier Discovery

To test whether *Markov–JEV* delivers both controlled stochasticity and zero-shot extensibility, we construct a domain-agnostic benchmark on the unit hypersphere in $RR^(16)$ (`examples/benchmark_nonstationary.py`).

*Experimental Setup.* We generate $K = 6$ mutually orthonormal regime centroids $mu_0, dots, mu_5 in RR^(16)$. The initial state space $S_0$ ($|S_0| = 12$) contains 4 distinct perturbed micro-states around each of the first three regimes ${0, 1, 2}$ only, built via `EmbeddingKernelBuilder` ($sigma = 0.85$, $gamma = 0.10$, $kappa_0 = 10$). A single shared stateless `NeuralEnergyJevModel` is trained via `fit_rlcd` *exclusively* on contexts and candidates drawn from regimes ${0, 1, 2}$ prior to $t = 0$, achieving strong validation calibration (*Brier $= 0.0692$*, *ECE $= 0.0406$*).

Each rollout runs for $T = 200$ steps across *20 Monte Carlo seeds*. During *Phase 1* ($t in [0, 100)$), context $c_t$ switches every 20 steps across known regimes ${0, 1, 2}$ with low continuous drift ($sigma_c = 0.012$). At $t = 100$ (*Phase 2*), the environment shifts permanently into *unseen orthogonal regimes* ${3, 4, 5}$ absent from $S_0$. At every step, environment reward combines context alignment with a staleness penalty capturing real-world diminishing returns under deterministic lock-in:
$ R (s_(t+1), c_t, h_t) = chevron.l phi(s_(t+1)), psi(c_t) chevron.r - 0.35 dot bb(I)[s_(t+1) = s_t] - 0.15 dot "freq"_4 (s_(t+1); h_t), $
where $"freq"_4$ is the visitation fraction of $s_(t+1)$ over the preceding 4 steps. We evaluate five configurations sharing the exact same trained neural JEV model and seed state space $cal(T)_0$.

#figure(
  table(
    columns: (2.2fr, 1.35fr, 0.8fr, 0.8fr, 0.95fr, 0.8fr, 0.85fr, 0.85fr),
    inset: 4.5pt,
    align: (left, center, center, center, center, center, center, center),
    stroke: (x: none, y: 0.45pt + luma(180)),
    fill: (_, row) => if row == 0 { rgb("#eef2f7") } else if row == 5 { rgb("#ecfdf5") } else { none },
    [*Method*], [*Mean Reward*], [*Phase 1*], [*Phase 2*], [*Entropy $H(S)$*], [*Repeat*], [*Late Acc.*], [*Final $|S_t|$*],
    [Pure Markov (Static $cal(T)_0$)], [$0.135 plus.minus 0.013$], [$0.315$], [$-0.045$], [$2.429$], [$0.093$], [$1.000$], [$12.0$],
    [Pure Greedy JEV (Static $cal(T)_0$)], [$0.012 plus.minus 0.005$], [$0.449$], [$-0.426$], [$1.385$], [$0.910$], [$0.110$], [$12.0$],
    [Markov–JEV Coupled (Static $cal(T)_0$)], [$0.278 plus.minus 0.007$], [*$0.696$*], [$-0.141$], [$2.337$], [$0.331$], [$0.000$], [$12.0$],
    [Markov–JEV + Frontier (Fixed $P$)], [$0.594 plus.minus 0.010$], [*$0.696$*], [$0.492$], [*$2.531$*], [$0.541$], [$0.191$], [$18.3$],
    [*Markov–JEV + Frontier + Plastic $cal(T)$*], [*$0.597 plus.minus 0.018$*], [$0.663$], [*$0.531$*], [$2.469$], [$0.527$], [*$0.716$*], [*$18.3$*],
  ),
  caption: [Quantitative ablation results across 20 Monte Carlo seeds ($T = 200$, unseen regime shift at $t = 100$, mean $plus.minus$ 95% CI). All JEV-based methods share the identical frozen RLCD-calibrated neural decision model (validation Brier $= 0.0692$, ECE $= 0.0406$).],
) <tab-bench>

#figure(
  image("/outputs/benchmark_results.png", width: 97%),
  caption: [20-seed quantitative ablation benchmark. *(A)* Rolling context-aligned reward with 95% CI ribbons; static methods collapse at $t = 100$ while dynamic frontier methods recover. *(B)* Autonomous state-space cardinality growth $|S_t|$ stepping up cleanly as unseen regimes 3, 4, and 5 are encountered. *(C)* Utility vs. state visitation entropy Pareto frontier. *(D)* Rolling Markov proposal acceptance rate demonstrating $3.75 times$ higher late-phase proposal alignment under Dirichlet plasticity ($0.716$ vs. $0.191$).],
) <fig-bench>

*Key Empirical Findings (Table 1 and Figure 2):*
1. *Breaking Deterministic Rigidity (Phase 1):* Using the exact same stateless neural decision model, `Pure Greedy JEV` locks onto a single maximizing variant per regime ($91.0\%$ repeat rate, low visitation entropy $H(S) = 1.385$, Phase-1 reward $0.449$). Coupling it with the Markov chain (`Markov-JEV Static`) cuts repetition to $33.1\%$, increases visitation entropy by $+69\%$ to $2.337$, and lifts Phase-1 reward by $+55\%$ to $0.696$—while decisively outperforming context-blind `Pure Markov` ($0.315$).
2. *Zero-Shot Frontier Discovery (Phase 2):* At $t = 100$, all static-$cal(T)_0$ methods drop into negative reward because $S_0$ has zero support in regimes ${3, 4, 5}$. Without knowing the shift time, `NeuralEnergyJevModel` detects low sufficiency confidence ($kappa_t < 0.45$) and triggers `LatentPerturbationExpander`, growing $|S_t|$ cleanly from $12.0$ to $18.3$ (Figure 2B) and recovering Phase-2 reward from $-0.141$ to $+0.492$ (fixed $P$) and $+0.531$ (plastic $cal(T)$).
3. *Bidirectional Adaptation via Dirichlet Plasticity:* With a fixed transition matrix, Markov proposals after $t = 100$ frequently point back toward old Phase-1 states (late acceptance rate $0.191$). Enabling Dirichlet plasticity (`Markov-JEV Full`) continuously reinforces JEV-approved transitions and decays rejected ones, lifting late-phase Markov proposal acceptance $3.75 times$ to $0.716$ (Figure 2D) and achieving the highest overall mean reward ($0.597$).

// ==================== 5. QUALITATIVE CASE STUDY & GUI ====================
= Semantic Case Study and Interactive Visual Inspection

To illustrate *Markov–JEV* in an interpretable domain, we model an autonomous distributed-systems incident controller (`examples/case_study_adaptive_incident.py`) over a 24-step operational timeline. The initial state space $cal(T)_0$ contains $|S_0| = 5$ standard operational regimes: *Passive Telemetry*, *Adaptive Rate-Limiting*, *Replica Failover*, *Canary Rollback*, and *Read-Only Degraded*, encoded across six semantic capability dimensions where the sixth dimension (*edge cryptographic defense*) is completely unrepresented in $S_0$.

#figure(
  image("/outputs/case_study_graph.png", width: 97%),
  caption: [Semantic state-space evolution from initial seed graph $cal(T)_0$ ($|S_0| = 5$, left) to evolved graph $cal(T)_(24)$ ($|S_(24)| = 7$, right). Edge thickness encodes live Markov transition probability $P_t (s' | s)$. At $t = 16$, an unseen coordinated threat cascade triggers semantic frontier expansion, minting *Crypto Token Challenge* and *Edge Signature Scrubbing* (green) and rewiring $P_t$ via Dirichlet plasticity.],
) <fig-case>

#figure(
  table(
    columns: (0.45fr, 1.35fr, 1.35fr, 1.85fr, 0.95fr, 1.25fr, 1.55fr),
    inset: 4.2pt,
    align: (center, left, left, left, center, left, left),
    stroke: (x: none, y: 0.45pt + luma(180)),
    fill: (_, row) => if row == 0 { rgb("#eef2f7") } else if row == 4 { rgb("#ecfdf5") } else { none },
    [*$t$*], [*Phase*], [*Current $s_t$*], [*Markov Proposal ($P_t$)*], [*$alpha_t$ / $kappa_t$*], [*Outcome*], [*Chosen $s_(t+1)$*],
    [0], [I: Nominal], [Passive Telemetry], [Adaptive Rate-Limiting ($0.29$)], [$0.90$ / $0.98$], [Accepted Markov], [Adaptive Rate-Limiting],
    [8], [II: DB Contention], [Adaptive Rate-Limiting], [Passive Telemetry ($0.70$)], [$0.02$ / $0.96$], [JEV Override], [*Replica Failover*],
    [12], [II: Canary Fault], [Replica Failover], [Replica Failover ($0.66$)], [$0.12$ / $0.97$], [JEV Override], [*Canary Rollback*],
    [16], [III: Novel Cascade], [Canary Rollback], [Crypto Token Challenge ($0.40$)], [$0.96$ / $0.96$], [*EXPANDED (+2)*], [*Crypto Token Challenge*],
    [17], [III: Novel Cascade], [Crypto Token Challenge], [Edge Signature Scrubbing ($0.26$)], [$0.96$ / $0.98$], [Accepted Markov], [*Edge Signature Scrubbing*],
    [21], [III: Novel Cascade], [Edge Signature Scrubbing], [Adaptive Rate-Limiting ($0.12$)], [$0.02$ / $0.98$], [JEV Override], [*Crypto Token Challenge*],
  ),
  caption: [Selected transitions from the 24-step adaptive incident trace (`outputs/case_study_trace.md`). Across the full run, 13 Markov proposals were accepted, 11 misaligned proposals were overridden by JEV, and 2 novel defensive states were minted automatically at $t = 16$.],
) <tab-trace>

As shown in Figure 3 and Table 2, during Phase I (nominal traffic), the controller accepts varied exploratory Markov transitions between *Passive Telemetry* and *Adaptive Rate-Limiting* while JEV blocks drastic shifts into *Read-Only Degraded*. When database contention ($t = 8$) and a faulty canary release ($t = 12$) strike, JEV immediately overrides high-probability complacent Markov proposals ($P_t = 0.70$ and $0.66$, $alpha_t = 0.02$ and $0.12$). Finally, at $t = 16$, an unseen coordinated cache-poisoning and credential-stuffing cascade drives sufficiency confidence below $tau = 0.48$, causing `SemanticCallbackExpander` to mint *Edge Signature Scrubbing* and *Crypto Token Challenge* into $cal(T)_(16)$, after which JEV immediately steers the system into alternating between both newly discovered defenses.

*Interactive Inspection (`Markov-JEV Studio`).* To make the mechanics transparent for practitioners and reviewers, `markov-jev` ships a zero-dependency local web studio (`uv run markov-jev-gui`). Figure 4 shows a live capture in Paper Mode at step $t = 18$, displaying the 5-stage causal pipeline strip, interactive SVG graph $cal(T)_t$, per-candidate Prior vs. JEV Likelihood vs. Fused Posterior bars, live transition-matrix heatmap, and rolling reward/confidence telemetry.

#figure(
  image("/outputs/studio_gui_screenshot.png", width: 76%),
  caption: [Live capture of `Markov-JEV Studio` (Paper Mode, step $t = 18$ of the adaptive incident scenario) showing the 5-stage causal pipeline, dynamically expanded 7-node transition graph $cal(T)_(18)$, per-candidate Prior ($P_t$) vs. JEV Likelihood ($L_D$) vs. Posterior ($pi_t$) breakdown, live transition heatmap, and rolling telemetry.],
) <fig-gui>

// ==================== 6. DISCUSSION & CONCLUSION ====================
= Discussion, Limitations, and Conclusion

*Markov–JEV* demonstrates that stateless discriminative decision models and Markov transition processes are natural mathematical duals. Rather than forcing a generative LLM into every step of an agent loop—or accepting the rigidity of a static closed-set classifier—coupling a dynamically extensible Markov graph $cal(T)_t$ with a calibrated local-GPU decision kernel yields controllable stochasticity, online novelty discovery, and bidirectional transition learning at millisecond latency.

*Limitations and Future Work.* Three directions merit further study: (1) *State-Space Consolidation and Pruning:* Over very long horizons in continuously drifting domains, unbounded frontier expansion could grow $|S_t|$ indefinitely; periodic merging of redundant low-visitation states and sparse CSR transition storage will keep memory and neighborhood evaluation $O(k)$ bounded. (2) *Multi-Step Lookahead:* Extending single-step proposal evaluation to short Markov rollouts (connecting to Markov Decision Processes [7, 8]) would enable JEV kernels to evaluate trajectory-level risk. (3) *Hardware-Native Kernels:* Pairing `markov-jev`'s explicit graph expansion with ultra-low-latency local Vulkan/ROCm SLM servers and quantized decision heads opens real-time deployment across autonomous infrastructure, robotics, and adaptive software agents.

*Reproducibility and Licensing.* All source code, 17 automated verification tests, benchmark scripts, interactive GUI, and raw JSON outputs are publicly archived at #link("https://github.com/ginxy/markov-jev")[`https://github.com/ginxy/markov-jev`] (DOI: `10.5281/zenodo.25728448`). This manuscript is licensed under *Creative Commons Attribution-NonCommercial 4.0 International (CC BY-NC 4.0)*; the accompanying software is licensed under the *PolyForm Noncommercial License 1.0.0*. Commercial or business use requires explicit prior written permission from the author (`esposito.fabi@gmail.com`).

// ==================== REFERENCES ====================
#heading(numbering: none)[References]
#set text(size: 8.2pt)
#set par(hanging-indent: 1.3em, leading: 0.44em, spacing: 0.42em)

[1] G. W. Brier. Verification of forecasts expressed in terms of probability. _Monthly Weather Review_, 78(1):1–3, 1950.

[2] T. Gneiting and A. E. Raftery. Strictly proper scoring rules, prediction, and estimation. _Journal of the American Statistical Association_, 102(477):359–378, 2007.

[3] C. Guo, G. Pleiss, Y. Sun, and K. Q. Weinberger. On calibration of modern neural networks. In _Proceedings of the 34th International Conference on Machine Learning (ICML)_, pages 1321–1330, 2017.

[4] W. K. Hastings. Monte Carlo sampling methods using Markov chains and their applications. _Biometrika_, 57(1):97–109, 1970.

[5] D. Kahneman. _Thinking, Fast and Slow_. Farrar, Straus and Giroux, New York, 2011.

[6] N. Metropolis, A. W. Rosenbluth, M. N. Rosenbluth, A. H. Teller, and E. Teller. Equation of state calculations by fast computing machines. _The Journal of Chemical Physics_, 21(6):1087–1092, 1953.

[7] M. L. Puterman. _Markov Decision Processes: Discrete Stochastic Dynamic Programming_. John Wiley & Sons, 1994.

[8] R. S. Sutton and A. G. Barto. _Reinforcement Learning: An Introduction_ (2nd ed.). MIT Press, 2018.
