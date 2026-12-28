# Markov-JEV Non-Stationary Benchmark Ablation Results

- **Compute Backend:** `cpu` (`CPU`, PyTorch `2.16.0+cpu`)
- **Monte Carlo Seeds:** 20 | **Horizon:** 200 steps (Unseen Regime Shift at t = 100)
- **Shared JEV Calibration (RLCD Val Split):** Brier = `0.0692`, ECE = `0.0406`

| Method | Mean Reward | Phase 1 Reward | Phase 2 Reward | Visitation Entropy H(S) | Repeat Rate | Late Accept Rate | Final |S_t| |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Pure Markov (Static T0) | 0.135 ± 0.013 | 0.315 | -0.045 | 2.429 | 0.093 | 1.000 | 12.0 |
| Pure Greedy JEV (Static T0) | 0.012 ± 0.005 | 0.449 | -0.426 | 1.385 | 0.910 | 0.110 | 12.0 |
| Markov-JEV Coupled (Static T0) | 0.278 ± 0.007 | 0.696 | -0.141 | 2.337 | 0.331 | 0.000 | 12.0 |
| Markov-JEV + Frontier (Fixed P) | 0.594 ± 0.010 | 0.696 | 0.492 | 2.531 | 0.541 | 0.191 | 18.3 |
| Markov-JEV + Frontier + Plastic T | 0.597 ± 0.018 | 0.663 | 0.531 | 2.469 | 0.527 | 0.716 | 18.3 |
