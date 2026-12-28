# Semantic Case Study Trace: Adaptive Incident Controller

- **Decision Model Backend:** `NeuralEnergyJevModel(RLCD-calibrated, device=cpu)`
- **Initial States |S_0|:** 5 -> **Final States |S_24|:** 7
- **Markov Proposals Accepted:** 13/24 | **JEV Overrides:** 11/24
- **Frontier Expansion Events:** [(16, ['edge_signature_scrub', 'crypto_token_challenge'])]

| Step | Phase | Current State | Markov Proposal (P_T) | JEV Accept Prob | Confidence | Outcome | Chosen Next State | |S_t| |
| :---: | :--- | :--- | :--- | :---: | :---: | :--- | :--- | :---: |
| 0 | I: Nominal | Passive Telemetry | Adaptive Rate-Limiting (0.29) | 0.90 | 0.98 | Accepted Markov | **Adaptive Rate-Limiting** | 5 |
| 1 | I: Nominal | Adaptive Rate-Limiting | Read-Only Degraded (0.22) | 0.09 | 0.98 | JEV Override | **Adaptive Rate-Limiting** | 5 |
| 2 | I: Nominal | Adaptive Rate-Limiting | Canary Rollback (0.14) | 0.05 | 0.98 | JEV Override | **Passive Telemetry** | 5 |
| 3 | I: Nominal | Passive Telemetry | Replica Failover (0.15) | 0.08 | 0.98 | JEV Override | **Adaptive Rate-Limiting** | 5 |
| 4 | I: Nominal | Adaptive Rate-Limiting | Read-Only Degraded (0.08) | 0.05 | 0.98 | JEV Override | **Passive Telemetry** | 5 |
| 5 | I: Nominal | Passive Telemetry | Adaptive Rate-Limiting (0.64) | 0.98 | 0.98 | Accepted Markov | **Adaptive Rate-Limiting** | 5 |
| 6 | I: Nominal | Adaptive Rate-Limiting | Passive Telemetry (0.60) | 0.99 | 0.99 | Accepted Markov | **Passive Telemetry** | 5 |
| 7 | I: Nominal | Passive Telemetry | Adaptive Rate-Limiting (0.73) | 0.98 | 0.98 | Accepted Markov | **Adaptive Rate-Limiting** | 5 |
| 8 | II: DB Contention | Adaptive Rate-Limiting | Passive Telemetry (0.70) | 0.02 | 0.96 | JEV Override | **Replica Failover** | 5 |
| 9 | II: DB Contention | Replica Failover | Read-Only Degraded (0.25) | 0.36 | 0.97 | JEV Override | **Replica Failover** | 5 |
| 10 | II: DB Contention | Replica Failover | Replica Failover (0.38) | 0.97 | 0.97 | Accepted Markov | **Replica Failover** | 5 |
| 11 | II: DB Contention | Replica Failover | Replica Failover (0.54) | 0.98 | 0.98 | Accepted Markov | **Replica Failover** | 5 |
| 12 | II: Canary Fault | Replica Failover | Replica Failover (0.66) | 0.12 | 0.97 | JEV Override | **Canary Rollback** | 5 |
| 13 | II: Canary Fault | Canary Rollback | Passive Telemetry (0.20) | 0.04 | 0.97 | JEV Override | **Canary Rollback** | 5 |
| 14 | II: Canary Fault | Canary Rollback | Read-Only Degraded (0.18) | 0.10 | 0.98 | JEV Override | **Canary Rollback** | 5 |
| 15 | II: Canary Fault | Canary Rollback | Canary Rollback (0.56) | 0.98 | 0.98 | Accepted Markov | **Canary Rollback** | 5 |
| 16 | III: Novel Cascade | Canary Rollback | Crypto Token Challenge (0.40) | 0.96 | 0.96 | **EXPANDED** (+2) & Accepted | **Crypto Token Challenge** | 7 |
| 17 | III: Novel Cascade | Crypto Token Challenge | Edge Signature Scrubbing (0.26) | 0.96 | 0.98 | Accepted Markov | **Edge Signature Scrubbing** | 7 |
| 18 | III: Novel Cascade | Edge Signature Scrubbing | Read-Only Degraded (0.14) | 0.01 | 0.97 | JEV Override | **Crypto Token Challenge** | 7 |
| 19 | III: Novel Cascade | Crypto Token Challenge | Crypto Token Challenge (0.11) | 0.98 | 0.98 | Accepted Markov | **Crypto Token Challenge** | 7 |
| 20 | III: Novel Cascade | Crypto Token Challenge | Edge Signature Scrubbing (0.34) | 0.96 | 0.98 | Accepted Markov | **Edge Signature Scrubbing** | 7 |
| 21 | III: Novel Cascade | Edge Signature Scrubbing | Adaptive Rate-Limiting (0.12) | 0.02 | 0.98 | JEV Override | **Crypto Token Challenge** | 7 |
| 22 | III: Novel Cascade | Crypto Token Challenge | Crypto Token Challenge (0.25) | 0.98 | 0.98 | Accepted Markov | **Crypto Token Challenge** | 7 |
| 23 | III: Novel Cascade | Crypto Token Challenge | Crypto Token Challenge (0.45) | 0.99 | 0.99 | Accepted Markov | **Crypto Token Challenge** | 7 |
