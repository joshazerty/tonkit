# P2 Gillespie runs (2026-10-12)

Stochastic test of the T1 no-go theorem with the `tonkit` engine (`06_scripts/tonkit`), plus the second-order contrast.

**Rerun:** `python3 p2_gillespie_runs.py` (about 9 min on 2 cores; needs numpy, scipy, numba) then `python3 p2_gillespie_figure.py`.
**Files:** `outputs/p2_gillespie.txt` (full log) · `p2_gillespie_summary.csv` (one row per case: mean, SE, sd, CV, quantiles, exact/ODE/closed-form values, χ² and KS p-values, lifetimes) · `p2_gillespie_samples.npz` (all per-molecule N and lifetimes) · `figs/p2_gillespie_distributions.{pdf,png}` (working figure, candidate panels for Fig. 2 and SI S3).

## What was run

| Part | Model | Engine | Size |
|---|---|---|---|
| A1 | T1 network (R1 on C, K1 = 6; R2–R3 chain on B, K_B = 6) vs none; plus k_on(t) = 3(1 + sin t/3) | independent molecules, thinning for k_on(t) | 5×10⁵ molecules × 3 |
| A2 | explicit cycle A + S → B → A + P, first-order death from src, reservoir on att, K_R = 0, 10, 100, 1000, three (src, att) topologies; **slow** exchange (k_on = 1 s⁻¹, dwell in R = K_R s); all molecules start in A | independent molecules | 2×10⁵ molecules × 12 |
| B | same cycle, 2B → D2 (consumption convention, ρ = 30) + B → D, reservoir on B, K_R = 0–100; control with first-order death only | interacting agents (per-molecule N), Ω = n0/c0 | 10 runs × 2000 molecules × 8 |

## Results

**First order: the whole distribution of N is unchanged (T1).**
- A1: χ² goodness of fit against the exact law p = 0.07 / 0.66 / 0.79 (no reservoir / reservoirs / k_on(t)); KS against no reservoir p = 0.90 and 0.38. ⟨N⟩ = 22.02 ± 0.03, 22.00 ± 0.03, 21.97 ± 0.03 (exact 21.978). Dead-end split D1 0.560 in all three (exact 0.5604). Mean lifetime 33.24 → 198.80 (exact 33.19, 198.68).
- A2 (12 cases): every ⟨N⟩ within 2 SE of the exact 99.01; KS against K_R = 0 p = 0.07–0.92; quantiles q50/q90/q99 = 68–69/228–230/457–461 throughout. Lifetime stretches by exactly D (×10.9, ×99.8, ×993 for D = 10.9, 100, 991). Exact laws for different K_R agree to 4×10⁻¹⁷. The theorem holds with slow exchange (no pre-equilibrium needed).
- χ² p-values across the 18 first-order comparisons range 0.026–0.96, as expected under the null.

**Second order: the reservoir shifts the whole distribution and narrows it.**

| K_R | D | SSA ⟨N⟩ (± run SE) | ODE TON∞ | closed form | CV of N | q10 | q50 |
|---|---|---|---|---|---|---|---|
| 0 | 1.0 | 1127 ± 16 | 1145 | 1145 | 2.54 | 36 | 314 |
| 3 | 4.0 | 2798 ± 29 | 2841 | 2841 | 1.73 | 127 | 1095 |
| 10 | 10.9 | 4779 ± 65 | 4805 | 4805 | 1.40 | 286 | 2350 |
| 30 | 30.7 | 7031 ± 47 | 6976 | 6976 | 1.19 | 544 | 4165 |
| 100 | 100.0 | 8627 ± 58 | 8746 | 8746 | 1.07 | 811 | 5668 |

- SSA means agree with the ODE within −1.6 % to +0.8 % (|z| ≤ 2.1 against the run-to-run SE). The slight negative average (−0.8 %) is consistent with a finite-size effect at n0 = 2000; not resolved at this sample size.
- The first-order control on the same agent engine stays at ⟨N⟩ = 10 023 ± 90, 10 012 ± 77, 9882 ± 110 for K_R = 0, 10, 100 (exact 10 000; χ² p = 0.035, 0.42, 0.17).
- **New observation for the paper.** With second-order death the per-molecule N is far broader than geometric (CV 2.5 at D = 1: molecules that die early at high concentration make few turnovers). The reservoir raises the low quantiles most: q10 ×22 and q50 ×18 against a mean ×7.7 at D = 100, and the CV falls towards the geometric value 1. In words: a reservoir mainly rescues the molecules that would have died early. Worth a sentence in Results and a panel in Fig. 2.

## Notes
- The ODE and the fast-reservoir closed form coincide here (≤ 0.02 %) although exchange is slow on the turnover scale (k_on = 1 s⁻¹): what matters is that exchange is fast against deactivation.
- An equilibrium start (part of the catalyst loaded in R) changes the exact law of N by O(1/TON) when the deactivation source differs from the attachment state, because R returns to att, not to the start state. That is a start-state effect, not a breach of Theorem 1; A2 therefore starts every molecule in A.
