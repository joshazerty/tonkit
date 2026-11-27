# P1 theory scripts (T1–T8), 2026-10-12

Proofs and closed forms for the work-plan tasks T1–T8, each checked against stiff ODE integration of the full mechanistic model (plus exact jump-chain distributions and Gillespie runs for T1) and, where possible, symbolically. Write-up: `05_reports/drafts/2026-10-12_SI_S1-S2_theory_draft.pdf` (LaTeX source alongside). Verification table for gate G1: `03_calculations/04_validation/2026-10-12_G1_closed_forms_vs_ODE.md`.

**Rerun everything:** `./run_p1_checks.sh` (about 1 min; needs numpy, scipy, sympy, mpmath, matplotlib). Outputs go to `outputs/*.txt`, figures to `figs/` and to `05_reports/drafts/si_p1_figs/`.

Conventions follow `00_planning/notation.md`: d[X]/dt = −k_d2 [X]² (consumption convention); cross-deactivation X + R → 2D has event rate k_x [X][R]; depth D = 1 + K_R θ_a.

| Script | Task | What it checks | Worst deviation |
|---|---|---|---|
| `p1lib.py` | — | ODE wrapper and closed forms (TON∞ mixed order with decaying reservoir and cross-deactivation; TON(T); x*; slow-release Bessel form; constant feed; dosing bound) | — |
| `t1_nogo_gillespie.py` | T1 | exact P(N=n) with/without pendant reservoirs; Gillespie (2×10⁵ molecules), incl. time-dependent k_on(t); lifetime corollary | 7×10⁻¹⁸ (exact); χ² p = 0.95 |
| `t2_time_dependent_branching.py` | T2 | closed batch (37 reservoir variants × 3 loadings, product inhibition); external clocks: Ψ(z) and poison D^−1/2 | 3.2×10⁻³ (= c0/S0); 2×10⁻³ |
| `t3_order_rule.py` | T3 | reservoir–dilution correspondence; mixed order (45 points); decaying reservoir and its optimum; cross-deactivation threshold; dimeric reservoir; bimetallic turnover | 2.0×10⁻⁴ |
| `t4_optimum_depth.py` | T4 | D* = 0.50498 √(k_d2 c0 T), TON* = 0.8047 k_P √(T/(k_d2 c0)); mixed-order optimum; slow release (Bessel); constant feed; bound; finite-exchange map | 6.8×10⁻⁶ |
| `t5_strategy_map.py` | T5 | Pareto (TON per metal vs product per batch), time to target, regime map in (β, γ) → `t5_pareto.csv`, `t5_regime_map.npz` | (uses closed forms checked in T3/T4) |
| `t6_selective_reservoir.py` | T6 | additive composition rule: slopes +1, 0, 0, −1, weighted; parking term in the nonlinear case | 1.5×10⁻⁴ |
| `t7_degree_of_ton_control.py` | T7 | X_TON = 0 for all intermediates (linear), TS sum = 0, X_TON = X_RC(P) − X_RC(D); nonlinear X_TON,i = (n_d − n_p) x_i | 3×10⁻⁷ (abs.) |
| `t8_loading_diagnostic.py` | T8 | slope rule by model class; dilution test; conversion-cap bias; fixed-horizon slope; secant inversion (Nascimento & Fogg 2019 illustration) | 2.3×10⁻⁷ |
| `sympy_checks.py` | all | 26 symbolic / 30-digit identities (generating-function invariance, closed-form integrals, Bessel solution, optimum conditions, T7 zero sensitivities, T8 slopes) | 26/26 pass |
| `make_si_figures.py` | — | working figures S1–S7 for the SI draft (not the P4 set) | — |

Data files: `t1_exact_N_distribution.csv`, `t1_gillespie_samples.npz` (read by the figure script), `t5_pareto.csv`, `t5_regime_map.npz`.
