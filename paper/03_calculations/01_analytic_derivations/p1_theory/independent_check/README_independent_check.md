# Independent check of P1 (T1–T8) and Costentin 2022 method check — 2026-10-12

Written separately from the P1 scripts in `..` (no shared code, no `p1lib`), on different model networks wherever possible. Report: `03_calculations/04_validation/2026-10-12_P1_independent_check.md`. SI: `05_reports/drafts/2026-10-12_SI_S1-S2_theory_draft_v2.pdf` (§S1.6, Table S3, items marked [v2]).

Rerun: `./run_independent_check.sh` (~6–8 min; numpy, scipy, mpmath). Outputs in `outputs/`.

| Script | Checks |
|---|---|
| `c1_t1_exact.py` | Thm 1 + Cor. 2: full CTMC on (state, net count) solved with reservoirs present; 3 reservoir topologies incl. an irreversible internal loop |
| `c2_t1_dimer_gillespie.py` | Thm 1 with a dimeric reservoir (rates depend on other molecules) and time-dependent per-state common factors; 48 000 molecules |
| `c3_t2_batch_clock.py` | Prop. batch (5 reservoir types + negative control) and Prop. clock (first integral, Ψ, constant-D identity) |
| `c4_t3.py` | correspondence theorem, mixed order, decaying reservoir (non-monotone case), cross-deactivation, dimer, bimetallic |
| `c5_t4.py` | x*, y*, g*, z* to 10 digits; ODE optima; mixed-order D*; Bessel slow release; constant addition |
| `c5b_t4_bound_exchange.py` | dosing bound vs random/optimised feeds; finite exchange for three start states (dormant, pre-equilibrated, active) |
| `c6_t5.py` | every T5 number; gain-1.05 thresholds |
| `c7_t6_t8.py` | degree of TON control (linear, driven cycle; nonlinear explicit model); composition rule (5 cases); conversion cap; horizon slope; secant inversion |
| `c8_costentin.py` | Costentin 2022 one-electron scheme as a full 9-species mass-action model: eq 4, TON_lim,c = 1/p_c, TON_lim,i |
