# P2 engine tests: T1–T4 closed forms through the general engine (2026-10-12)

Plan item (P2): "Unit tests: every closed form from T1–T4 reproduced to better than 1 %". **Status: met.** 77/77 tests pass (`06_scripts/tonkit`, `python3 -m pytest -q`, about 30 s). Unlike the P1 checks, which used a bespoke right-hand side per script, every number below comes from one engine: network spec → mass-action ODEs (or exact Markov chain, or Gillespie). 297 comparisons in all; the raw list is `06_scripts/tonkit/tests/deviation_report.csv` (rewritten on every run).

Tolerance 1 % unless stated. "rel" = |engine/closed form − 1|; "abs" = absolute difference (probabilities) or the z-score for stochastic means.

| Closed form or identity | Comparisons | Worst deviation |
|---|---|---|
| Engine: event vs consumption convention for 2X → D2 (analytic X(t), TON(T)) | 4 | 1.3e-08 (rel) |
| Engine: TON∞, t½ = ln2/k_d, TON(T) for a first-order pool | 3 | 2.7e-09 (rel) |
| SSA (independent molecules) vs exact ⟨N⟩, ⟨τ⟩: z-score (tol 4) | 4 | 0.47 (abs) |
| Agent SSA, first order vs exact ⟨N⟩: z-score (tol 4) | 1 | 0.35 (abs) |
| Agent SSA, second order vs ODE TON∞: z-score (tol 4) and relative (tol 2 %) | 4 | 9.9e-03 (rel), 1.1 (abs) |
| T1 exact law of N with/without pendant reservoirs; dead-end split | 4 | 5.1e-15 (rel), 0 (abs) |
| T1 lifetime corollary ⟨τ⟩ = ⟨τ0⟩ + Σ K_a⟨T_a0⟩ (198.6813) | 2 | 6.6e-12 (rel) |
| T1 ODE TON∞ = exact ⟨N⟩ (T1 network) | 2 | 1.3e-13 (rel) |
| T1 ODE dead-end split = exact split | 2 | 7.7e-14 (rel) |
| T1 explicit cycle, 4 topologies × K_R 1–1000: TON∞ = k_P/(k_d1 f_X); t½ ratio = D | 32 | 1.0e-04 (rel) |
| T1 time-dependent k_on(t): TON∞ unchanged | 1 | 2.0e-13 (rel) |
| T1 single cycle: geometric law, ⟨N⟩ = (1−p_c)/p_c (Costentin limit) | 3 | 1.0e-13 (rel), 1.7e-18 (abs) |
| T2 closed batch, 3 loadings × 24 reservoir variants: P∞ = quadrature prediction | 75 | 3.0e-03 (rel) |
| T2 product-inhibition adduct (B + P ⇌ BP) | 4 | 2.0e-04 (rel) |
| T2 external clock: TON/TON0 = Ψ(z), 3 k_s × 3 K_R | 9 | 1.5e-03 (rel) |
| T2 poison clock: TON ∝ D^−1/2 | 4 | 3.1e-06 (rel) |
| T3 mixed-order TON∞, 3 topologies × ρ 0.1–1000 × K_R 0–1000 | 45 | 2.9e-03 (rel) |
| T3 gain ceiling ρ/ln(1+ρ) | 1 | 5.1e-05 (rel) |
| T3 reservoir–dilution correspondence P(t; c0, D) = D·P(t/D; c0/D) | 12 | 2.5e-08 (rel) |
| T3 decaying reservoir: TON∞ closed form; D* ≈ 0.505√β_R − ½ | 9 | 9.8e-04 (rel) |
| T3 cross-deactivation X + R → 2D (threshold k_x = k_d2 f_X/2 also asserted) | 16 | 2.4e-06 (rel) |
| T3 dimeric reservoir 2X ⇌ X2 closed form | 3 | 4.7e-08 (rel) |
| T3 dimeric reservoir with first-order death: no-go | 3 | 2.3e-08 (rel) |
| T3 bimetallic turnover: TON = (k_P2/k_d1) c0/(2D) | 2 | 9.5e-08 (rel) |
| T4 constants x* = 0.504976, y* = 3.92155, g* = 0.804742, 0.714 (event convention) | 5 | 5.9e-06 (rel) |
| T4 TON(T; D), pure second order, 7 depths | 7 | 2.8e-06 (rel) |
| T4 ODE optimum D* = x*√β and TON* = g* k_P √(T/(k_d2 c0)) | 2 | 3.6e-05 (rel) |
| T4 explicit cycle TON(T) | 3 | 2.5e-07 (rel) |
| T4 mixed order with horizon: TON(T) and D*(β, γ), γ = 0–30 | 16 | 1.0e-04 (rel) |
| T4 slow-release reservoir, exact Bessel form, k_off T = 0.3–100 | 5 | 2.3e-09 (rel) |
| T4 slow-release optimum k_off T ≈ 2.5 (approximate statement, tol 5 %) and efficiency 0.90 | 5 | 2.4e-02 (rel) |
| T4 constant addition: (k_P/k_d2) ln cosh √β | 2 | 1.4e-11 (rel) |
| T4 slow release ≡ exponential feed | 1 | 9.2e-10 (rel) |
| T4 dosing bound (asserted ≥ every strategy); efficiencies g*, → 1 | 6 | 6.9e-03 (rel) |
**Where the residual deviations come from.** All deviations above 10⁻⁴ are the known approximation errors of the closed forms, not engine errors: c0/S0 = 3×10⁻³ (QSS error in the closed batch, T2), O(1/TON) at TON ≈ 690 (mixed order with death from A, T3), a +1 turnover start offset at TON ≈ 10⁴ (T1 cycle), the asymptotic statements "k_off T → 2.5" and "constant-feed efficiency → 1" (T4). Exact identities hold to 10⁻¹² or better, and the analytic toy solutions to 10⁻⁸.

**Solver.** LSODA with analytic Jacobian, rtol 10⁻⁸. Tighter rtol makes deep fast reservoirs (k_on ≈ 10⁶–10⁷ s⁻¹ against deactivation at 10⁻⁷ s⁻¹) take 10–100× more steps with no change to TON beyond 10⁻⁷; BDF and Radau were far slower on the same problems.

**Gillespie (P2, T1).** Production runs and results: `03_calculations/02_toy_network_sweeps/p2_gillespie/README_p2_gillespie.md`.
