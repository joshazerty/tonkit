# Gate G1, numerical part: closed forms vs ODEs (2026-10-12)

Criterion (plan): general no-go proof; every closed form matches the ODEs to 1 %. **Status: G1 met (2026-10-12).** Proof in SI S1, Theorem 1; table below. Independent check of every proof and the Costentin 2022 method check done: `2026-10-12_P1_independent_check.md` (no theorem failed; six statements corrected in SI v2). Only the keep/cut decision on the degree of TON control remains (J).

Scripts and raw outputs: `03_calculations/01_analytic_derivations/p1_theory/` (`outputs/*.txt`). Rerun: `./run_p1_checks.sh`.

| Result | Independent check | Max deviation |
|---|---|---|
| T1 full N distribution invariant (Thm 1) | exact jump chain; symbolic generating function | 7×10⁻¹⁸; exact |
| T1 Gillespie, constant / time-dependent k_on(t) | χ², KS vs no reservoir (2×10⁵ molecules each) | p = 0.95, 0.93 / 0.67, 0.27 |
| T1 lifetime ⟨τ⟩ = ⟨τ0⟩ + Σ K_a⟨T_a0⟩ | exact linear algebra; symbolic | exact (198.6813 both ways) |
| T2 closed batch, 37 reservoir variants × 3 loadings (16–94 % conversion) | ODE | 3.2×10⁻³ (= c0/S0) |
| T2 product-inhibition adduct | ODE | 2×10⁻⁴ |
| T2 external clock Ψ(z); poison clock D^−1/2 | ODE; mpmath | 2×10⁻³; 6×10⁻⁶ |
| T3 reservoir–dilution correspondence (Thm 8) | explicit-cycle ODE; symbolic | 2.5×10⁻⁸ |
| T3 mixed-order TON∞ (45 points, 3 topologies) | explicit-cycle ODE | 2.0×10⁻⁴ (TON ≥ 690) |
| T3 decaying reservoir; cross-deactivation; dimeric reservoir; bimetallic | ODE; symbolic | 2×10⁻⁷; 2×10⁻⁸; 2.4×10⁻⁸; exact |
| T4 TON(T; D), D*, TON* (pure and mixed order) | reduced and explicit-cycle ODE; ODE optimisation | 6.8×10⁻⁶ |
| T4 slow release (Bessel); constant addition | ODE; mpmath / symbolic | 3×10⁻¹²; 10⁻¹¹ |
| T6 composition rule, linear and nonlinear | ODE slopes | 1.5×10⁻⁴ (abs.) |
| T7 X_TON intermediates = 0; TS sum = 0; X_RC difference | exact TON + finite differences; symbolic | 3×10⁻⁷ (abs.); exact |
| T7 nonlinear X_TON,i = (n_d − n_p) x_i | closed form and ODE | 10⁻⁵ |
| T8 slopes, dilution test, conversion-cap bias | ODE | 2.3×10⁻⁷ (abs.) |
| Symbolic / high-precision identities | sympy, mpmath (30 digits) | 26/26 pass |

Outside the gate: the low-TON regime (TON ≲ 50), where the quasi-stationary closed forms carry O(1/TON) errors (2 % at TON ≈ 13). Theorem 1 holds there exactly.
