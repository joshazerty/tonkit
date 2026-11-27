# P1 independent check of the proofs (T1–T8) and Costentin 2022 method check — 2026-10-12

Scope: the open P1 items of the plan — independent check of each proof and the physical assumptions, the Costentin 2022 method check, and the SI write-up. Method: every proof re-derived by hand from the SI draft, then every result re-tested with code written separately from `p1_theory/` (no shared library) and, wherever possible, on a different network. The original `p1_theory/` scripts were also rerun from scratch; they reproduce every number in the SI (26/26 symbolic checks; same worst deviations).

Code: `03_calculations/01_analytic_derivations/p1_theory/independent_check/` (`./run_independent_check.sh`, ~6–8 min). SI v2: `05_reports/drafts/2026-10-12_SI_S1-S2_theory_draft_v2.pdf` (changes marked [v2]; new §S1.6 and Table S3).

## Verdict

**No theorem failed.** Theorem 1 (no-go, full distribution), the correspondence theorem, the order rule, the optimum constants, the strategy numbers, the degree-of-TON-control theorem and the loading diagnostic all hold, re-derived and re-tested. Six statements needed correcting or sharpening; none changes a claim of the paper. One finding adds a design rule (start state, item 4).

## Proof-by-proof

| Result | Re-derivation | New test (different network, separate code) | Outcome |
|---|---|---|---|
| T1 Thm 1 (censoring + generating function) | correct; wording of part (a) fixed (item 1) | full CTMC on (state, net count) with reservoirs present, 4-state reversible cycle, 2 dead ends, 3 reservoirs incl. an irreversible internal loop; many-molecule Gillespie with a **dimeric** reservoir and time-dependent per-state rates (48 000 molecules) | max ΔP(N=n) = 1.5×10⁻¹⁶; χ² p = 0.82, KS p = 0.32 |
| T1 Cor. 2 lifetime | correct (per visit: κ/q excursions × ℓ = K/q) | same CTMC | 38.34 → 232.02, corollary to 4×10⁻¹⁵; time in competent states unchanged |
| T2 Prop. batch | statement correct; proof's flux bound incomplete (item 2) | 3-state cycle with reversible binding; A+L fast/slow, C+P adduct, slow full reservoir on B, A+2S adduct (D to 101); negative control | ≤ 7×10⁻³ at TON ≈ 80 (O(1/TON), O(c0/S0)); negative control −10 % |
| T2 Prop. clock | correct under constant D and (for Ψ) constant r (item 3) | same cycle, decaying substrate | first integral exact to O(1/TON); Ψ(10.1) = 0.200 reproduces the SI's 1000 → 201 (SI said z = 11: typo) |
| T3 correspondence, order rule | correct (exact for the reduced model) | explicit 2-state cycle | 2×10⁻⁵ at D = 22; error scale is death rate / cycle relaxation rate (item 6) |
| T3 mixed order, G → ρ/ln(1+ρ), slope formula | correct | explicit cycle, 16 points | ≤ 2.2×10⁻³ (TON ≥ 557) |
| T3 decaying reservoir | closed form correct; −0.34/+0.80 offsets confirmed by asymptotics (−0.342, +0.797); criterion wording wrong (item 4a) | explicit cycle + optimiser | 2.8×10⁻⁴ |
| T3 cross-deactivation | correct; event-rate wording needs f_X (item 5) | explicit cycle | flat at k_x = k_d2 f_X/2 to 2×10⁻⁴ |
| T3 dimer, bimetallic | correct; −1/2 is reached slowly (−0.21, −0.42, −0.48 at K_dim c0 = 10², 10⁴, 10⁶) | ODE | 2.4×10⁻⁷; exact |
| T4 optimum, Bessel, constant feed, bound | all correct; x* = 0.5049762122, y* = 3.921553635, g* = 0.8047423425, z* = 1.256431209, release t½ = 0.276 T, event prefactor 0.714 | ODE optima; random and optimised 12-step feeds never beat the bound (99.3 vs 100) | exact optima 3.04/2.56/2.52 confirmed; finite-exchange start state (item 4b) |
| T5 all numbers | correct | recomputed | all confirmed: 3.6/6.5/8.0/8.6/10 and 6.5/65/81/99/100; 2980/99/64; gains 1.74–58.3 and 2.02–74.8; 1.05 contour at β = 9.1 and ρ = 0.10 |
| T6 composition rule | correct | 5 explicit additive models | slopes +1, 0, −1, 0 exact; parking 0.5829 = 0.7772 × 0.75 |
| T7 Thm (a)–(d), nonlinear Prop. | correct; (b) is exact for TON∞ | driven 4-state cycle (ΔG_r = −8 RT) with reservoir, exact TON; explicit fast-equilibrium nonlinear model | intermediates |X| ≤ 2×10⁻⁸; TS sum 3×10⁻⁷; (d) to O(1/TON); X_i = (n_d − n_p) x_i to 5 digits |
| T8 slope rule, cap bias, horizon slope, secant | correct | ODE | cap formula exact to 4 digits; c* = 4.02 ppm, gain 4.79, ceiling 31 100 |

## Corrections and sharpenings (all applied in SI v2)

1. **Thm 1 proof (a), wording.** "Strong Markov property" is not quite right when reservoir rates depend on other molecules (the one-molecule process is then not Markov). The argument needs only competing intensities conditional on the whole system's history; rewritten.
2. **Prop. batch proof.** The net reservoir flux is not bounded by the death flux when the depth depends on conversion (product adducts, consumed-reagent reservoirs). The extra term is θ_a F dK_a/dP relative to turnover, ≤ O(c0/S0). The proposition already states O(c0/S0); only the proof changes.
3. **Prop. clock, validity.** "D times faster" needs a constant D. If the attachment state's share moves with the external clock, use the first integral with D(t) (exact to O(1/TON)); the shortcut is off by 3 % at z ≈ 0.3 in the second model. Ψ also assumes constant r.
4. **(a) Decaying reservoir.** "Helps only if k_dR/k̃_d1 < (1+ρ)ln(1+ρ)/ρ − 1" is the sign of dTON/dD at D = 1, not a global criterion: TON(D) can dip and then rise (ρ = 10⁴, k_dR = 10 k̃_d1: −0.15 % at D = 1.01, yet D* = 15.6 gives a gain of 2.84). The deciding test is the optimum, 0.805√(k̃_d2 c0/k_dR) > ln(1+ρ). The project-doc summary ("helps only if…") was wrong on this and is corrected.
   **(b) Finite exchange, start state.** The SI's 0.865 "for a catalyst charged in its active form" is for a catalyst *pre-equilibrated* with the reservoir at t = 0 (the script's `start='eq'`). Charged fully active, slow exchange is harmful (0.15 at the same K_R, k_off) and the best is the fast limit, 0.805. New design rule: charge the dormant form, or let the catalyst equilibrate with the additive before the reaction starts.
5. **Cross-deactivation, event-rate form.** k_x < k_ev f_X (the SI's "less reactive towards X than X towards itself" holds for f_X = 1).
6. **Error scale of the quasi-stationary closed forms.** Set by death rate / cycle relaxation rate (k̃_d2 F/k_cycle), which is O(1/TON) only up to k_P/k_cycle; the SI's "2×10⁻⁴ for TON ≥ 690" is model-specific (second model: 2.2×10⁻³ at TON 557). Stated in S2.1. Still inside the 1 % gate for TON ≳ 100.

## Costentin 2022 method check (ACS Catal. 12, 6246)

Full 9-species mass-action model of the one-electron reductive-quenching scheme, no steady-state assumption, Table 2 (TATA⁺) constants:

- **TON_lim,c = 1/p_c reproduced exactly** (1000.00, 10 000.00), independent of [Cat]0, [PS]0 and back electron transfer (k_betc × 0, 1, 100), while t½ moves from 4.4 s to 3×10³ s. This is Theorem 1: the back-ET loop Cat_red → Cat_ox → Cat_red is a pendant excursion with a rate that grows as SD•⁺ accumulates. New SI remark (state splitting) makes such non-productive loops formally pendant.
- **Eq. 4** (ideal TON(t)) reproduced to 5×10⁻⁴ once intermediates do not accumulate; with the published k_abs the photon flux per catalyst (2.5×10⁵ s⁻¹) exceeds k[S_ox] and the deviation is 1 % — within their stated assumption.
- **TON_lim,i (PS•⁻ degradation)** reproduced to 0.4–3 %. The residual is traced: each dead PS•⁻ strands one SD•⁺, so [SD•⁺] = P + [PS]_dead; integrating with that matches the ODE to all digits. Their formula appears to set [SD•⁺] = P (SI not seen).
- **Two consequences for us.** (i) New Pitfall 3 for the T8 diagnostic: when another component runs out (PS), TON per catalyst can scale as [Cat]0^(−1/2) with no catalyst deactivation. (ii) Costentin cites a "reservoir" explanation of TON rising at lower catalyst loading in photocatalytic CO₂ reduction (Guo et al., JACS 2016, 138, 9413) and offers back-ET instead — a ready-made example for the introduction or discussion: our order rule says when the reservoir explanation can hold.

## Physical assumptions (SI §S4) — status

The list stands; three items added: start state of the catalyst (4b), what runs out (Pitfall 3), depth that moves with an external clock (3). The case-specific items (Ryan 2026 draining HBpin reservoir; Nascimento & Fogg conversion check; literature-constant conventions) stay as P3 tasks.

## Gate G1

Met: general no-go proof (now independently checked, including dimeric and time-dependent reservoirs), every closed form within 1 % of the ODEs (TON ≳ 100), Costentin method check done. Remaining G1 item is a decision, not a check: keep the degree of TON control in the paper. It survived the independent check unchanged.
