# P2 parameter sweeps (SI S3 material)

Run everything: `./run_p2_sweeps.sh` (about 3.5 min on 2 cores; writes `outputs/*.csv|txt` and `figs/S3_*.pdf|png`).
Engine: `06_scripts/tonkit` (`tonkit.sweep`, `tonkit.profile`, scaled-variable option in `tonkit.ode`).
Settings for profile sweeps: LSODA, analytic Jacobian, rtol 1e-6, scaled variables (`scale="auto"`, atol_scaled 1e-11), live_tol 1e-9.

| Script | Question | Outputs | Figure |
|---|---|---|---|
| `s1_order_matrix.py` | Gain vs depth D = 1+K_R for (n_p, n_d) in {1,2}x{1, 1+2, 2}, through the full ODE engine; time stretching | s1_order_matrix.* | S3_A |
| `s2_loading.py` | Loading slope s = dlnTON/dlnc0 vs c0 and K_R; collapse onto the universal curve in x = u/D | s2_loading.* | S3_B |
| `s3_horizon.py` | Horizon sweeps: optimal depth D* = 0.505 sqrt(beta); finite exchange and start state; slow release vs Bessel closed form; Pareto table vs P1 T5 | s3a..s3d, s3_horizon.txt | S3_C |
| `s4_variants.py` | Attachment/source state, decaying reservoir, cross-deactivation threshold, ligand ladder (composition rule + parking) | s4a..s4d, s4_variants.txt | S3_D |
| `s5_span.py` | Energetic-span profile (run-mkm Eyring route) with reservoir and deactivation branches: depth, attachment state, barrier map, degree of TON control | s5a..s5d, s5_span.txt | S3_E |

## Headline results
1. Order rule holds through the engine: gain = D^(n_d - n_p). n_p = 2 with first-order or mixed death never gains from a reservoir (n_p=2, n_d=1: gain 1/D).
2. Loading: a reservoir only rescales the loading axis, x = u/D. All K_R collapse on one s*(x) curve (max |dev| 8.4e-4).
3. Optimal fast reservoir for second-order death at horizon T: D* = 0.505 sqrt(beta), efficiency 0.805 vs the dosing bound; no gain below beta = 3.9.
4. Finite exchange: dormant start with slow release reaches 0.89-0.90 (Bessel closed form reproduced to 1e-8) and beats the pre-equilibrated optimum (0.864); a fully active charge with slow exchange is harmful. Engine reproduces the P1 T5 Pareto table (<=0.5 %).
5. Attachment state, not G_R, sets the effect: D = 1 + K_R theta_att. A reservoir below the TDI on I0 or I3 does nothing.
6. Energetic span: TOF from the engine = Kozuch-Shaik (dev 8e-10); TOF ratio = 1/D; first-order-only TON identical for all depths (Theorem 1, 9e-7).
7. Degree of TON control: zero for intermediates in the linear network; mixed order gives sum_int X = -s (to 2e-3).

## Caveats
- Solver noise floor about 1e-5 relative (cancelling exchange fluxes); tighter rtol does not help.
- Profile sweeps limited to K_R <= 1e4 (k_on capped at 1e7 /s, so deeper reservoirs exchange more slowly).
- The 0.505 prefactor is the consumption convention d[X]/dt = -k_d2 [X]^2 (event k gives k_d2 = 2k).
