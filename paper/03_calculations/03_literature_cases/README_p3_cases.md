# Phase 3: literature case studies (closed 2026-10-13, audited the same day)

Every published model was rebuilt in `06_scripts/tonkit` (or in plain scipy where noted), run against the authors' data, then varied in its reservoir and compared with the theory (T1-T8). A second session audited the first: it reran everything from scratch (bit-identical outputs), checked the claims with separately written code, and judged each fit again on denser data. Where the audit changed a verdict, this file gives the audited one.

- Rerun: `./run_p3_cases.sh` (about 7 min on 2 cores, half of it the Case C profile `caseC_ath/c5`). `--redigitise` regenerates the digitised data from the PDFs (needs poppler).
- Collected numbers: `p3_summary.json`. Regime map: `p3_regime_map.png|pdf` (working version for Fig. 8).
- Checks: `../04_validation/2026-10-13_P3_independent_check.py` (first session, 19/19) and `../04_validation/2026-10-13_P3_audit_check.py` (audit, 31/31). Judgement of every fit, gates and errata: `../04_validation/2026-10-13_P3_cases.md`.

| Folder | Case | What was done | Verdict (audited) |
|---|---|---|---|
| `caseB_cuh` | (DTBM-SEGPHOS)CuH / HBpin (Ryan 2026) | factor 2 from raw data; 16 published fits rerun on raw S20-S38; one-set test and global refit; Figs. 9B, 11B rebuilt; reservoir varied (depth, decay, loading, batch counterfactuals) | **quantitative, second order (G2 met)** |
| `caseC_ath` | Noyori ATH / KOH (Hall 2019) | SI misprint (k2 <-> k-2) found and checked in closed form; authors' simulations reproduced; dense digitisation of Figs. 9-10; model-free clock test; five base-effect models; TON-loss profile | **model quantitative, experiment semi-quantitative**; no-go exact in the model, not testable from the published runs |
| `caseD_boomerang` | Hoveyda-Grubbs + styrenyl ether (Bates 2014) | Fig. 1b read by pixel | **experimental no-go**: catalyst-limited TON unchanged within 4 % at 4 h, clock ~3x slower |
| `caseF_metathesis` | Ru-CAAC metathesis (Nascimento 2019 + SI) | cap correction; mixed-order inversion; reservoir gain predicted from loading data alone | semi-quantitative, second order (two loadings identify, do not test) |
| `caseA_feTAML` | Fe-TAML NT7 (Ma 2024) | 16.4 % share reproduced; TON pair shown to be capping; reservoir ceiling | qualitative (gain <= 1.2x at 100 nM) |
| `caseE_pdgphos` | Pd-GPhos (Reichert 2024, M2/M9) | Fig. S35 transcribed (checked); Fig. 2A digitised; reservoir under an external clock | **qualitative**: printed constants 1.5-2x too fast, stall at 56 % vs 37 %; structural T2 case (a reservoir costs TON) |
| - | Heck dimer (Rosner 2001), boxes | text only (below) | qualitative |

## Case B, CuH (`caseB_cuh/`)

Scripts: `cuh_model.py` (network of SI Fig. S62A in tonkit, table and raw-data readers; mechanism checked against the figure in the audit), `b1_factor2.py`, `b2_reproduce.py`, `b3_global_fit.py`, `b4_trends.py`, `b5_reservoir.py`. Outputs in `out/`, figures in `figs/`.

- **Factor 2.** Raw 230 K decay (Table S38): 1/[LCuH] slope / kdim(S17) = 2.06, 2.05, 2.03 for datasets 1-3 (audit), so kdim is a COPASI event constant. **k_d2(project) = 2 kdim = 34.8 M^-1 s^-1 (298 K).** The consumption reading misfits by 46x in RMSE.
- **Reproduction with the published constants.** Cyclopentene DS1-5 (Tables S7-S11 on raw S25-S29): substrate and product R^2 >= 0.9997; catalyst species R^2 >= 0.979; RMSE 0.2-3.4x the point-to-point noise. Deactivation (S14/S33, with the authors' nuisance offset), LCu(cyclopentyl) decay (S15/S34), 230 K insertion (S16/S35-37) and dimerisation (S17/S38): R^2 0.963-0.9998, RMSE <= 3.7x noise. Hexene S12/S30: R^2 >= 0.9994.
- **Table S13** (racemic vs enantiopure trans-3-hexene, Fig. S68, where kdiss2 is drawn on LCuH): the printed constants miss the data (R^2 0.79-0.89, SSR 1.7e6); a refit with the same network reproduces both runs (R^2 >= 0.9995) with constants 0.45-1.5x the printed ones. Audit: with kdiss2 on the alkyl instead (as in every other figure) the printed constants come close (R^2 0.97-0.99; HBpin conversion 0.99 / 0.86 vs reported 97 % / 87 %), so the drawing and the table probably describe different model files. The authors' conclusion survives either way: kdim(racemic)/kdim(enantiopure) = 0.77 in the refit vs 0.75 printed.
- **One constant set for all five datasets** does not hold: global refit median R^2 0.990 but min 0.52; first-order constants vary 2-3x between datasets. Predictions are run over seven sets (five published, S1 consensus, global refit).
- **Reported trends.** Fig. 9B is the *t = 0* flux ratio after HBpin pre-equilibrium (contours reproduced, 0.99-1.15 on the 1:1 line); integrated over the decay the unimolecular share is 2.4-6x higher. Fig. 11B rebuilt within 0.1-0.8 kcal/mol. **Captions of Tables S18 and S19 are swapped** (checked against the table contents and their network footnotes).
- **Reservoir varied.** Mapping: X = LCuH (f_X >= 0.989), reservoir R on X, R decays (kdiss1). T3 closed form = engine to <= 1.2e-3 at every depth (one log-divergent D = 1 case, -7.5 %).
  - Operating depth D = 145-192; TON optimum D* = 27-53. **The real reservoir is 2.9-5.9x deeper than the TON optimum** (per set; the first write-up said 3-7x by pairing extremes of different sets). Gain over no reservoir 1.3-3.7x (catalyst-limited TON_inf), against 3.0-5.3x at D*.
  - Loading slope: -0.92 to -0.96 without the reservoir, -0.05 to -0.17 at the operating depth.
  - The reservoir helps only above c0 = 1.1-3.7 mM Cu; the authors ran at 3.8-19 mM.
  - Real batch (DS1, HBpin limiting): without the adduct 44-51 % conversion in 10 h, so the authors' "paradoxically improves performance" is quantitatively right. A 10x weaker adduct reaches the same 98-100 % 2.2-4.5x faster (t90 0.8-1.8 h vs 3.3-5.3 h, set by set); a 10x stronger one gives 10-20 %.
  - Audit: all of these recomputed with separate code for S7, S10 and the global refit (the range ends): agree to <= 7e-5 (t90 within the 100 s output grid).

## Case C, Noyori ATH (`caseC_ath/`)

Scripts: `ath_model.py`, `c1_reproduce.py`, `c2_reservoir.py` (first session); `c3_digitise.py`, `c4_judge_base_effect.py`, `c5_profile_ton_loss.py` (audit). Digitised data in `digitised/` (embedded 300 ppi rasters of the published PDF, colour masks; 703 points).

- **SI misprint: k2 and k-2 are swapped.** Closed form: as printed, K = (k2/k-2)(k3/k-3) = 186 gives 99.98 % equilibrium conversion and an initial [2]:[3] of 1:32; swapped, K = 0.19 gives 87.1 % and 1:1.01, which is what the paper reports (86 +- 1 %, "initial 1:1 distribution", Kcat -> 0.88). With the swap the model reproduces the authors' Figs. 8b/11a to reading precision.
- **Against the experiments (audited).** Published constants: qualitative (RMSE 13.8 % conversion). The first session's refit (K4, KOH order 0.59, k5, k3, k-3) gave 2.2 % / 0.03 mM on 26 hand-read points. On the 703 digitised points every refit, including slow exchange, a product-alkoxide reservoir, a decaying reservoir and base attack on 2, lands at RMSE 2.5 % / 0.11 mM with systematic residuals (the measured hydride stays flat, then falls linearly; the model falls early, then flattens). Reduced chi^2 is about 27 with digitising-level errors, and the models cannot be told apart (rescaled delta-AIC <= 2.5). k5 is not identified (9e-6 to 1e-4 s^-1 across fits). **Verdict: semi-quantitative.**
- **Model-free clock test.** A pure fast reservoir must slow each run by one constant clock factor D_e. Read point by point against the 1-equiv run: 2.5 equiv 1.22-1.27 (flat), 5 equiv 1.35 -> 1.79, 10 equiv 1.58 -> 2.13, 20 equiv 1.9-2.6, 40 equiv 2.71 -> 3.08 between 10 % and 75 % conversion. The base effect is mostly a clock change (the authors' VTNA collapse), but the clock factor drifts 10-35 % within the runs at 5-40 equiv, which a fast, constant-depth reservoir cannot do.
- **No-go.** In the model it is exact: the law of N is identical for 1-40 equiv KOH (L1 <= 3e-12), TON changes <= 2e-4 against adduct-free controls, the t50 stretch equals the time-averaged D to 1e-4, loading slope -0.03 to -0.06. In the experiments it is **not tested**: the 2 h runs stop near equilibrium (TON <= 172) long before the catalyst dies, and the profile of c5 allows anything from no loss to a 74 % TON loss at 40 equiv (2 sigma, errors rescaled). Case C therefore shows the theorem on a published model; Case D carries the experimental first-order evidence.
- Note for the paper: the 2.3 % TON offset between 0 and 78 mM KOH *without* pairing comes from activation speed and the pre-incubation clock (Ru sits as 3 for 17 min before substrate), not from the reservoir.

## Case D, Hoveyda-Grubbs boomerang (`caseD_boomerang/`)

`d1_bates_fig1b.py`. Bates 2014 Fig. 1b (CM of anethole with methyl acrylate, 0.05 mol % HII, 70 C), read by pixel from the published raster. Without the styrenyl ether A the reaction stops at 77 % conversion (catalyst-limited, TON 1540, the paper's "TON of 1500"). With 1 equiv A it is at 74 % after 4 h and still rising about 2 %/h (TON ratio >= 0.96), and it reaches the 1-h conversion of the A-free run about 3x later. Unchanged TON with a ~3x slower clock is the no-go, observed directly. Decomposition in this system is unimolecular per the authors; it is substrate-specific (prior-work caveat).

## Case F, Ru metathesis (`caseF_metathesis/`)

`f1_loading.py`. TONs from Nascimento 2019 (main text confirms nG 19 300 -> 19 600 and nG(C1) 27 800 -> 6 500 for 1 -> 50 ppm at 50 C). The SI details (styrene 200 mM in C6H6, 24 h, ppm = mol Ru/mol styrene, TON per styrene converted) were read by the first session in the browser; the SI is not on disk and the audit did not re-read it.
- nG(C1): 2.8 % and 32.5 % of cap; cap-corrected TON_inf 28 200 (1 ppm) and 7 860 (50 ppm); slope -0.33 (raw -0.37).
- Mixed-order inversion: tau1 = kP/kd1 = 30 700 (25 000-37 000), c* = kd1/kd2 = 1.1 uM (0.7-1.8) = 5.6 ppm.
- Prediction from the loading data alone (reservoir = dilution, T3): a depth-10 reservoir raises TON 2.8x at 50 ppm (ceiling 3.9x), 4.2x at 200 ppm, 5.7x at 1000 ppm.
- Limits: two loadings identify the two constants, they do not test the model; TON at 24 h may be a horizon TON at 1 ppm. Makol & Plenio 7Ba-c: slope -1.67 vs quoted local [Ru], steeper than the bimolecular bound -1, so proxy only.

## Case A, Fe-TAML (`caseA_feTAML/`)

`a1_checks.py`. The 16.4 % bimolecular share at 100 nM is the integrated fraction of NT7 dying by k2i in a full decay at 1 mM H2O2 (16.2 % from the rounded constants), or the instantaneous ratio at 2.5 mM; the text does not say which. The Fig. 6a TON pair (1245, 195) is capping. A reservoir could add at most 2 % (10 nM) or 19 % (100 nM): **Case A stays qualitative.**

## Case E, Pd-GPhos (`caseE_pdgphos/`)

`e1_reichert_m2.py` (first session), `e2_digitise_fig2a.py`, `e3_judge_fig2a.py` (audit). M2 transcribed from SI Fig. S35 (checked against the scheme): I + 1a -> II, II + NaOTMS -> III, III + 2a -> IV, IV -> I + 3a, 1a + NaOTMS -> 1a-dec, I + 1a-dec -> dead.
- Units: per second gives an initial rate of 13.5 mM/min against about 7.5 measured (Fig. 2B), per minute 0.22 (30x too slow), so per second is the reading.
- **Against the published traces (audit):** Fig. 2A digitised. The printed M2 constants give 0.24 / 0.33 / 0.35 M at 30 / 60 / 120 min against 0.16 / 0.25 / 0.31 measured at 0.9 mol %, and stall at 56 % instead of 37 % at 0.45 mol % (RMSE 0.06-0.07 M). M9, the paper's best model overall (M2 plus a reversible off-cycle complex V), does the same. The first session's "reproduces the reported stall" holds only for the existence of a stall. **Qualitative.**
- Structure (unchanged): 1a-dec is made by the base independently of Pd, an external clock (T2). At trace Pd, TON(D=1) = 50.9 vs the poison-clock closed form 50.4, and a resting-state reservoir lowers TON close to D^-1/2. This conclusion depends on the network, not on the fit quality.

## Qualitative cases and boxes (for the paper)

- **G, Heck palladacycle dimer (Rosner 2001).** Rate model only (no deactivation step): the dimeric reservoir makes the rate half-order in Pd. Discussion/introduction example, not a TON case.
- **Ni/CyJohnPhos (Newman-Stonebraker 2023):** monoligated Ni(0) dimerises irreversibly (then C-P activation); free ligand, substrate or pi-acceptors prevent it: second-order death, additive = parking reservoir, the order rule's regime.
- **Rh/PPh3 hydroformylation (Bara-Estaun 2022):** dormant Rh dimers/clusters form from the hydrides; excess PPh3 and CO-lean conditions suppress them: same regime, with a ligand reservoir.
- **Pd colloids (de Vries 2006):** "homeopathic" 0.01-0.1 mol % Pd avoids Pd-black: aggregation of order > 1, so dilution works, and colloids act as a Pd(0) reservoir.
