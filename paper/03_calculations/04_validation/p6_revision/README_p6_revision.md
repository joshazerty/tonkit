# P6 revision checks (2026-10-15)

Scripts written while revising the full draft after the P6 referee review (`05_reports/review/2026-10-15_P6_referee_review/`).
Each prints the numbers quoted in the revised draft (`05_reports/drafts/2026-10-15_P6_revised_draft/`); outputs in the `.txt` files.

| Script | Action-list item | What it shows |
|---|---|---|
| `r1_slow_release_efficiency.py` | M12 | best slow-release efficiency against beta: 0.868 (10), 0.887 (30), 0.895 (100), 0.900 (1e3), 0.902 (1e4) |
| `r2_regime_map.py` | M9 | product gain of the best fast reservoir > 5 % needs rho >~ 0.1 and beta >~ 3 (beta >~ 10 when gamma is small); 1.062 at (rho, beta) = (0.3, 3) |
| `r3_caseA_caseF_caps.py` | S2, S4 | Fe-TAML cap correction 1948 / 738 (ratio 0.31-0.54, s -0.26 to -0.51); Ru-CAAC gain 2.78 -> 3.56 / 4.13 / 4.98 if the 1-ppm TON is 1.5 / 2 / 3 x higher |
| `r4_product_driven_death.py` | M2 | by-product-driven first-order death: s = -1/2, reservoir gain 1.0000, dilution sqrt(D) |
| `r5_dimer_slopes.py` | M8 | dimeric-reservoir slopes depend on g = (kd2/kd1)/K_dim: -0.21/-0.42/-0.48 need g = 0.17 (K_dim 5.8e4); from below for g >~ 6 |

Also changed for the revision: `03_literature_cases/caseD_boomerang/d2_resolution.py` (what the capped boomerang data can resolve) and
`03_literature_cases/caseE_pdgphos/e1_reichert_m2.py` (reservoir depth now the true 1 + K_R theta_III, theta_III = 0.849; the old "D" column was K_R + 1).
