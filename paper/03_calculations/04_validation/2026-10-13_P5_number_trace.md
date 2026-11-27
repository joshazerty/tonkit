# P5 number trace (main text vs saved outputs), 2026-10-13

Rerun: `python3 2026-10-13_P5_number_trace.py` after recompiling `main.pdf` (needs pdftotext).

| Claim | In text | Source | Source value | Status |
|---|---|---|---|---|
| CuH operating depth D = 145-192 | [145, 192] | p3_summary B.operating | [144.9226, 191.6655] | ok |
| CuH optimum D* = 27-53 | [27, 53] | p3_summary B.operating | [27.3827, 52.835] | ok |
| CuH 2.9-5.9x too deep | [2.9, 5.9] | p3_summary B.depth_ratio_per_set | [2.8915, 5.8782] | ok |
| CuH gain at operating depth 1.3-3.7 | [1.3, 3.7] | B.operating gain_operating | [1.3426, 3.6875] | ok |
| CuH gain at D* 3.0-5.3 | [3.0, 5.3] | B.operating gain_max | [3.0346, 5.2826] | ok |
| CuH slope without adduct -0.92..-0.96 | [-0.96, -0.92] | B.operating slope_noRes | [-0.9549, -0.9224] | ok |
| CuH slope at operating depth -0.05..-0.17 | [-0.17, -0.05] | B.operating slope_engine | [-0.1723, -0.0534] | ok |
| CuH crossover 1.1-3.7 mM | [1.1, 3.7] | B.crossover | [1.0861, 3.6941] | ok |
| CuH batch without adduct 44-51 % | [0.44, 0.51] | fig7 numbers c.no adduct | [0.4359, 0.5142] | ok |
| CuH K/10: 2.2-4.5x faster | [2.2, 4.5] | fig7 t90 published / t90 K x 0.1 | [2.2037, 4.5] | ok |
| CuH K x 10: 10-20 % | [0.1, 0.2] | fig7 K x 10 conv10h | [0.1017, 0.1997] | ok |
| CuH trace Cu TON 4000 vs 48, ~80-fold | [4000, 48, 80] | fig7 d | [4004.3484, 48.0895, 83.2686] | ok |
| CuH factor 2: slope/kdim 2.01-2.06 (b1 fits; audit 2.03-2.06) | [2.01, 2.06] | b1_factor2 fits a/kdim | [2.006, 2.0575] | ok |
| CuH DS1 R2 substrates >= 0.9997, Cu species >= 0.979 | [0.9997, 0.979] | B.reproduction_DS1_5 | [0.9997, 0.9787] | ok |
| Bates TON 1540, ratio 0.96, stretch 3.1, +2.4 %/h, 77 % | [1540, 0.96, 3.1, 2.4, 77] | p3_summary D | [1538.0, 0.961, 3.0833, 2.4, 76.9] | ok |
| Hall clock factor 1.2-3.1 | [1.2, 3.1] | fig6 hall | [1.2216, 3.0842] | ok |
| Hall drift 10-35 % at 5-40 equiv | [1.1, 1.35] | fig6 hall drift | [1.0967, 1.3486] | ok |
| Hall law of N <= 3e-12; TON change <= 2e-4 | [3e-12, 0.0002] | p3_summary C | [0.0, 0.0002] | ok |
| Hall 74 % TON loss allowed; 2.5 % RMSE; 703 pts | [0.74, 2.5, 703] | C.dense_data_judgement | [0.7364, 2.5125, 703] | ok |
| Hall as printed 99.98 % equilibrium | [0.9998] | C.printed conversion | [0.9998] | ok |
| Pd-GPhos 0.35 vs 0.32 at D = 10 | [0.35, 0.32] | fig6 pdgphos_trace | [0.3494, 0.3162] | ok |
| Pd-GPhos stall 56 % (model) vs 37 % (data) | [0.56, 0.37] | p3_summary E.fig2A_judgement | [0.5623, 0.3726] | ok |
| Ru-CAAC slope -0.33, tau1 30700, c* 1.1 uM, 5.6 ppm | [-0.33, 30700, 1.1e-06, 5.6] | p3_summary F | [-0.3265, 30651.7638, 0.0, 5.5775] | ok |
| Ru-CAAC gain 2.8 (50 ppm, D=10), ceiling 3.9, 4.2 at 200 ppm | [2.8, 3.9, 4.2] | p3_summary F.reservoir_gain | [2.7837, 3.8993, 4.2222] | ok |
| Ru-CAAC 50 ppm at a third of the cap | [0.33] | F.cap_fraction | [0.325] | ok |
| Fe-TAML ratio 0.86 vs 0.16; ceilings 2 % / 19 % | [0.86, 0.16, 1.02, 1.19] | p3_summary A | [0.8551, 0.1566, 1.0204, 1.1933] | ok |
| Fe-TAML slope -0.15 on the master curve | [-0.15] | fig8 a.A_slope | [-0.1537] | ok |
| no-go: q10 x22.5, mean x7.6 at D = 100 | [22.5, 7.6] | fig2 numbers | [22.525, 7.6404] | ok |
| Fig 1: TON 1000, x6.7 at D = 10 | [1000, 6.7] | fig1 numbers | [1000.0, 6.6801] | ok |
| optimum 0.505, beta 3.92, 80.5 %, slow release 90 % at koffT~2.5, pre-eq 0.86 | [0.505, 3.92, 0.805, 0.9, 2.5, 0.86] | fig4 numbers | [0.505, 3.9216, 0.8047, 0.9019, 2.5597, 0.8644] | ok |
| attachment: I2 x12.1, I1 x7.7 (K_R = 1e3), theta 0.97/0.03/1.5e-9 | [12.1, 7.7, 0.97, 0.033, 1.5e-09] | fig5 numbers | [12.1016, 7.7194, 0.9669, 0.0331, 0.0] | ok |
| decaying reservoir at rho=1e3: x1.3 at ratio 10, x1.0 at ratio 100 | [1.3, 1.0] | fig3 numbers d | [1.2837, 1.0] | ok |
| Fig 9 C data allow down to 0.26 | [0.26] | fig9 numbers | [0.2636] | ok |
| text contains '22.5-fold' | [] | main.pdf | [] | ok |
| text contains '7.6-fold' | [] | main.pdf | [] | ok |
| text contains '2.9–5.9' | [] | main.pdf | [] | ok |
| text contains '145–192' | [] | main.pdf | [] | ok |
| text contains '27–53' | [] | main.pdf | [] | ok |
| text contains '44–51' | [] | main.pdf | [] | ok |
| text contains '1.1–3.7' | [] | main.pdf | [] | ok |
| text contains '3.8–19' | [] | main.pdf | [] | ok |
| text contains '0.96' | [] | main.pdf | [] | ok |
| text contains '3.1 times' | [] | main.pdf | [] | ok |
| text contains '30 700' | [] | main.pdf | [] | ok |
| text contains '5.6 ppm' | [] | main.pdf | [] | ok |
| text contains '2.8-fold' | [] | main.pdf | [] | ok |
| text contains '0.35' | [] | main.pdf | [] | ok |
| text contains '80.5' | [] | main.pdf | [] | ok |
| text contains '0.28' | [] | main.pdf | [] | ok |
| text contains '12.1-fold' | [] | main.pdf | [] | ok |
| text contains '7.7-fold' | [] | main.pdf | [] | ok |
| text contains '−0.31' | [] | main.pdf | [] | ok |

52 checks, 0 flagged.
