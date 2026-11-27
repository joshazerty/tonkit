"""P5 number trace: every quantitative claim in the main text against the saved P1-P4 outputs.
Each row: (claim as it reads in the text, value(s) in the text, source, value(s) recomputed from the source)."""
import json, re, math, sys, os, subprocess
# project root = two levels above this file (03_calculations/04_validation)
U = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..")) + "/"
PDF = U + "05_reports/drafts/2026-10-13_P5_manuscript_draft/main.pdf"
subprocess.run(["pdftotext", PDF, "/tmp/p5_main.txt"], check=True)
F = U + "05_reports/figures/"
P3 = json.load(open(U + "03_calculations/03_literature_cases/p3_summary.json"))
fig = {n: json.load(open(F + f"{n}_numbers.json")) for n in
       ["fig1_concept","fig2_nogo","fig3_order_rule","fig4_optimum","fig5_additives","fig6_no_gain","fig7_caseB_cuh","fig8_diagnostic","fig9_case_summary"]}
txt = re.sub(r"\s+", " ", open("/tmp/p5_main.txt").read())
rows = []
def chk(claim, text_vals, src, src_vals, tol=0.051):
    ok = all(abs(t - s) <= tol * max(1, abs(s)) if isinstance(tol, float) and tol < 1 else abs(t - s) <= tol
             for t, s in zip(text_vals, src_vals))
    rows.append((claim, text_vals, src, [round(v, 4) for v in src_vals], "ok" if ok else "CHECK"))
B = P3["B"]; ops = B["operating"]
rng = lambda xs: (min(xs), max(xs))
chk("CuH operating depth D = 145-192", [145, 192], "p3_summary B.operating", rng([o["D_operating"] for o in ops]), 1.0)
chk("CuH optimum D* = 27-53", [27, 53], "p3_summary B.operating", rng([o["D_star"] for o in ops]), 1.0)
chk("CuH 2.9-5.9x too deep", [2.9, 5.9], "p3_summary B.depth_ratio_per_set", rng(list(B["depth_ratio_per_set"].values())), 0.05)
chk("CuH gain at operating depth 1.3-3.7", [1.3, 3.7], "B.operating gain_operating", rng([o["gain_operating"] for o in ops]), 0.05)
chk("CuH gain at D* 3.0-5.3", [3.0, 5.3], "B.operating gain_max", rng([o["gain_max"] for o in ops]), 0.05)
chk("CuH slope without adduct -0.92..-0.96", [-0.96, -0.92], "B.operating slope_noRes", rng([o["slope_noRes"] for o in ops]), 0.006)
chk("CuH slope at operating depth -0.05..-0.17", [-0.17, -0.05], "B.operating slope_engine", rng([o["slope_engine"] for o in ops]), 0.006)
chk("CuH crossover 1.1-3.7 mM", [1.1, 3.7], "B.crossover", rng([c["c_cross_mM"] for c in B["crossover"]]), 0.05)
c7 = fig["fig7_caseB_cuh"]["c"]
chk("CuH batch without adduct 44-51 %", [0.44, 0.51], "fig7 numbers c.no adduct", rng([v["conv10h"] for v in c7["no adduct"].values()]), 0.005)
chk("CuH K/10: 2.2-4.5x faster", [2.2, 4.5], "fig7 t90 published / t90 K x 0.1",
    rng([c7["published"][k]["t90_h"] / c7["K x 0.1"][k]["t90_h"] for k in c7["published"]]), 0.05)
chk("CuH K x 10: 10-20 %", [0.10, 0.20], "fig7 K x 10 conv10h", rng([v["conv10h"] for v in c7["K x 10"].values()]), 0.005)
d7 = fig["fig7_caseB_cuh"]["d"]
chk("CuH trace Cu TON 4000 vs 48, ~80-fold", [4000, 48, 80], "fig7 d", [d7["TON_no_adduct_at_0p01mM"], d7["TON_floor_with_adduct_lowload"], d7["TON_no_adduct_at_0p01mM"]/d7["TON_floor_with_adduct_lowload"]], 0.05)
b1 = json.load(open(U + "03_calculations/03_literature_cases/caseB_cuh/out/b1_factor2.json"))
chk("CuH factor 2: slope/kdim 2.01-2.06 (b1 fits; audit 2.03-2.06)", [2.01, 2.06], "b1_factor2 fits a/kdim", rng([f["a"]/0.125 for f in b1["fits"]]), 0.006)
a7 = fig["fig7_caseB_cuh"]["a_DS1_r2"]
chk("CuH DS1 R2 substrates >= 0.9997, Cu species >= 0.979", [0.9997, 0.979], "B.reproduction_DS1_5", [B["reproduction_DS1_5"]["substrate_product_min_r2"], B["reproduction_DS1_5"]["min_r2"]], 0.0005)
D = P3["D"]
chk("Bates TON 1540, ratio 0.96, stretch 3.1, +2.4 %/h, 77 %", [1540, 0.96, 3.1, 2.4, 77], "p3_summary D",
    [D["TON_4h"]["no_A"], D["TON_ratio_4h"], D["time_stretch_at_noA_1h_conversion"], D["with_A_still_converging_pct_per_h"], D["conversion_4h"]["no_A"]], 0.02)
C = P3["C"]
hall = fig["fig6_no_gain"]["hall"]
chk("Hall clock factor 1.2-3.1", [1.2, 3.1], "fig6 hall", rng([v for e in hall.values() for v in e["values"]]), 0.03)
chk("Hall drift 10-35 % at 5-40 equiv", [1.10, 1.35], "fig6 hall drift", rng([hall[k]["drift"] for k in ["5","10","20","40"]]), 0.01)
chk("Hall law of N <= 3e-12; TON change <= 2e-4", [3e-12, 2e-4], "p3_summary C", [C["law_of_N_max_L1"], max(v["max_abs_gain_minus_1"] for v in C["batch"].values())], 0.1)
chk("Hall 74 % TON loss allowed; 2.5 % RMSE; 703 pts", [0.74, 2.5, 703], "C.dense_data_judgement",
    [C["dense_data_judgement"]["max_TON_loss_allowed_40equiv"], C["dense_data_judgement"]["fits"]["M0 fast pure reservoir"]["rmse_conv_pct"], sum(C["dense_data_judgement"]["n_points"].values())], 0.02)
chk("Hall as printed 99.98 % equilibrium", [0.9998], "C.printed conversion", [C["printed"]["conversion at 2e5 s"]], 0.0001)
E = fig["fig6_no_gain"]["pdgphos_trace"]["10"]
chk("Pd-GPhos 0.35 vs 0.32 at D = 10", [0.35, 0.32], "fig6 pdgphos_trace", [E["ratio"], E["closed"]], 0.005)
chk("Pd-GPhos stall 56 % (model) vs 37 % (data)", [0.56, 0.37], "p3_summary E.fig2A_judgement", [P3["E"]["fig2A_judgement"]["M2"]["0.45 mol%"]["final_yield_model"], P3["E"]["fig2A_judgement"]["M2"]["0.45 mol%"]["final_yield_data"]], 0.005)
Fd = P3["F"]
chk("Ru-CAAC slope -0.33, tau1 30700, c* 1.1 uM, 5.6 ppm", [-0.33, 30700, 1.1e-6, 5.6], "p3_summary F",
    [Fd["slope_nGC1_capcorrected"], Fd["fit"]["tau1"], Fd["fit"]["c_star_M"], Fd["fit"]["c_star_ppm"]], 0.02)
chk("Ru-CAAC gain 2.8 (50 ppm, D=10), ceiling 3.9, 4.2 at 200 ppm", [2.8, 3.9, 4.2], "p3_summary F.reservoir_gain",
    [Fd["reservoir_gain"]["50 ppm"]["D=10"], Fd["reservoir_gain"]["50 ppm"]["ceiling (D -> inf)"], Fd["reservoir_gain"]["200 ppm"]["D=10"]], 0.02)
chk("Ru-CAAC 50 ppm at a third of the cap", [0.33], "F.cap_fraction", [Fd["cap_fraction"]["nG(C1)"]["50"]], 0.02)
A = P3["A"]
chk("Fe-TAML ratio 0.86 vs 0.16; ceilings 2 % / 19 %", [0.86, 0.16, 1.02, 1.19], "p3_summary A",
    [A["capping"]["catalyst_limited_ratio_100_over_10"], A["capping"]["reported_ratio"], A["reservoir_ceiling"]["10 nM"], A["reservoir_ceiling"]["100 nM"]], 0.01)
chk("Fe-TAML slope -0.15 on the master curve", [-0.15], "fig8 a.A_slope", [fig["fig8_diagnostic"]["a"]["A_slope"]], 0.01)
g2 = fig["fig2_nogo"]
chk("no-go: q10 x22.5, mean x7.6 at D = 100", [22.5, 7.6], "fig2 numbers", [g2["second_order_D100_q10_ratio"], g2["second_order_D100_mean_ratio_ode"]], 0.01)
chk("Fig 1: TON 1000, x6.7 at D = 10", [1000, 6.7], "fig1 numbers", [fig["fig1_concept"]["first_TON_inf"], fig["fig1_concept"]["mixed_gain_D10"]], 0.01)
f4 = fig["fig4_optimum"]
chk("optimum 0.505, beta 3.92, 80.5 %, slow release 90 % at koffT~2.5, pre-eq 0.86", [0.505, 3.92, 0.805, 0.90, 2.5, 0.86], "fig4 numbers",
    [f4["x_star"], f4["y_star_beta_threshold"], f4["g_star"], f4["b_slow_release_opt_eff"], f4["b_slow_release_opt_koffT"], f4["b_best"]["pre-equilibrated"]], 0.03)
f5 = fig["fig5_additives"]["b"]
chk("attachment: I2 x12.1, I1 x7.7 (K_R = 1e3), theta 0.97/0.03/1.5e-9", [12.1, 7.7, 0.97, 0.033, 1.5e-9], "fig5 numbers",
    [f5["I2"]["gain"][2], f5["I1"]["gain"][2], f5["I2"]["theta"], f5["I1"]["theta"], f5["I3"]["theta"]], 0.05)
f3 = fig["fig3_order_rule"]["d"]
chk("decaying reservoir at rho=1e3: x1.3 at ratio 10, x1.0 at ratio 100", [1.3, 1.0], "fig3 numbers d", [f3["10.0"]["gain_opt_closed"], f3["100.0"]["gain_max_grid_ode"]], 0.02)
f9 = fig["fig9_case_summary"]
chk("Fig 9 C data allow down to 0.26", [0.26], "fig9 numbers", [f9["C_data_allowed_min"]], 0.01)
# literal presence of key strings in the compiled text
for s in ["22.5-fold","7.6-fold","2.9–5.9","145–192","27–53","44–51","1.1–3.7","3.8–19","0.96","3.1 times","30 700","5.6 ppm","2.8-fold","0.35","80.5","0.28","12.1-fold","7.7-fold","−0.31"]:
    rows.append((f"text contains '{s}'", [], "main.pdf", [], "ok" if re.search(re.escape(s).replace("–", "[\\s–\\x15]{0,2}"), txt) else "MISSING"))
bad = [r for r in rows if r[-1] != "ok"]
with open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "2026-10-13_P5_number_trace.md"), "w") as f:
    f.write("# P5 number trace (main text vs saved outputs), 2026-10-13\n\nRerun: `python3 2026-10-13_P5_number_trace.py` after recompiling `main.pdf` (needs pdftotext).\n\n| Claim | In text | Source | Source value | Status |\n|---|---|---|---|---|\n")
    for r in rows: f.write(f"| {r[0]} | {r[1]} | {r[2]} | {r[3]} | {r[4]} |\n")
    f.write(f"\n{len(rows)} checks, {len(bad)} flagged.\n")
print(len(rows), "checks;", len(bad), "flagged")
for r in bad: print(r)
