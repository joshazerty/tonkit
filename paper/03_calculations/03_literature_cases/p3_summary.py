"""P3 summary: collect the headline numbers of every case and draw the regime map (candidate Fig. 8 / SI S4).

Regime map: x = rho = second-order / first-order death ratio of the free pool at the operating loading
(u = c0/c*); y = TON gain. Grey curve: ceiling of a fast, non-decaying reservoir, rho/ln(1+rho) (T3).
Cases: B (HBpin reservoir decays: realised and optimal gains far below the ceiling), F (nG(C1) at 1 and 50 ppm,
from the loading data alone), A (NT7 at 10 and 100 nM), C (first order: gain 1 at any depth, engine),
E (external clock: a reservoir lowers TON; shown at D = 10).
"""
import csv, json, os
import numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt

H = os.path.dirname(os.path.abspath(__file__))
J = lambda p: json.load(open(os.path.join(H, p)))
S = {}
# B
b5 = list(csv.DictReader(open(os.path.join(H, "caseB_cuh/out/b5b_operating_point.csv"))))
b5f = list(csv.DictReader(open(os.path.join(H, "caseB_cuh/out/b5f_crossover_death_timing.csv"))))
b2 = list(csv.DictReader(open(os.path.join(H, "caseB_cuh/out/b2_reproduce.csv"))))
b3 = J("caseB_cuh/out/b3_global_fit.json"); b1 = J("caseB_cuh/out/b1_factor2.json"); b4 = J("caseB_cuh/out/b4_trends.json")
own = [r for r in b2 if r["case"].startswith("cyclopentene") and r["n"] != "0"]
S["B"] = dict(
    factor2=dict(a_fit=b1["dataset1_X0_fixed_a"], kdim_S17=b1["S17"]["kdim"], verdict="event convention: k_d2 = 2 k_dim"),
    reproduction_DS1_5=dict(min_r2=min(float(r["r2"]) for r in own), max_rmse_over_noise=max(float(r["rmse_over_noise"]) for r in own),
                            substrate_product_min_r2=min(float(r["r2"]) for r in own if r["species"] in ("cyclopentene", "(cyclopentyl)Bpin"))),
    single_set=b3["summary"], S13=dict(published_ssr=b3["table_S13"]["published_ssr"], refit_ssr=b3["table_S13"]["refit_ssr"]),
    fig9B=b4["fig9B"], fig11B=b4["fig11B"],
    operating=[{k: (float(v) if k != "set" else v) for k, v in r.items() if k in ("set", "D_operating", "D_star", "gain_operating", "gain_max", "slope_engine", "slope_noRes", "rho")} for r in b5],
    crossover=[{k: (float(v) if k != "set" else v) for k, v in r.items() if k in ("set", "c_cross_mM", "TON_floor_lowload")} for r in b5f])
# C
c1 = J("caseC_ath/out/c1_reproduce.json"); c2 = J("caseC_ath/out/c2_reservoir.json")
S["C"] = dict(rebuild=c1["a_rebuild"], printed=c1["a_printed_constants"],
              fits=[{k: f[k] for k in f if k not in ("pred_conv", "pred_hydride")} for f in c1["b_fits"]],
              batch=c2["batch_summary"], loading_slope=c2["loading_slope"],
              law_of_N_max_L1=max(r["L1_vs_1equiv"] for r in c2["law_of_N"]))
# F, A, E
S["F"] = J("caseF_metathesis/out/f1_loading.json")
S["A"] = J("caseA_feTAML/out/a1_checks.json")
S["E"] = J("caseE_pdgphos/out/e1_reichert_m2.json")
# audit additions (second session, 2026-10-13)
c4 = J("caseC_ath/out/c4_judge.json"); c5 = J("caseC_ath/out/c5_profile.json")
S["C"]["dense_data_judgement"] = dict(
    n_points=c4["n_points"], collapse_test=c4["collapse_test"], best_by_AIC=c4["best_by_AIC"],
    fits={n: {k: f[k] for k in ("chi2", "N", "k", "dAIC", "rmse_conv_pct", "rmse_hydride_mM", "TON_ratio_40_vs_1")} for n, f in c4["fits"].items()},
    max_TON_loss_allowed_40equiv=c5["max_TON_loss_allowed_40equiv"], s2=c5["s2"])
S["D"] = J("caseD_boomerang/out/d1_bates.json")
S["E"]["fig2A_judgement"] = J("caseE_pdgphos/out/e3_judge.json")
S["B"]["depth_ratio_per_set"] = {r["set"]: r["D_operating"] / r["D_star"] for r in S["B"]["operating"]}
json.dump(S, open(os.path.join(H, "p3_summary.json"), "w"), indent=1, default=float)

# ---------------------------------------------------------------- regime map
fig, ax = plt.subplots(figsize=(7, 4.8))
rr = np.geomspace(1e-3, 1e9, 400)
ax.loglog(rr, rr / np.log1p(rr), color="0.6", lw=2, label="ceiling, fast non-decaying reservoir: rho/ln(1+rho)")
# F
f = S["F"]["fit"]; u1 = f["u_at_1ppm"]
for lab, u in [("F nG(C1) 1 ppm", u1), ("F nG(C1) 50 ppm", 50 * u1)]:
    ax.plot(u, u / np.log1p(u), "s", color="C2"); ax.annotate(lab, (u, u / np.log1p(u)), xytext=(5, -10), textcoords="offset points", fontsize=7)
# A
for lab, key in [("A NT7 10 nM", "10 nM"), ("A NT7 100 nM", "100 nM")]:
    g = S["A"]["reservoir_ceiling"][key]
    from scipy.optimize import brentq
    rho = brentq(lambda x: x / np.log1p(x) - g, 1e-6, 1e3)
    ax.plot(rho, g, "^", color="C1"); ax.annotate(lab, (rho, g), xytext=(-20, -16) if "10 nM" in lab else (5, 6), textcoords="offset points", fontsize=7)
# B: realised (operating depth) and best decaying-reservoir gain, at their rho
for r in S["B"]["operating"]:
    if r["set"] in ("S7", "global refit"):
        ax.plot(r["rho"], r["gain_operating"], "o", color="C3")
        ax.plot(r["rho"], r["gain_max"], "o", mfc="none", color="C3")
        ax.annotate(f"B {r['set']}", (r["rho"], r["gain_max"]), xytext=(8, -3) if r["set"] == "S7" else (-62, 2), textcoords="offset points", fontsize=7)
ax.annotate("B: filled = operating depth, open = optimum D*", (1e7, 1.4), xytext=(-170, -18), textcoords="offset points", fontsize=7)
# C: first order
ax.plot(1e-3, 1.0, "D", color="C0"); ax.annotate("C ATH model (first order): gain 1 at every depth", (1e-3, 1.0), xytext=(0, 22), textcoords="offset points", fontsize=7)
# D: Bates 2014, measured catalyst-limited TON with / without the reservoir (A run still converging at 4 h)
dr = S["D"]["TON_ratio_4h"]
ax.plot(1.6e-3, dr, "P", color="C9"); ax.annotate(f"D boomerang (measured, 4 h): {dr:.2f}, time x{S['D']['time_stretch_at_noA_1h_conversion']:.0f}", (1.6e-3, dr), xytext=(-8, -26), textcoords="offset points", fontsize=7)
# E: external clock, D = 10 -> TON ratio
e = [r for r in S["E"]["reservoir_fixed_substrates_trace_Pd"] if r["D"] == 10][0]["TON_ratio"]
ax.plot(1e-3, e, "v", color="C4"); ax.annotate("E Pd-GPhos (external clock): D = 10 costs TON", (1e-3, e), xytext=(5, -14), textcoords="offset points", fontsize=7)
ax.set_xlabel("rho = second-order / first-order death of the free pool at the operating loading")
ax.set_ylabel("TON gain from a reservoir"); ax.set_ylim(0.1, 1e3); ax.legend(fontsize=7, loc="upper left")
ax.set_title("P3 cases on the regime map", fontsize=10)
fig.tight_layout(); fig.savefig(os.path.join(H, "p3_regime_map.png"), dpi=140); fig.savefig(os.path.join(H, "p3_regime_map.pdf")); plt.close(fig)
print("written p3_summary.json, p3_regime_map.png")
