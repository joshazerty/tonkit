"""Figure 8 - the loading diagnostic (brief: P4 briefs, Fig. 8). Double column, 1 x 3.

(a) master curve s(x), x = k_d2 f_X c0 / (k_d1 D), all depths collapsed (P2 sweep S2), with the cases placed at
    their scaled loading: B without the adduct (rho of each constant set), F at 1 and 50 ppm, A at 100 nM;
(b) Case F (Nascimento 2019, Ru-CAAC nG(C1)): TON vs Ru loading, mixed-order fit and predicted reservoir gain;
(c) false slopes: conversion capping when deactivation competes with substrate binding (closed form + ODE points),
    with the -1/2 traps (dimeric resting state, depleted co-component) marked.
(b) inputs checked 2026-10-14 against the Nascimento 2019 SI PDF (01_literature/si/; caseF_metathesis/f2_si_check.py):
Table S1 TONs, conditions, ppm and TON definitions all as used; exact charges move the D = 10 gain by -0.9 %.
Reads p2_sweeps/outputs/s2_loading.csv, caseB_cuh/out/b5b_operating_point.csv, caseF_metathesis/out/f1_loading.json,
caseA_feTAML/out/a1_checks.json, p1_theory/outputs/t8_loading_diagnostic.txt.
"""
from pathlib import Path
import csv, json, re

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from tonkit.plotting import style, C, ramp, W2, panel_label, log_axis, save, MUTED

ROOT = Path(__file__).resolve().parents[3]
CALC = ROOT / "03_calculations"
OUT = ROOT / "05_reports/figures"
num = {}

style()
fig = plt.figure(figsize=(W2, 3.0))
g = fig.add_gridspec(1, 3, left=0.075, right=0.985, bottom=0.16, top=0.91, wspace=0.42)
a, b, c = (fig.add_subplot(g[0, i]) for i in range(3))

# ------------------------------------------------------------------ (a) master curve
s2 = list(csv.DictReader(open(CALC / "02_toy_network_sweeps/p2_sweeps/outputs/s2_loading.csv")))
x = np.array([float(r["u_over_D"]) for r in s2]); s = np.array([float(r["s_TON_inf"]) for r in s2])
o = np.argsort(x)
a.plot(x[o], s[o], "o", ms=1.8, color="#bbbbbb", zorder=1)
xx = np.logspace(-4, 10, 300)
s_cf = -1 + np.log1p(xx) ** -1 * xx / (1 + xx)   # s(u) = -1 + u / ((1+u) ln(1+u)) for the fast reservoir
a.plot(xx, s_cf, color="black", lw=1.0, zorder=2)
op = list(csv.DictReader(open(CALC / "03_literature_cases/caseB_cuh/out/b5b_operating_point.csv")))
rhoB = [float(r["rho"]) for r in op]; sB = [float(r["slope_noRes"]) for r in op]
a.plot(rhoB, sB, "o", ms=3.4, color=C["second"], mec="black", mew=0.4, zorder=4)
a.text(3e6, -0.875, "CuH, no adduct", ha="center", va="bottom", fontsize=8)
sBop = [float(r["slope_engine"]) for r in op]

f1 = json.load(open(CALC / "03_literature_cases/caseF_metathesis/out/f1_loading.json"))
uF = [f1["fit"]["u_at_1ppm"], f1["fit"]["u_at_50ppm"]]; sF = [f1["local_slope"]["1 ppm"], f1["local_slope"]["50 ppm"]]
a.plot(uF, sF, "s", ms=3.4, mfc="white", mec=C["second"], mew=0.8, zorder=4)
for u_, s_, lab in zip(uF, sF, ("Ru-CAAC, 1 ppm", "Ru-CAAC, 50 ppm")):
    a.annotate(lab, (u_, s_), xytext=(5, 3 if "1 ppm" in lab else 0), textcoords="offset points", fontsize=8,
               va="bottom" if "1 ppm" in lab else "center")
a1 = json.load(open(CALC / "03_literature_cases/caseA_feTAML/out/a1_checks.json"))
rhoA = [r for r in a1["bimolecular_share"] if r["H2O2_M"] == 0.001 and r["NT7_M"] == 1e-7][0]["rho"]
sA = -1 + rhoA / ((1 + rhoA) * np.log1p(rhoA))
a.plot([rhoA], [sA], "D", ms=3.2, mfc="white", mec=C["mixed"], mew=0.8, zorder=4)
a.annotate("Fe-TAML, 100 nM (model)", (rhoA, sA), xytext=(6, 0), textcoords="offset points", ha="left", va="center", fontsize=8)
a.axhline(0, color="#999999", lw=0.5); a.axhline(-1, color="#999999", lw=0.5)
a.text(1e10, -0.66, r"$\mathit{s}$ → −1: gain" + "\n" + r"up to $\mathit{D}$", fontsize=8, color=MUTED, va="top", ha="right")
log_axis(a, "x", 1e-4, 1e10, every=3)
a.set_ylim(-1.05, 0.05)
a.set_xlabel(r"scaled loading, $\mathit{k}_\mathrm{d2}\mathit{f}_X\mathit{c}_0/(\mathit{k}_\mathrm{d1}\mathit{D})$")
a.set_ylabel(r"loading slope, d ln TON$_\infty$ / d ln $\mathit{c}_0$")
num["a"] = dict(B_rho=[min(rhoB), max(rhoB)], B_slope_noRes=[min(sB), max(sB)], B_slope_operating=[min(sBop), max(sBop)],
                F_u=uF, F_slope=sF, A_rho=rhoA, A_slope=float(sA),
                collapse_max_dev_vs_cf=float(np.max(np.abs(s - (-1 + x / ((1 + x) * np.log1p(x)))))))
panel_label(a, "a", dx=-0.40)

# ------------------------------------------------------------------ (b) Case F
tau1, cstar, S0 = f1["fit"]["tau1"], f1["fit"]["c_star_M"], f1["S0_M"]
ppm = np.logspace(-1, np.log10(3000), 200)
u = ppm * 1e-6 * S0 / cstar
ton = lambda u, D=1.0: tau1 * np.log1p(u / D) / (u / D)
b.plot(ppm, 1e6 / ppm, color="#999999", lw=0.6, ls=(0, (1, 1.5)))
b.text(6, 1e6 / 6 * 1.5, r"cap $\mathit{S}_0/\mathit{c}_0$", fontsize=8, color=MUTED, rotation=-47, ha="center")
b.plot(ppm, ton(u), color="black", lw=1.0, label="mixed-order fit")
cols = ramp(C["second"], 2)
for D, col in zip((10, 100), cols):
    b.plot(ppm, ton(u, D), color=col, lw=1.0, ls="--", label=rf"predicted, $\mathit{{D}}$ = {D}")
pp = [1, 50]
b.plot(pp, [f1["TON_inf_corrected"]["nG(C1)"][str(p)] for p in pp], "o", ms=3.6, color="black", label="data, cap-corrected", zorder=4)
b.plot(pp, [f1["data"]["nG(C1)"][str(p)] for p in pp], "x", ms=3.6, color="black", mew=0.8, label="data, as reported", zorder=4)
g50 = f1["reservoir_gain"]["50 ppm"]["D=10"]
u50 = 50e-6 * S0 / cstar
b.annotate("", xy=(50, ton(u50, 10)), xytext=(50, ton(u50)), arrowprops=dict(arrowstyle="-|>", lw=0.6, color="black",
           mutation_scale=5, shrinkA=3, shrinkB=1))
b.annotate(f"$\\mathit{{D}}$ = 10 at 50 ppm:\n×{g50:.1f}", xy=(52, np.sqrt(ton(u50) * ton(u50, 10))), xytext=(2.8e3, 4e5),
           fontsize=8, ha="right", va="center", arrowprops=dict(arrowstyle="-", lw=0.4, color=MUTED, shrinkA=2, shrinkB=2))
log_axis(b, "x", 0.1, 3000); log_axis(b, "y", 1e2, 2e6)
b.set_xlabel("Ru loading (ppm)")
b.set_ylabel(r"TON$_\infty$ (styrene per Ru)")
b.legend(loc="lower left", fontsize=8, handlelength=1.5)
num["b"] = dict(tau1=tau1, c_star_M=cstar, gain_50ppm_D10=g50, ceiling_50ppm=f1["reservoir_gain"]["50 ppm"]["ceiling (D -> inf)"],
                checked="2026-10-14 against the Nascimento 2019 SI PDF; gain with exact charges 2.76 (f2_si_check.json)")
panel_label(b, "b", dx=-0.40)

# ------------------------------------------------------------------ (c) false slopes
X = np.linspace(0.005, 0.99, 300)
c.plot(100 * X, -1 - (1 - X) * np.log(1 - X) / X, color=C["first"], lw=1.0,
       label="competes with S binding")
txt = (CALC / "01_analytic_derivations/p1_theory/outputs/t8_loading_diagnostic.txt").read_text()
pts = [(float(m.group(1)), float(m.group(2))) for m in
       re.finditer(r"final conversion ([0-9.]+): apparent slope ODE ([+-][0-9.]+)", txt)]
c.plot([100 * p[0] for p in pts], [p[1] for p in pts], "o", ms=3.0, mfc="white", mec=C["first"], mew=0.7,
       label="kinetic model")
c.plot([0, 100], [0, 0], color="black", lw=0.9, ls="--", label=r"independent of [S]")
c.axhline(-0.5, color="#999999", lw=0.5)
c.text(2, -0.53, "−1/2: dimeric resting\nstate or depleted\nco-component", fontsize=8, color=MUTED, va="top", ha="left")
c.set_xlim(0, 100); c.set_ylim(-1.05, 0.08)
c.set_xlabel("final conversion (%)")
c.set_ylabel("apparent loading slope (true: 0)")
c.legend(loc="lower left", fontsize=8)
num["c"] = {f"{100*p[0]:.0f}%": p[1] for p in pts}
panel_label(c, "c", dx=-0.40)

save(fig, OUT, "fig8_diagnostic", num)
print(num)
