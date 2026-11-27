"""Figure 7 - Case B, (DTBM-SEGPHOS)CuH hydroboration with the HBpin adduct as reservoir (brief: P4 briefs, Fig. 7).

(a) published model (Table S7) vs raw data DS1 (Table S25): substrate/product (top) and catalyst species (bottom);
(b) TON_inf gain vs depth: band over 7 constant sets, S7 line, operating depth (filled) and optimum (open);
(c) DS1 batch: HBpin conversion vs time, published adduct / none / K x 0.1 / K x 10 (S7 lines, bands over sets);
(d) final TON vs Cu loading with and without the adduct (S7), crossover range over sets, experimental range.
Reads 03_calculations/03_literature_cases/caseB_cuh/out/{b6_*.csv, b5b_operating_point.csv, b5e_loading_scan.csv,
b5f_crossover_death_timing.csv, b5d_counterfactual_batch.csv}.
"""
from pathlib import Path
import csv
from collections import defaultdict

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from tonkit.plotting import style, C, ramp, W2, panel_label, log_axis, save, MUTED

ROOT = Path(__file__).resolve().parents[3]
B = ROOT / "03_calculations/03_literature_cases/caseB_cuh/out"
OUT = ROOT / "05_reports/figures"
rows = lambda n: list(csv.DictReader(open(B / n)))
f = lambda r, k: float(r[k])
num = {}
V = C["second"]
vl, vd = ramp(V, 3)[0], ramp(V, 3)[2]

style()
fig = plt.figure(figsize=(W2, 5.2))
g = fig.add_gridspec(2, 2, left=0.085, right=0.975, bottom=0.08, top=0.955, wspace=0.30, hspace=0.40)
ga = g[0, 0].subgridspec(2, 1, hspace=0.12, height_ratios=[1, 1])
a1, a2 = fig.add_subplot(ga[0]), None
a2 = fig.add_subplot(ga[1], sharex=a1)
b = fig.add_subplot(g[0, 1]); c = fig.add_subplot(g[1, 0]); d = fig.add_subplot(g[1, 1])

# ------------------------------------------------------------------ (a)
dat = rows("b6_ds1_data.csv"); mod = rows("b6_ds1_model.csv")
td = np.array([f(r, "t_s") for r in dat]) / 3600; tm = np.array([f(r, "t_s") for r in mod]) / 3600
step = max(1, len(td) // 40)
for key, mk, col, lab in (("cyclopentene", "CP", "black", "cyclopentene"), ("(cyclopentyl)Bpin", "P", C["grey"], "product")):
    a1.plot(td[::step], [f(r, key) for r in dat][::step], "o", ms=2.4, mfc="white", mec=col, mew=0.6)
    y = [f(r, mk) for r in mod]
    a1.plot(tm, y, color=col, lw=1.0)
    a1.annotate(lab, (tm[-1], y[-1]), xytext=(-2, 4 if mk == "P" else -5), textcoords="offset points",
                ha="right", va="bottom" if mk == "P" else "top", fontsize=8)
a1.set_ylabel("conc. (M)")
a1.set_ylim(0, 0.13)
plt.setp(a1.get_xticklabels(), visible=False)
for key, mk, col, lab in (("LCu(H2Bpin)", "R", V, r"L*Cu(H$_2$Bpin) ($\mathit{R}$)"),
                          ("LCu(cyclopentyl)", "LCuCp", C["first"], "L*Cu(alkyl)")):
    a2.plot(td[::step], [1e3 * f(r, key) for r in dat][::step], "o", ms=2.4, mfc="white", mec=col, mew=0.6)
    a2.plot(tm, [1e3 * f(r, mk) for r in mod], color=col, lw=1.0, label=lab)
a2.plot(tm, [1e3 * f(r, "LCuH") for r in mod], color=C["mixed"], lw=0.9, ls="--", label="L*CuH (model)")
a2.set_ylabel("conc. (mM)")
a2.set_xlabel(r"time (h)")
a2.legend(loc="upper right", fontsize=8, handlelength=1.3)
a2.set_xlim(0, tm[-1])
panel_label(a1, "a")
rep = [r for r in rows("../out/b2_reproduce.csv") if r["case"] == "cyclopentene DS1"] if (B / "b2_reproduce.csv").exists() else []
num["a_DS1_r2"] = {r["species"]: f(r, "r2") for r in rep}

# ------------------------------------------------------------------ (b)
gv = defaultdict(list)
for r in rows("b6_gain_vs_depth.csv"):
    gv[r["set"]].append((f(r, "D"), f(r, "gain"), f(r, "gain_nondecaying")))
sets = list(gv)
D = np.array([x[0] for x in gv[sets[0]]])
G = np.array([[x[1] for x in gv[s]] for s in sets])
b.fill_between(D, G.min(0), G.max(0), color=V, alpha=0.18, lw=0, label="7 constant sets")
s7 = np.array(gv["S7"])
b.plot(D, s7[:, 1], color=V, lw=1.0, label="dataset-1 constants")
b.plot(D, s7[:, 2], color="black", lw=0.7, ls=(0, (1, 1.5)), label="non-decaying adduct")
op = rows("b5b_operating_point.csv")
b.plot([f(r, "D_operating") for r in op], [f(r, "gain_operating") for r in op], "o", ms=3.2, color=V,
       mec="black", mew=0.4, label="operating depth", zorder=4)
b.plot([f(r, "D_star") for r in op], [f(r, "gain_max") for r in op], "o", ms=3.2, mfc="white", mec=V, mew=0.7,
       label="optimum depth", zorder=4)
Dop = [f(r, "D_operating") for r in op]; Dst = [f(r, "D_star") for r in op]
b.axvspan(min(Dop), max(Dop), color="#dddddd", lw=0, zorder=0)
b.axhline(1, color="#999999", lw=0.5)
# P6 revision: the gain is 1 at D = 1 by definition; the curve starts just above D = 1 where it has already dropped
b.plot([1.0], [1.0], "s", ms=3.0, color=V, mec="black", mew=0.4, zorder=5, clip_on=False)
log_axis(b, "x", 1, 1e4); log_axis(b, "y", 0.5, 300)
b.set_xlabel(r"reservoir depth, $\mathit{D}$ = 1 + $\mathit{K}$[HBpin]$\mathit{f}_X$")
b.set_ylabel(r"TON$_\infty$ gain")
b.legend(loc="upper right", bbox_to_anchor=(1.0, 0.86), fontsize=8, frameon=True, facecolor="white", edgecolor="none", framealpha=1)
ratio = [x / y for x, y in zip(Dop, Dst)]
num["b"] = dict(D_operating=[min(Dop), max(Dop)], D_star=[min(Dst), max(Dst)], ratio=[min(ratio), max(ratio)],
                gain_operating=[min(f(r, "gain_operating") for r in op), max(f(r, "gain_operating") for r in op)],
                gain_max=[min(f(r, "gain_max") for r in op), max(f(r, "gain_max") for r in op)])
panel_label(b, "b")

# ------------------------------------------------------------------ (c)
bt = defaultdict(lambda: defaultdict(list))
for r in rows("b6_batch_timeseries.csv"):
    bt[r["case"]][r["set"]].append((f(r, "t_s"), f(r, "conv")))
spec = [("no adduct", "black", "--", "no adduct"), ("K x 0.1", vl, "-", r"$\mathit{K}$ / 10"),
        ("published", V, "-", "published adduct"), ("K x 10", vd, "-", r"$\mathit{K}$ × 10")]
for case, col, ls, lab in spec:
    arr = np.array([[y for _, y in bt[case][s]] for s in bt[case]])
    t = np.array([x for x, _ in bt[case]["S7"]]) / 3600
    c.fill_between(t, 100 * arr.min(0), 100 * arr.max(0), color=col, alpha=0.15, lw=0)
    y = 100 * np.array([y for _, y in bt[case]["S7"]])
    c.plot(t, y, color=col, ls=ls, lw=1.0)
    lx, ly, ha = {"no adduct": (9.9, 54, "right"), "K x 0.1": (1.05, 87, "left"),
                  "published": (4.4, 86, "left"), "K x 10": (9.9, 19.5, "right")}[case]
    c.text(lx, ly, lab, ha=ha, va="bottom", fontsize=8)
c.set_xlim(0, 10); c.set_ylim(0, 105)
c.set_xlabel("time (h)")
c.set_ylabel("HBpin conversion (%)")
cf = rows("b5d_counterfactual_batch.csv")
num["c"] = {case: {r["set"]: dict(conv10h=f(r, "conv10h"), t90_h=f(r, "t90_h")) for r in cf if r["case"] == key}
            for case, key in (("published", "published"), ("no adduct", "no reservoir (k1 = 0)"),
                              ("K x 0.1", "K x 0.1"), ("K x 10", "K x 10"))}
c.text(0.98, 0.72, "lines: dataset-1 constants;\nbands: 7 constant sets", transform=c.transAxes, ha="right", va="top", fontsize=8,
       color=MUTED)
panel_label(c, "c")

# ------------------------------------------------------------------ (d)
le = rows("b5e_loading_scan.csv")
cx = [f(r, "c_cross_mM") for r in rows("b5f_crossover_death_timing.csv")]
d.axvspan(min(cx), max(cx), color="#dddddd", lw=0, zorder=0)
d.axvspan(3.8, 10.5, color=V, alpha=0.10, lw=0, zorder=0)
d.text(np.sqrt(min(cx) * max(cx)), 2.2e4, "TON$_\\infty$\ncrossover", ha="center", va="center", fontsize=8, color=MUTED)
d.text(6.2, 2.2e4, "reported\nruns", ha="center", fontsize=8, color=MUTED, va="center")
for ks, col, lab in (("0.0", "black", "no adduct"), ("1.0", V, "published adduct")):
    pts = np.array([(1e3 * f(r, "c0"), f(r, "TONend")) for r in le if r["K_scale"] == ks])
    d.plot(pts[:, 0], pts[:, 1], "-o", color=col, ms=2.6, mfc="white", mec=col, mew=0.6, lw=1.0, label=lab)
cc = np.array(sorted({1e3 * f(r, "c0") for r in le}))
hb0 = float(le[0]["cap"]) * float(le[0]["c0"])
d.plot(cc, hb0 / (cc * 1e-3), color="#999999", lw=0.6, ls=(0, (1, 1.5)))
d.text(0.012, hb0 / 1.2e-5 * 0.45, "cap [HBpin]$_0$/$\\mathit{c}_0$", fontsize=8, color=MUTED, rotation=-31)
log_axis(d, "x", 0.008, 12); log_axis(d, "y", 2, 5e4)
d.set_xlabel(r"Cu loading, $\mathit{c}_0$ (mM)")
d.set_ylabel("TON after 1000 h (batch)")
d.legend(loc="lower left", fontsize=8)
lowS7 = [f(r, "TONend") for r in le if r["K_scale"] == "1.0"][0]
num["d"] = dict(crossover_mM=[min(cx), max(cx)], TON_floor_with_adduct_lowload=lowS7,
                TON_no_adduct_at_0p01mM=[f(r, "TONend") for r in le if r["K_scale"] == "0.0"][0])
panel_label(d, "d")

save(fig, OUT, "fig7_caseB_cuh", num)
print(num)
