"""Figure 3 - the order rule (brief: 05_reports/figures/2026-10-13_P4_figure_briefs.md, Fig. 3).

(a) TON gain vs depth D for (n_p, n_d) = (1,1), (1,1+2), (2,1), (2,2): engine points, closed-form lines;
(b) TON_inf vs c0 for four depths; (c) the same against c0/D: one curve (reservoir = dilution);
(d) decaying reservoir at rho = 1e3: gain vs D for k_dR/(k_d1 f_X) = 0, 1, 10, 100, optima marked.
Reads 03_calculations/02_toy_network_sweeps/p2_sweeps/outputs/{s1_order_matrix,s2_loading,s4b_decaying_reservoir}.csv;
dense closed-form curves from tonkit.closed_forms (the same functions the sweeps were checked against).
"""
from pathlib import Path
import csv
from collections import defaultdict

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from tonkit import closed_forms as cf
from tonkit.plotting import style, C, ramp, W2, panel_label, log_axis, save, MUTED

ROOT = Path(__file__).resolve().parents[3]
SW = ROOT / "03_calculations/02_toy_network_sweeps/p2_sweeps/outputs"
OUT = ROOT / "05_reports/figures"


def rows(name):
    return list(csv.DictReader(open(SW / name)))


style()
fig = plt.figure(figsize=(W2, 5.0))
gs = fig.add_gridspec(2, 2, left=0.085, right=0.975, bottom=0.085, top=0.955, wspace=0.30, hspace=0.40)
ax = [fig.add_subplot(gs[i, j]) for i in range(2) for j in range(2)]
num = {}

# ------------------------------------------------------------------ (a)
a = ax[0]
s1 = defaultdict(list)
for r in rows("s1_order_matrix.csv"):
    s1[r["case"]].append((float(r["D"]), float(r["gain_ode"]), float(r["gain_closed"])))
spec = {  # case: (colour, label, marker fill)
    "C12m": (C["mixed"], r"$\mathit{n}_\mathrm{p}$ = 1, $\mathit{n}_\mathrm{d}$ = 1 + 2 (mixed)", "white"),
    "C22": (C["grey"], r"$\mathit{n}_\mathrm{p}$ = $\mathit{n}_\mathrm{d}$ = 2", "x"),
    "C11": (C["first"], r"$\mathit{n}_\mathrm{p}$ = $\mathit{n}_\mathrm{d}$ = 1", "white"),
    "C21": ("#000000", r"$\mathit{n}_\mathrm{p}$ = 2, $\mathit{n}_\mathrm{d}$ = 1", "white"),
}
Dd = np.logspace(0, 5, 200)
a.plot(Dd, Dd, color="black", lw=0.6, ls=(0, (1, 1.6)))
a.text(2.2e2, 2.2e2 * 1.9, r"$\mathit{D}^{\,+1}$", fontsize=8, ha="center", rotation=0)
rho = 1e3
ceil = rho / np.log1p(rho)
a.axhline(ceil, color="#999999", lw=0.5, ls="--")
a.text(1.0, ceil * 1.3, r"ceiling $\rho$/ln(1 + $\rho$)", fontsize=8, ha="left", color=MUTED)
for case, (col, lab, fc) in spec.items():
    d = np.array(sorted(s1[case]))
    if fc == "x":
        a.plot(d[:, 0], d[:, 1], "x", ms=3.6, color=col, mew=0.7, zorder=4, label=lab)
        continue
    a.plot(d[:, 0], d[:, 2], color=col, lw=1.0, zorder=2)
    a.plot(d[:, 0], d[:, 1], "o", ms=3.2, mfc=fc, mec=col, mew=0.7, zorder=3, label=lab)
num["a_mixed_gain_at_D1e5"] = float(sorted(s1["C12m"])[-1][1])
num["a_mixed_ceiling"] = ceil
num["a_C21_gain_at_D1e5"] = float(sorted(s1["C21"])[-1][1])
log_axis(a, "x", 0.8, 1.3e5)
log_axis(a, "y", 0.6e-5, 3e4)
a.set_xlabel(r"reservoir depth, $\mathit{D}$")
a.set_ylabel(r"TON$_\infty$ gain")
a.text(1e4, 50, r"$\mathit{n}_\mathrm{p}$ = 1, $\mathit{n}_\mathrm{d}$ = 1 + 2", color=C["mixed"], fontsize=8, ha="center", va="top")
a.text(1e4, 1.7, r"$\mathit{n}_\mathrm{p}$ = $\mathit{n}_\mathrm{d}$ = 1 (o) or 2 (×)", color=C["first"], fontsize=8, ha="center", va="bottom")
a.text(2.5, 3e-5, r"$\mathit{n}_\mathrm{p}$ = 2, $\mathit{n}_\mathrm{d}$ = 1", color="black", fontsize=8, ha="left", va="center")
panel_label(a, "a")

# ------------------------------------------------------------------ (b), (c)
s2 = defaultdict(list)
for r in rows("s2_loading.csv"):
    s2[int(float(r["K_R"]))].append((float(r["c0"]), float(r["D"]), float(r["TON_inf"]), float(r["TON_inf_cf"])))
Ks = sorted(s2)
cols = [C["none"]] + ramp(C["mixed"], len(Ks) - 1)
b, c = ax[1], ax[2]
for i, K in enumerate(Ks):
    d = np.array(sorted(s2[K]))
    D = d[0, 1]
    lab = r"$\mathit{D}$ = 1" if K == 0 else (rf"$\mathit{{D}}$ = {D:.0f}")
    b.plot(d[:, 0], d[:, 2], color=cols[i], lw=1.0, label=lab)
    c.plot(d[:, 0] / D, d[:, 2], "o" if K else "-", color=cols[i], ms=2.6 if K else None,
           mfc="white" if K else None, mec=cols[i] if K else None, mew=0.6, lw=1.0, label=lab,
           zorder=3 - i * 0.1 if K else 1)
for axx in (b, c):
    log_axis(axx, "y", 0.05, 3e5)
b.set_xscale("log"); log_axis(b, "x", 1e-9, 0.15, every=2)
c.set_xscale("log"); log_axis(c, "x", 1e-13, 0.15, every=3)
b.set_xlabel(r"catalyst loading, $\mathit{c}_0$ (M)")
c.set_xlabel(r"$\mathit{c}_0/\mathit{D}$ (M)")
b.set_ylabel(r"TON$_\infty$")
c.set_ylabel(r"TON$_\infty$")
b.legend(loc="lower left", title="mixed-order deactivation", title_fontsize=8)
c.text(0.04, 0.06, "every depth falls on the $\mathit{D}$ = 1 curve:\na reservoir of depth $\mathit{D}$ acts as $\mathit{D}$-fold dilution",
       transform=c.transAxes, fontsize=8, va="bottom")
# collapse error
dev = []
base = np.array(sorted(s2[0]))
for K in Ks[1:]:
    d = np.array(sorted(s2[K]))
    x = d[:, 0] / d[0, 1]
    inside = (x >= base[0, 0]) & (x <= base[-1, 0])
    ref = np.exp(np.interp(np.log(x[inside]), np.log(base[:, 0]), np.log(base[:, 2])))
    dev.append(np.max(np.abs(d[inside, 2] / ref - 1)))
num["bc_collapse_max_rel_dev_interp"] = float(max(dev))
num["bc_depths"] = {K: float(np.array(sorted(s2[K]))[0, 1]) for K in Ks}
panel_label(b, "b"); panel_label(c, "c")

# ------------------------------------------------------------------ (d)
d_ax = ax[3]
s4 = defaultdict(list)
for r in rows("s4b_decaying_reservoir.csv"):
    if float(r["rho"]) == 1e3:
        s4[float(r["ratio"])].append((float(r["D"]), float(r["TON_ode"]), float(r["TON_closed"])))
ratios = [0.0, 1.0, 10.0, 100.0]
cols4 = [C["none"]] + ramp(C["mixed"], 3, light=0.55)[::-1]  # black = no decay
kP, kd1, c0 = 1.0, 1e-5, 1e-3
kd2 = rho * kd1 / c0
Dd = np.logspace(0, 4.05, 300)
num["d"] = {}
for i, q in enumerate(ratios):
    pts = np.array(sorted(s4[q]))
    t0 = pts[0, 1]
    kdR = q * kd1
    g = np.array([cf.ton_inf_mixed(kP, kd1, kd2, c0, D=D, kdR=kdR) for D in Dd])
    g /= cf.ton_inf_mixed(kP, kd1, kd2, c0, D=1.0, kdR=kdR)
    lab = "no decay" if q == 0 else rf"$\mathit{{k}}_\mathrm{{dR}}$ = {q:g} $\tilde{{\mathit{{k}}}}_\mathrm{{d1}}$"
    d_ax.plot(Dd, g, color=cols4[i], lw=1.0, label=lab)
    d_ax.plot(pts[:, 0], pts[:, 1] / t0, "o", ms=2.6, mfc="white", mec=cols4[i], mew=0.6)
    entry = {"gain_max_grid_ode": float(np.max(pts[:, 1] / t0))}
    if q > 0:
        Dopt = cf.D_opt_decaying(kP, kd1, kd2, c0, kdR)
        Dopt = float(Dopt[0] if isinstance(Dopt, tuple) else Dopt)
        if Dopt > 1.0001:
            gopt = cf.ton_inf_mixed(kP, kd1, kd2, c0, D=Dopt, kdR=kdR) / cf.ton_inf_mixed(kP, kd1, kd2, c0, D=1, kdR=kdR)
            d_ax.plot([Dopt], [gopt], "D", ms=3.6, mfc="white", mec="black", mew=0.7, zorder=5)
            entry.update(D_opt_closed=Dopt, gain_opt_closed=float(gopt))
    num["d"][q] = entry
log_axis(d_ax, "x", 0.8, 1.3e4)
log_axis(d_ax, "y", 0.3, 300)
d_ax.axhline(1, color="#999999", lw=0.5)
d_ax.set_xlabel(r"reservoir depth, $\mathit{D}$")
d_ax.set_ylabel(r"TON$_\infty$ gain")
d_ax.legend(loc="upper left", title=r"reservoir decays, $\rho$ = $10^3$", title_fontsize=8)
d_ax.plot([], [], "D", ms=3.6, mfc="white", mec="black", mew=0.7, label="optimum depth")
d_ax.legend(loc="lower right", bbox_to_anchor=(1.0, 0.14))
panel_label(d_ax, "d")

save(fig, OUT, "fig3_order_rule", num)
print(num)
