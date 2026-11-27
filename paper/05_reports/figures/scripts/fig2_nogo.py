"""Figure 2 - the no-go theorem (brief: 05_reports/figures/2026-10-13_P4_figure_briefs.md, Fig. 2).

(a) excursion picture (vector, drawn here); (b) P(N >= n), first-order death, K_R = 0-1000;
(c) lifetime survival, same runs; (d) second-order death (rho = 30): the distribution shifts.
Reads only 03_calculations/02_toy_network_sweeps/p2_gillespie/{p2_gillespie_samples.npz, p2_gillespie_summary.csv}.
"""
from pathlib import Path
import csv

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import FancyArrowPatch, Circle

from tonkit.plotting import style, C, ramp, W2, panel_label, log_axis, save, MUTED

ROOT = Path(__file__).resolve().parents[3]
G = ROOT / "03_calculations/02_toy_network_sweeps/p2_gillespie"
OUT = ROOT / "05_reports/figures"
S = np.load(G / "p2_gillespie_samples.npz")
summ = list(csv.DictReader(open(G / "p2_gillespie_summary.csv")))
exact_mean = float([r for r in summ if r["part"] == "A2"][0]["exact_mean_N"])

style()
fig = plt.figure(figsize=(W2, 5.0))
gs = fig.add_gridspec(2, 2, left=0.085, right=0.985, bottom=0.085, top=0.955, wspace=0.30, hspace=0.38)
ax_a, ax_b = fig.add_subplot(gs[0, 0]), fig.add_subplot(gs[0, 1])
ax_c, ax_d = fig.add_subplot(gs[1, 0]), fig.add_subplot(gs[1, 1])


def ccdf(x):
    x = np.sort(np.asarray(x, float))
    return x, 1.0 - np.arange(len(x)) / len(x)


# ---------------------------------------------------------------- (a) excursion picture
a = ax_a
a.set_xlim(0.2, 9.4); a.set_ylim(-0.4, 6.4); a.set_aspect("equal"); a.axis("off")
cx, cy, r = 3.6, 3.3, 1.75
angles = {"a": 90, "I2": -30, "I3": 210}
pos = {k: (cx + r * np.cos(np.radians(v)), cy + r * np.sin(np.radians(v))) for k, v in angles.items()}


def node(xy, text, ec="black", fc="white", rad=0.5, fs=8, ls="-"):
    a.add_patch(Circle(xy, rad, fc=fc, ec=ec, lw=0.8, ls=ls, zorder=3))
    a.text(*xy, text, ha="center", va="center", fontsize=fs, zorder=4)


def arrow(p, q, color="black", rad=0.0, lw=0.8, shrink=13, style="-|>", ls="-"):
    a.add_patch(FancyArrowPatch(p, q, connectionstyle=f"arc3,rad={rad}", arrowstyle=style,
                                mutation_scale=6, lw=lw, color=color, shrinkA=shrink, shrinkB=shrink,
                                ls=ls, zorder=2))


node(pos["a"], r"$\mathit{a}$")
node(pos["I2"], r"$\mathit{X}$")
node(pos["I3"], r"$\mathit{I}$")
arrow(pos["a"], pos["I2"], rad=-0.35)
arrow(pos["I2"], pos["I3"], rad=-0.35)
arrow(pos["I3"], pos["a"], rad=-0.35)
a.text(cx, cy, "turnover\ncycle", ha="center", va="center", fontsize=8, color=MUTED)
# product release on I3 -> a step
mid = (cx + 1.55 * np.cos(np.radians(150)), cy + 1.55 * np.sin(np.radians(150)))
a.annotate("P", xy=mid, xytext=(mid[0] - 1.25, mid[1] + 0.55), fontsize=8, ha="center", va="center",
           arrowprops=dict(arrowstyle="<|-", lw=0.6, color="black", mutation_scale=5, shrinkA=1, shrinkB=2))
# reservoir R on a (pendant excursion)
R = (pos["a"][0] + 3.3, pos["a"][1] + 0.55)
node(R, r"$\mathit{R}$", ec=C["second"])
arrow(pos["a"], R, rad=-0.25, color=C["second"])
arrow(R, pos["a"], rad=-0.25, color=C["second"])
a.text(R[0] + 0.7, R[1] - 0.05, r"$\mathit{K}_\mathrm{R}$", fontsize=8, va="center")
# death from X
dead = (pos["I2"][0] + 3.2, pos["I2"][1] - 0.6)
a.add_patch(matplotlib.patches.FancyBboxPatch((dead[0] - 0.62, dead[1] - 0.35), 1.24, 0.7,
                                              boxstyle="round,pad=0.02", fc="#eeeeee", ec="black", lw=0.6))
a.text(*dead, "dead", ha="center", va="center", fontsize=8)
arrow(pos["I2"], (dead[0] - 0.62, dead[1]), color=C["first"], shrink=8)
a.text((pos["I2"][0] + dead[0]) / 2 - 0.15, (pos["I2"][1] + dead[1]) / 2 - 0.45, r"$\mathit{k}_\mathrm{d1}$",
       fontsize=8, ha="center")
a.text(4.8, 0.1, "an excursion to $\mathit{R}$ always returns to $\mathit{a}$:\nit adds time, but no turnover and no death",
       fontsize=8, ha="center", va="center", color="black")
panel_label(a, "a", dx=-0.42 + 0.30, dy=-0.05)

# ---------------------------------------------------------------- (b) N survival, first order
b = ax_b
Ks = (0, 10, 100, 1000)
cols = [C["none"]] + ramp(C["first"], 3)
for i, K in enumerate(Ks):
    x, y = ccdf(S[f"A2_BB_N_K{K}"])
    keep = np.r_[True, np.diff(x) > 0]  # one point per distinct n
    b.plot(x[keep], y[keep], color=cols[i], lw=1.0, label=rf"$\mathit{{K}}_\mathrm{{R}}$ = {K}")
n = np.arange(0, 701)
q = exact_mean / (1 + exact_mean)
b.plot(n, q ** n, color="black", lw=0.8, ls=(0, (1, 1.6)), label="exact law")
b.set_yscale("log"); log_axis(b, "y", 1e-3, 1.2)
b.set_xlim(0, 700)
b.set_xlabel(r"turnovers before death, $\mathit{n}$")
b.set_ylabel(r"$\mathit{P}(\mathit{N} \geq \mathit{n})$")
b.legend(loc="lower left", title="first-order death", title_fontsize=8)
b.text(0.97, 0.95, "curves coincide", transform=b.transAxes, ha="right", va="top", fontsize=8, color=MUTED)
panel_label(b, "b")

# ---------------------------------------------------------------- (c) lifetime survival
c = ax_c
for i, K in enumerate(Ks):
    x, y = ccdf(S[f"A2_BB_t_K{K}"])
    sel = np.unique(np.r_[np.linspace(0, len(x) - 1, 4000).astype(int)])
    c.plot(x[sel], y[sel], color=cols[i], lw=1.0)
    D = float(S[f"A2_BB_D_K{K}"])
    ylev = (0.5, 0.5, 0.5, 0.5)[i]
    tlev = float(np.interp(ylev, y[::-1], x[::-1]))
    lab = "1" if K == 0 else (f"{D:.1f}" if D < 20 else f"{D:.0f}")
    lab = rf"$\mathit{{D}}$ = {lab}" if K == 0 else lab
    c.annotate(lab, (tlev, ylev), xytext=(-4, 0), textcoords="offset points", fontsize=8,
               ha="right", va="center")
log_axis(c, "x", 1, 1e7)
c.set_ylim(0, 1.03)
c.set_xlabel(r"catalyst lifetime, $\mathit{t}$ (s)")
c.set_ylabel(r"$\mathit{P}(\tau \geq \mathit{t})$")
panel_label(c, "c")

# ---------------------------------------------------------------- (d) second order
d = ax_d
K2 = (0, 3, 10, 30, 100)
cols2 = [C["none"]] + ramp(C["second"], 4)
nums = {}
for i, K in enumerate(K2):
    N = S[f"B2_N_K{K}"]
    x, y = ccdf(N)
    D = float(S[f"B2_D_K{K}"])
    lab = "1" if K == 0 else (f"{D:.1f}" if D < 20 else f"{D:.0f}")
    d.plot(x, y, color=cols2[i], lw=1.0, label=rf"$\mathit{{D}}$ = {lab}")
    m = float(np.mean(N))
    d.plot([m], [np.mean(N >= m)], "o", ms=3.2, mfc="white", mec=cols2[i], mew=0.8, zorder=4)
    nums[f"K{K}"] = dict(D=D, mean_ssa=m, ton_ode=float(S[f"B2_ode_K{K}"]), q10=float(np.quantile(N, 0.1)),
                         q50=float(np.quantile(N, 0.5)))
d.set_yscale("log"); log_axis(d, "y", 1e-3, 1.2)
d.set_xlim(0, 6e4)
d.xaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{v/1e3:.0f}"))
d.set_xlabel(r"turnovers before death, $\mathit{n}$ ($10^3$)")
d.set_ylabel(r"$\mathit{P}(\mathit{N} \geq \mathit{n})$")
d.plot([], [], "o", ms=3.2, mfc="white", mec="black", mew=0.8, label="mean")
d.legend(loc="upper right", title="second-order death", title_fontsize=8)
r_q10 = nums["K100"]["q10"] / nums["K0"]["q10"]
r_mean = nums["K100"]["ton_ode"] / nums["K0"]["ton_ode"]
panel_label(d, "d")

numbers = {
    "first_order_exact_mean_N": exact_mean,
    "first_order_mean_N_ssa": {K: float(np.mean(S[f"A2_BB_N_K{K}"])) for K in Ks},
    "first_order_D": {K: float(S[f"A2_BB_D_K{K}"]) for K in Ks},
    "first_order_mean_lifetime_ratio": {K: float(np.mean(S[f"A2_BB_t_K{K}"]) / np.mean(S["A2_BB_t_K0"])) for K in Ks},
    "second_order": nums,
    "second_order_D100_q10_ratio": r_q10,
    "second_order_D100_mean_ratio_ode": r_mean,
    "second_order_D100_mean_ratio_ssa": nums["K100"]["mean_ssa"] / nums["K0"]["mean_ssa"],
}
save(fig, OUT, "fig2_nogo", numbers)
print("fig2 done", r_q10, r_mean)
