"""Figure 1 - concept (brief: P4 briefs, Fig. 1). Double column, 7 x 2.4 in.

(a) generic network: turnover cycle, reversible reservoir R on state a, deactivation from X that is first order
    (k_d1) or second order (k_d2) in catalyst (vector schematic, no chemical structures);
(b, c) product per catalyst vs time without (black) and with a fast reservoir of depth D = 10, for (b) first-order
    and (c) mixed first + second-order deactivation (rho = 1e3). Closed forms of SI S2 (tonkit.closed_forms.ton_T_mixed,
    checked against the full kinetic model to <= 1e-5 in P1/P2); both cases have TON_inf = 1000 without a reservoir.
"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import FancyArrowPatch, Circle, FancyBboxPatch

from tonkit import closed_forms as cf
from tonkit.plotting import style, C, W2, panel_label, log_axis, save, MUTED

ROOT = Path(__file__).resolve().parents[3]
OUT = ROOT / "05_reports/figures"

style()
fig = plt.figure(figsize=(W2, 2.4))
a = fig.add_axes([0.0, 0.02, 0.47, 0.90])
b = fig.add_axes([0.565, 0.20, 0.19, 0.70])
c = fig.add_axes([0.795, 0.20, 0.19, 0.70], sharey=b)

# ------------------------------------------------------------------ (a) schematic
a.set_xlim(0, 10); a.set_ylim(0, 6.6); a.set_aspect("equal"); a.axis("off")
cx, cy, r = 3.0, 3.2, 1.65
ang = {"a": 90, "X": -30, "I": 210}
pos = {k: (cx + r * np.cos(np.radians(v)), cy + r * np.sin(np.radians(v))) for k, v in ang.items()}


def node(xy, text, ec="black", rad=0.46):
    a.add_patch(Circle(xy, rad, fc="white", ec=ec, lw=0.8, zorder=3))
    a.text(*xy, text, ha="center", va="center", fontsize=8, zorder=4)


def arrow(p, q, color="black", rad=0.0, lw=0.8, shrinkA=12, shrinkB=12, style="-|>"):
    a.add_patch(FancyArrowPatch(p, q, connectionstyle=f"arc3,rad={rad}", arrowstyle=style, mutation_scale=6,
                                lw=lw, color=color, shrinkA=shrinkA, shrinkB=shrinkB, zorder=2))


node(pos["a"], r"$\mathit{a}$"); node(pos["X"], r"$\mathit{X}$"); node(pos["I"], r"$\mathit{I}$")
arrow(pos["a"], pos["X"], rad=-0.35); arrow(pos["X"], pos["I"], rad=-0.35); arrow(pos["I"], pos["a"], rad=-0.35)
a.text(cx, cy + 0.15, "turnover", ha="center", va="center", fontsize=8, color=MUTED)
a.text(cx, cy - 0.25, r"$\mathit{k}_\mathrm{P}$", ha="center", va="center", fontsize=8)
mid = (cx + 1.5 * np.cos(np.radians(150)), cy + 1.5 * np.sin(np.radians(150)))
a.annotate("S", xy=(mid[0] + 0.05, mid[1] + 0.05), xytext=(mid[0] - 1.0, mid[1] + 0.75), fontsize=8, ha="center",
           va="center", arrowprops=dict(arrowstyle="-|>", lw=0.6, color="black", mutation_scale=5, shrinkA=2, shrinkB=1))
pb = (cx, cy - r * np.cos(np.radians(30)) * 0.62)
a.annotate("P", xy=(cx, cy - r - 0.95), xytext=(cx, cy - r - 0.35), fontsize=8, ha="center", va="top",
           arrowprops=None)
a.add_patch(FancyArrowPatch((cx, cy - r * 0.80), (cx, cy - r - 0.75), arrowstyle="-|>", mutation_scale=5, lw=0.6,
                            color="black", shrinkA=0, shrinkB=0))
a.text(cx + 0.12, cy - r - 0.85, "P", fontsize=8, ha="left", va="center")
a.texts[-2].remove()
# reservoir
R = (pos["a"][0] + 3.0, pos["a"][1] + 0.35)
node(R, r"$\mathit{R}$", ec=C["second"])
arrow(pos["a"], R, rad=-0.25, color=C["second"]); arrow(R, pos["a"], rad=-0.25, color=C["second"])
a.text((pos["a"][0] + R[0]) / 2, R[1] + 0.75, r"$\mathit{k}_\mathrm{on}$, $\mathit{k}_\mathrm{off}$", fontsize=8, ha="center")
a.text(R[0] + 0.62, R[1], "reservoir\n" + r"$\mathit{D}$ = 1 + $\mathit{K}_\mathrm{R}\theta_\mathit{a}$", fontsize=8, va="center")
# deaths
d1 = (pos["X"][0] + 3.1, pos["X"][1] + 0.55)
d2 = (pos["X"][0] + 3.1, pos["X"][1] - 0.85)
for (xy, lab) in ((d1, "dead"), (d2, "dead dimer")):
    wbox = 1.1 if lab == "dead" else 1.8
    a.add_patch(FancyBboxPatch((xy[0] - 0.1, xy[1] - 0.3), wbox, 0.6, boxstyle="round,pad=0.02", fc="#eeeeee",
                               ec="black", lw=0.6))
    a.text(xy[0] - 0.1 + wbox / 2, xy[1], lab, ha="center", va="center", fontsize=8)
arrow(pos["X"], (d1[0] - 0.1, d1[1]), color=C["first"], shrinkB=1)
arrow(pos["X"], (d2[0] - 0.1, d2[1]), color=C["second"], shrinkB=1)
a.text((pos["X"][0] + d1[0]) / 2 + 0.1, d1[1] + 0.1, r"$\mathit{X}$, $\mathit{k}_\mathrm{d1}$", fontsize=8, ha="center", va="bottom")
a.text((pos["X"][0] + d2[0]) / 2 + 0.2, d2[1] - 0.12, r"2$\mathit{X}$, $\mathit{k}_\mathrm{d2}$", fontsize=8, ha="center", va="top")
a.text(9.95, 0.35, r"TON gain ≈ $\mathit{D}^{\,\mathit{n}_\mathrm{d} - \mathit{n}_\mathrm{p}}$", fontsize=8.6, ha="right", va="center")
panel_label(a, "a", dx=0.12, dy=-0.12)

# ------------------------------------------------------------------ (b), (c) product curves
kP, D = 1.0, 10.0
t = np.logspace(-0.5, 8.5, 400)
kd1_b = 1e-3
first = lambda t, D: kP / kd1_b * (1 - np.exp(-kd1_b * t / D))
rho = 1e3
kd1_c = kP / 1000.0 * np.log1p(rho) / rho        # TON_inf(D = 1) = 1000
kd2c0 = rho * kd1_c
mixed = lambda t, D: np.array([cf.ton_T_mixed(kP, kd1_c, kd2c0, 1.0, tt, D=D) for tt in t])
for ax, f, col, tag in ((b, first, C["first"], "first-order death"), (c, mixed, C["second"], "second-order death")):
    y1, yD = f(t, 1.0), f(t, D)
    ax.plot(t, y1, color="black", lw=1.0)
    ax.plot(t, yD, color=col, lw=1.0)
    ax.text(0.04, 0.96, tag, transform=ax.transAxes, fontsize=8, va="top")
    ax.annotate(r"$\mathit{D}$ = 1", (t[np.argmin(abs(y1 - 0.5 * y1[-1]))], 0.5 * y1[-1]), xytext=(-4, 0),
                textcoords="offset points", ha="right", va="center", fontsize=8)
    ax.annotate(r"$\mathit{D}$ = 10", (t[np.argmin(abs(yD - 0.5 * yD[-1]))], 0.5 * yD[-1]), xytext=(4, 0),
                textcoords="offset points", ha="left", va="center", fontsize=8)
    log_axis(ax, "x", t[0], t[-1], every=4)
    ax.set_xlabel(r"time, $\mathit{k}_\mathrm{P}\mathit{t}$")
b.set_yscale("log"); log_axis(b, "y", 10, 2e4)
b.set_ylabel("product per catalyst")
plt.setp(c.get_yticklabels(), visible=False)
num = dict(first_TON_inf=kP / kd1_b, mixed_TON_inf_D1=float(cf.ton_inf_mixed(kP, kd1_c, kd2c0, 1.0)),
           mixed_TON_inf_D10=float(cf.ton_inf_mixed(kP, kd1_c, kd2c0, 1.0, D=10.0)), rho=rho, D=D)
num["mixed_gain_D10"] = num["mixed_TON_inf_D10"] / num["mixed_TON_inf_D1"]
panel_label(b, "b", dx=-0.42); panel_label(c, "c", dx=-0.15)
save(fig, OUT, "fig1_concept", num)
print(num)
