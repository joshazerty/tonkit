"""TOC graphic (brief: P4 briefs, TOC). 3.25 x 1.75 in, text >= 6 pt.
Left: a cycle with a parked reservoir. Right: TON against depth D for n_d = n_p (flat) and n_d > n_p (rising),
from the mixed-order closed form (rho = 1e3), so the curve shape is the real one.
"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Circle, FancyArrowPatch

from tonkit import closed_forms as cf
from tonkit.plotting import style, C, save, MUTED

ROOT = Path(__file__).resolve().parents[3]
OUT = ROOT / "05_reports/figures"

style()
fig = plt.figure(figsize=(3.25, 1.75))
a = fig.add_axes([0.0, 0.0, 0.46, 1.0]); a.set_xlim(0, 4.6); a.set_ylim(0, 3.5); a.set_aspect("equal"); a.axis("off")
cx, cy, r = 1.75, 1.55, 0.95
for k in range(3):
    t0, t1 = np.radians(90 - 120 * k - 18), np.radians(90 - 120 * (k + 1) + 18)
    a.add_patch(FancyArrowPatch((cx + r * np.cos(t0), cy + r * np.sin(t0)), (cx + r * np.cos(t1), cy + r * np.sin(t1)),
                                connectionstyle="arc3,rad=-0.45", arrowstyle="-|>", mutation_scale=6, lw=0.9, color="black"))
for k in range(3):
    t = np.radians(90 - 120 * k)
    a.add_patch(Circle((cx + r * np.cos(t), cy + r * np.sin(t)), 0.2, fc="white", ec="black", lw=0.8, zorder=3))
a.text(cx, cy, "catalyst\ncycle", ha="center", va="center", fontsize=8)
top = (cx, cy + r)
R = (cx + 1.55, cy + r + 0.25)
a.add_patch(Circle(R, 0.30, fc=C["second"], ec="black", lw=0.6, alpha=0.9, zorder=3))
a.text(*R, "R", ha="center", va="center", fontsize=8, color="white", fontweight="bold", zorder=4)
a.annotate("", xy=(R[0] - 0.32, R[1] - 0.02), xytext=(top[0] + 0.22, top[1] + 0.04),
           arrowprops=dict(arrowstyle="<|-|>", lw=0.8, color=C["second"], mutation_scale=6))
a.text(R[0], R[1] - 0.55, "reservoir", ha="center", fontsize=8)
a.text(0.12, 0.12, "dead", fontsize=8, color=MUTED)
a.annotate("", xy=(0.45, 0.38), xytext=(cx - r * 0.98, cy - r * 0.72),
           arrowprops=dict(arrowstyle="-|>", lw=0.7, color=MUTED, mutation_scale=5, ls="--"))

b = fig.add_axes([0.53, 0.18, 0.44, 0.74])
D = np.logspace(0, 3, 200)
rho = 1e3
g2 = np.array([cf.ton_inf_mixed(1.0, 1.0, rho, 1.0, D=d) for d in D]) / cf.ton_inf_mixed(1.0, 1.0, rho, 1.0)
b.plot(D, g2, color=C["second"], lw=1.4)
b.plot(D, np.ones_like(D), color=C["first"], lw=1.4)
b.set_xscale("log"); b.set_yscale("log")
b.set_xticks([]); b.set_yticks([]); b.minorticks_off()
b.set_xlabel(r"reservoir depth $\mathit{D}$ →", fontsize=8, labelpad=2)
b.set_ylabel("TON →", fontsize=8, labelpad=2)
b.text(1000, 0.8, "first-order death:\nsame TON, slower", fontsize=8, va="top", ha="right")
b.text(1.15, 2500, "bimolecular death:\nTON rises to a ceiling",
       fontsize=8, va="top")
b.set_ylim(0.04, 3000)
save(fig, OUT, "toc_graphic", {})
print("toc done")
