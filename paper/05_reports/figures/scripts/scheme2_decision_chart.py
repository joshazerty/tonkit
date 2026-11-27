"""Scheme 2 - decision chart for experimentalists (brief: P4 briefs, Scheme 2). Single column, vector.
Content follows T5, T6, T8 and the P3 cases; no data are read.
"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, Polygon, FancyArrowPatch

from tonkit.plotting import style, C, W1, save

ROOT = Path(__file__).resolve().parents[3]
OUT = ROOT / "05_reports/figures"

style()
H = 5.15
fig = plt.figure(figsize=(W1, H))
ax = fig.add_axes([0, 0, 1, 1]); ax.set_xlim(0, W1); ax.set_ylim(0, H); ax.axis("off")


def box(x, y, w, h, text, fc="white", ec="black", fs=8, bold_first=False):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.02,rounding_size=0.05", fc=fc, ec=ec, lw=0.7))
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=fs, linespacing=1.4)


def diamond(xc, yc, w, h, text):
    ax.add_patch(Polygon([(xc, yc + h / 2), (xc + w / 2, yc), (xc, yc - h / 2), (xc - w / 2, yc)], closed=True,
                         fc="white", ec="black", lw=0.7))
    ax.text(xc, yc, text, ha="center", va="center", fontsize=8)


def arrow(p, q, text=None, tx=0, ty=0, ha="left"):
    ax.add_patch(FancyArrowPatch(p, q, arrowstyle="-|>", mutation_scale=6, lw=0.7, color="black", shrinkA=0, shrinkB=0))
    if text:
        ax.text((p[0] + q[0]) / 2 + tx, (p[1] + q[1]) / 2 + ty, text, fontsize=8, ha=ha, va="center")


M = 0.08
box(M, 4.47, W1 - 2 * M, 0.62,
    "1  Run at two or more loadings to a death plateau (spike test),\n"
    "below ~20% conversion (or cap-corrected up to ~50%).\n"
    r"Compute the loading slope $\mathit{s}$ = d ln TON / d ln $\mathit{c}_0$.")
arrow((W1 / 2, 4.47), (W1 / 2, 4.17))
diamond(W1 / 2, 3.88, 1.25, 0.58, r"$\mathit{s}$ ≈ 0 ?")
# left branch: yes
box(M, 2.08, 1.42, 1.43,
    "first-order death:\na reservoir only slows\nthe clock; TON unchanged.\n"
    "Under an external clock\nit lowers TON.", fc="#e8f1f8")
arrow((W1 / 2 - 0.625, 3.88), (M + 0.71, 3.51), "yes", tx=-0.12, ty=0.10, ha="right")
# right branch: no
box(W1 - M - 1.42, 2.08, 1.42, 1.43,
    r"$\mathit{s}$ < 0 is necessary," + "\nnot sufficient. Rule out\ncapping, by-product death,\npoisons, a depleted\nco-component. Then test:\n" +
    r"TON vs clock factor of" + "\na graded additive.", fc="#fbeee5")
arrow((W1 / 2 + 0.625, 3.88), (W1 - M - 0.71, 3.51), "no", tx=0.12, ty=0.10)
arrow((W1 - M - 0.71, 2.08), (W1 - M - 0.71, 1.82))
box(M, 1.00, W1 - 2 * M, 0.82,
    "2  Choose by objective (second-order death). TON per metal:\n"
    "use less catalyst. Product per batch at fixed metal: a\n"
    r"reservoir at $\mathit{D}$* ≈ 0.505 $\sqrt{\tilde{\mathit{k}}_\mathrm{d2}\mathit{c}_0\mathit{T}}$, charged dormant," + "\nor slow addition of the catalyst.")
arrow((W1 / 2, 1.00), (W1 / 2, 0.86))
box(M, 0.04, W1 - 2 * M, 0.82,
    "3  Check the additive: it binds the most populated state\n"
    r"($\theta_\mathit{a}$ ≈ 1), decomposes slowly next to the catalyst's" + "\n" +
    r"first-order death ($\mathit{k}_\mathrm{dR}$), and does not cross-deactivate" + "\n" +
    r"($\mathit{k}_\mathrm{x}$ < $\mathit{k}_\mathrm{d2}\mathit{f}_X$/2).")
save(fig, OUT, "scheme2_decision_chart", {})
print("scheme2 done")
