"""Figure 5 - additives: what decides whether one helps (brief: P4 briefs, Fig. 5). Double column, 1 x 3.

(a) energetic-span profile of the P2 S5 model (kcal/mol) with a reservoir R below the resting state I2 and the
    two deactivation branches; (b) TON_inf gain (mixed-order death) vs K_R for R attached to I0, I1, I2 or I3;
(c) composition rule: TON_inf vs [L] for additive content differences +1, 0, -1 (first-order death) and the
    parking term that appears with second-order death (Delta n_L = 0, mixed order).
Reads p2_sweeps/outputs/{s5a_depth,s5b_attachment,s4d_ligand_ladder}.csv; profile energies from s5_span.py docstring.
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
SW = ROOT / "03_calculations/02_toy_network_sweeps/p2_sweeps/outputs"
OUT = ROOT / "05_reports/figures"
rows = lambda n: list(csv.DictReader(open(SW / n)))
num = {}

style()
fig = plt.figure(figsize=(W2, 2.9))
g = fig.add_gridspec(1, 3, left=0.07, right=0.985, bottom=0.17, top=0.91, wspace=0.40, width_ratios=[1.15, 1, 1])
a, b, c = (fig.add_subplot(g[0, i]) for i in range(3))

# ------------------------------------------------------------------ (a) profile
levels = [("I0", 0.0), ("TS01", 8.0), ("I1", -4.0), ("TS12", 6.0), ("I2", -6.0), ("TS23", 12.0), ("I3", -2.0),
          ("TS30", 4.0), ("I0'", -15.0)]
w = 0.55
xs = np.arange(len(levels)) * 1.0
for i, (name, G) in enumerate(levels):
    ts = name.startswith("TS")
    a.plot([xs[i] - w / 2, xs[i] + w / 2], [G, G], color="black", lw=1.2 if not ts else 0.9)
    if i:
        a.plot([xs[i - 1] + w / 2, xs[i] - w / 2], [levels[i - 1][1], G], color="#888888", lw=0.5)
    lab = {"I0'": "I0 + P"}.get(name, name)
    if not ts:
        a.text(xs[i], G - 0.7, lab, ha="center", va="top", fontsize=8)
GR = -9.0
a.plot([xs[4] - w / 2, xs[4] + w / 2], [GR, GR], color=C["second"], lw=1.2)
a.text(xs[4], GR - 0.7, "R", ha="center", va="top", fontsize=8, color="black")
a.annotate("", xy=(xs[4] + 0.42, GR), xytext=(xs[4] + 0.42, -6.0),
           arrowprops=dict(arrowstyle="<->", lw=0.5, color=C["second"], mutation_scale=4, shrinkA=0, shrinkB=0))
a.text(xs[4] + 0.5, -7.6, r"$\Delta\mathit{G}_\mathrm{R}$", fontsize=8, va="center")
a.annotate("", xy=(xs[5] + 0.42, 12.0), xytext=(xs[5] + 0.42, -6.0),
           arrowprops=dict(arrowstyle="<->", lw=0.5, color="black", mutation_scale=4, shrinkA=0, shrinkB=0))
a.plot([xs[4] + w / 2, xs[5] + 0.42], [-6.0, -6.0], color="#bbbbbb", lw=0.4, ls=":")
a.text(xs[5] + 0.45, 12.6, r"$\delta\mathit{E}$ = 18", fontsize=8, va="bottom")
# deactivation branches
a.annotate("2 I2 → dead\n(2nd order)", xy=(xs[4], -5.4), xytext=(xs[4], 17.0), fontsize=8, ha="center", va="bottom",
           color="black", arrowprops=dict(arrowstyle="-|>", lw=0.5, color=C["second"], mutation_scale=4, ls="--"))
a.annotate("I1 → dead\n(1st order)", xy=(xs[2], -3.4), xytext=(xs[2], 11.0), fontsize=8, ha="center", va="bottom",
           arrowprops=dict(arrowstyle="-|>", lw=0.5, color=C["first"], mutation_scale=4, ls="--"))
a.set_xlim(-0.6, xs[-1] + 0.6); a.set_ylim(-17.5, 25)
a.set_xticks([])
a.spines["bottom"].set_visible(False)
a.set_ylabel(r"$\mathit{G}$ (kcal mol$^{-1}$)")
panel_label(a, "a", dx=-0.38)

# ------------------------------------------------------------------ (b) attachment state
t0 = float(rows("s5a_depth.csv")[0]["TON_mixed"])
att = defaultdict(list)
for r in rows("s5b_attachment.csv"):
    att[r["att"]].append((float(r["K_R"]), float(r["TON_mixed"]) / t0, float(r["theta_att"]), float(r["D"])))
spec = {"I2": (C["second"], "o", "I2 (resting state)"), "I1": (C["first"], "s", "I1"),
        "I0": (C["grey"], "^", "I0"), "I3": ("black", "v", "I3")}
num["b"] = {}
for k, (col, mk, lab) in spec.items():
    d = np.array(sorted(att[k]))
    th = d[0, 2]
    b.plot(d[:, 0], d[:, 1], "-" + mk, color=col, ms=3.2, mfc="white", mec=col, mew=0.7, lw=1.0,
           label=lab + (", $\\theta$ = " + (f"{th/10**np.floor(np.log10(th)):.0f}×$10^{{{int(np.floor(np.log10(th)))}}}$"
                                                if th < 0.01 else f"{th:.2f}")))
    num["b"][k] = dict(theta=th, gain=d[:, 1].tolist(), D=d[:, 3].tolist())
b.axhline(1, color="#999999", lw=0.5)
log_axis(b, "x", 6, 1.6e4); log_axis(b, "y", 0.7, 300)
b.set_xlabel(r"reservoir constant, $\mathit{K}_\mathrm{R}$")
b.set_ylabel(r"TON$_\infty$ gain (mixed order)")
b.legend(loc="upper left", fontsize=8, handlelength=1.6, title="reservoir R attached to", title_fontsize=8)
panel_label(b, "b", dx=-0.40)

# ------------------------------------------------------------------ (c) composition rule
lad = defaultdict(list)
for r in rows("s4d_ligand_ladder.csv"):
    lad[(r["a"], r["b"], r["mode"])].append((10 ** float(r["log_L"]), float(r["TON_ode"])))
cspec = [(("1", "0", "first"), C["first"], "-", r"$\Delta\mathit{n}_\mathrm{L}$ = +1"),
         (("0", "0", "first"), "black", "-", r"$\Delta\mathit{n}_\mathrm{L}$ = 0"),
         (("0", "1", "first"), C["grey"], "-", r"$\Delta\mathit{n}_\mathrm{L}$ = −1"),
         (("0", "0", "mixed"), C["mixed"], "--", r"$\Delta\mathit{n}_\mathrm{L}$ = 0, second-order death")]
for key, col, ls, lab in cspec:
    d = np.array(sorted(lad[key]))
    c.plot(d[:, 0], d[:, 1], ls, color=col, lw=1.0, marker="o", ms=2.4, mfc="white", mec=col, mew=0.6, label=lab)
    short = {"1_0_first": "+1", "0_0_first": "0", "0_1_first": "−1", "0_0_mixed": "0, with second-\norder death"}["_".join(key)]
    if key[2] == "mixed":
        c.text(3e-3, 0.75, short.replace("-\n", " ").replace("second ", "second-"), fontsize=8, ha="left", va="top")
    else:
        c.annotate(short, (d[-1, 0], d[-1, 1]), xytext=(4, 0), textcoords="offset points", fontsize=8, va="center")
log_axis(c, "x", 2e-3, 3e3, every=1); log_axis(c, "y", 0.1, 1e7, every=2)
c.set_xlabel(r"additive, $\mathit{K}_1$[L]")
c.set_ylabel(r"TON$_\infty$")
num["c"] = {"_".join(k): [(x, y) for x, y in sorted(lad[k])] for k, *_ in cspec}
panel_label(c, "c", dx=-0.40)

save(fig, OUT, "fig5_additives", num)
print("fig5", {k: v["theta"] for k, v in num["b"].items()})
