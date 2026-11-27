"""Figure 6 - when a reservoir does not raise TON (brief: P4 briefs, Fig. 6).

(a) Bates 2014 cross-metathesis, 0.05 mol % HII, 70 C: % anethole remaining vs time without / with 1 equiv A;
(b) the same with the time of the A run divided by the clock factor (3.08);
(c) Hall 2019 ATH: model-free clock factor vs conversion band, 2.5-40 equiv KOH;
(d) Pd-GPhos (Raguram 2024, M2 network), trace Pd: TON/TON(D = 1) vs depth on the resting state, with D^-1/2.
Reads caseD_boomerang/out/d1_bates.json, caseC_ath/out/c4_judge.json, caseE_pdgphos/out/e1_reichert_m2.json.
"""
from pathlib import Path
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from tonkit.plotting import style, C, ramp, W2, panel_label, log_axis, save, MUTED

ROOT = Path(__file__).resolve().parents[3]
L = ROOT / "03_calculations/03_literature_cases"
OUT = ROOT / "05_reports/figures"
bates = json.load(open(L / "caseD_boomerang/out/d1_bates.json"))
hall = json.load(open(L / "caseC_ath/out/c4_judge.json"))
reich = json.load(open(L / "caseE_pdgphos/out/e1_reichert_m2.json"))
num = {}

style()
fig = plt.figure(figsize=(W2, 5.0))
g = fig.add_gridspec(2, 2, left=0.085, right=0.925, bottom=0.085, top=0.955, wspace=0.42, hspace=0.40)
a, b = fig.add_subplot(g[0, 0]), fig.add_subplot(g[0, 1])
c, d = fig.add_subplot(g[1, 0]), fig.add_subplot(g[1, 1])

# ------------------------------------------------------------------ (a), (b) Bates 2014
pts = bates["points"]
t = np.r_[0, [p["t_h"] for p in pts]]
noA = np.r_[100, [p["pct3_noA"] for p in pts]]
wA = np.r_[100, [p["pct3_withA"] for p in pts]]
cap = 2000.0  # TON at full conversion, 0.05 mol %
stretch = bates["time_stretch_at_noA_1h_conversion"]
for ax, scale in ((a, 1.0), (b, stretch)):
    # P6 revision: digitized points only in (b) for the control, so no interpolated line suggests data that were not read
    ax.plot(t, noA, "-o" if scale == 1 else "o", color="black", ms=3.2, lw=0.8, label="no A")
    ax.plot(t / scale, wA, "o", color="black", mfc="white", ms=3.2, lw=0.8, ls="--",
            label="1 equiv A" if scale == 1 else rf"1 equiv A, time / {scale:.1f}")
    ax.set_ylim(0, 105)
    ax.set_xlabel("time (h)" if scale == 1 else r"time (h); A run: time / 3.1")
    ax.set_ylabel("anethole remaining (%)")
    sec = ax.secondary_yaxis("right", functions=(lambda y: (100 - y) / 100 * cap, lambda T: 100 - 100 * T / cap))
    sec.set_ylabel("TON")
    sec.set_yticks([0, 500, 1000, 1500, 2000])
    ax.legend(loc="upper right")
a.set_xlim(0, 4.2); b.set_xlim(0, 4.2)
# control plateau (23.1 % remaining from 3 h) and the end of the A data on the control clock
b.axhspan(22.6, 23.6, xmin=3.0 / 4.2, xmax=1.0, color="#bbbbbb", lw=0, zorder=0)
b.text(3.6, 17.5, "control\nplateau", ha="center", va="top", fontsize=8, color=MUTED)
xa = 4.0 / stretch
b.axvline(xa, color="#999999", lw=0.6, ls=(0, (2, 2)), zorder=0)
b.text(xa + 0.07, 62, "A run ends\n(4 h = 1.3 h\non control clock)", fontsize=8, color=MUTED, va="center")
a.text(0.97, 0.03, f"after 4 h: TON {bates['TON_4h']['with_A']:.0f} vs {bates['TON_4h']['no_A']:.0f}\n"
       f"(ratio ≥ {bates['TON_ratio_4h']:.2f}, A run still rising)", transform=a.transAxes, ha="right",
       fontsize=8, color=MUTED)
b.text(0.97, 0.72, "~3× slower clock", transform=b.transAxes, ha="right", fontsize=8, color=MUTED)
num["bates"] = dict(TON_4h=bates["TON_4h"], ratio=bates["TON_ratio_4h"], stretch=stretch,
                    still_rising_pct_per_h=bates["with_A_still_converging_pct_per_h"], A_end_control_clock_h=xa)
panel_label(a, "a"); panel_label(b, "b")

# ------------------------------------------------------------------ (c) Hall clock factor
ct = hall["collapse_test"]
eqs = ["2.5", "5", "10", "20", "40"]
bands = ["10-30 %", "30-50 %", "50-65 %", "65-75 %"]
cols = ramp(C["first"], 5)
x = np.arange(len(bands))
num["hall"] = {}
for i, e in enumerate(eqs):
    y = [ct[e][bd] for bd in bands]
    c.plot(x, y, "-o", color=cols[i], ms=3.0, mfc="white", mec=cols[i], mew=0.7, lw=1.0)
    c.text(x[-1] + 0.12, y[-1], f"{e} equiv", fontsize=8, va="center")
    num["hall"][e] = dict(values=y, drift=ct[e]["drift (last band / first band)"])
c.set_xticks(x, ["10–30", "30–50", "50–65", "65–75"])
c.set_xlim(-0.25, 3.9)
c.set_ylim(1, 3.3)
c.set_xlabel("conversion band (%)")
c.set_ylabel("clock factor vs 1 equiv KOH")
c.text(0.03, 0.97, "a pure reservoir gives\na flat line", transform=c.transAxes, va="top", fontsize=8, color=MUTED)
panel_label(c, "c")

# ------------------------------------------------------------------ (d) Pd-GPhos external clock
tr = reich["reservoir_fixed_substrates_trace_Pd"]
Dv = np.array([r["D"] for r in tr]); rat = np.array([r["TON_ratio"] for r in tr])
Dd = np.logspace(0, 2, 50)
d.plot(Dd, Dd ** -0.5, color="black", lw=0.8, ls="--", label=r"$\mathit{D}^{-1/2}$ (poison clock)")
d.plot(Dv, rat, "o", ms=3.4, color=C["clock"], mec="black", mew=0.4, label="kinetic model, trace Pd")
d.axhline(1, color="#999999", lw=0.5)
log_axis(d, "x", 0.8, 130); log_axis(d, "y", 0.07, 1.5)
d.set_xlabel(r"reservoir depth on the resting state, $\mathit{D}$ = 1 + $\mathit{K}_\mathrm{R}\theta_\mathrm{III}$")
d.set_ylabel(r"TON / TON($\mathit{D}$ = 1)")
d.legend(loc="lower left")
num["pdgphos_trace"] = {int(r["D"]): dict(ratio=r["TON_ratio"], closed=r["closed_form_D^-1/2"]) for r in tr}
panel_label(d, "d")

save(fig, OUT, "fig6_no_gain", num)
print(num)
