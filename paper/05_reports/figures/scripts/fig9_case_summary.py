"""Figure 9 - case summary, single column (brief: P4 briefs, Fig. 9).

One row per case: TON with reservoir / TON without (like-for-like TON definition per row), against the
expectation of its deactivation regime (shaded). Marker = kind of evidence. All values read from P3 outputs:
caseD_boomerang/out/d1_bates.json, caseC_ath/out/c5_profile.json, caseE_pdgphos/out/e1_reichert_m2.json,
caseA_feTAML/out/a1_checks.json, caseF_metathesis/out/f1_loading.json, caseB_cuh/out/b5b_operating_point.csv.
"""
from pathlib import Path
import csv, json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from tonkit.plotting import style, C, W1, panel_label, log_axis, save, MUTED

ROOT = Path(__file__).resolve().parents[3]
L = ROOT / "03_calculations/03_literature_cases"
OUT = ROOT / "05_reports/figures"
J = lambda p: json.load(open(L / p))

bates = J("caseD_boomerang/out/d1_bates.json")
c5 = J("caseC_ath/out/c5_profile.json")
c_allowed = [e["TON_ratio_40_vs_1"] for prof in c5["profiles"].values() for e in prof if e["allowed"]]
reich = J("caseE_pdgphos/out/e1_reichert_m2.json")
e10 = [r for r in reich["reservoir_fixed_substrates_trace_Pd"] if r["D"] == 10][0]
a1 = J("caseA_feTAML/out/a1_checks.json")
f1 = J("caseF_metathesis/out/f1_loading.json")
op = list(csv.DictReader(open(L / "caseB_cuh/out/b5b_operating_point.csv")))
g_op = [float(r["gain_operating"]) for r in op]; g_max = [float(r["gain_max"]) for r in op]

# (label line 1, label line 2, regime, value, range, extra, evidence)
R = [
    ("Ru boomerang", "measured, capped", "first", bates["TON_ratio_4h"], None, None, "measured"),
    ("Ru ATH + KOH", "1st order · published model", "first", 1.0, (min(c_allowed), 1.0), None, "fitted"),
    ("Pd-GPhos, $\\mathit{D}$ = 10", "external clock · network only", "clock", e10["TON_ratio"], None, e10["closed_form_D^-1/2"], "model"),
    ("Fe-TAML, 100 nM", "mostly 1st order · ceiling (model)", "mixed", a1["reservoir_ceiling"]["100 nM"], None, None, "model"),
    ("Ru-CAAC, $\\mathit{D}$ = 10", "2nd order · predicted", "second", f1["reservoir_gain"]["50 ppm"]["D=10"],
     None, f1["reservoir_gain"]["50 ppm"]["ceiling (D -> inf)"], "model"),
    ("CuH + HBpin", "2nd order · published model", "second", None, (min(g_op), max(g_op)), (min(g_max), max(g_max)), "fitted"),
]

style()
fig = plt.figure(figsize=(5.0, 3.6))
ax = fig.add_axes([0.37, 0.13, 0.59, 0.74])
n = len(R)
y = np.arange(n)[::-1]
xlo, xhi = 0.1, 10
expect = {"first": (0.9, 1.11), "clock": (xlo, 1.0), "mixed": (1.0, xhi), "second": (1.0, xhi)}
for yi, (l1, l2, reg, val, rng, extra, ev) in zip(y, R):
    lo, hi = expect[reg]
    col = C[reg]
    if not l1.startswith("Ru boomerang"):  # P6 revision: order not established for the boomerang, so no expectation band
        ax.add_patch(plt.Rectangle((lo, yi - 0.38), hi - lo, 0.76, color=col, alpha=0.13, lw=0, zorder=0))
    fill = {"measured": "black", "fitted": col, "model": "white"}[ev]
    mec = "black" if ev != "model" else col
    if rng is not None:
        ax.plot(rng, [yi, yi], color=col if ev != "measured" else "black", lw=2.2, solid_capstyle="butt", zorder=2,
                alpha=0.55 if reg == "first" else 1)
    if reg == "first" and rng is not None:
        ax.text(np.sqrt(rng[0] * rng[1]), yi + 0.2, "allowed by the data", fontsize=8, ha="center", color=MUTED)
    if reg == "second" and isinstance(extra, tuple):
        ax.text(rng[0], yi + 0.2, "operating depth", fontsize=8, ha="left")
        ax.plot(extra, [yi - 0.22, yi - 0.22], color=col, lw=1.0, zorder=2)
        ax.text(extra[1] * 1.08, yi - 0.22, "at $\\mathit{D}$*", fontsize=8, va="center")
    if val is not None:
        ax.plot([val], [yi], "o", ms=4.2, mfc=fill, mec=mec, mew=0.8, zorder=3)
    if reg == "first" and ev == "measured":
        ax.annotate("", xy=(val * 1.32, yi), xytext=(val * 1.06, yi), arrowprops=dict(arrowstyle="-|>", lw=0.7,
                    color="black", mutation_scale=5, shrinkA=0, shrinkB=0))
        ax.text(val * 1.36, yi, "still rising", fontsize=8, va="center", color=MUTED)
        # P6 revision: the substrate caps the observable ratio at 2000/1538 = 1.30
        ax.plot([2000.0 / 1538.0], [yi - 0.25], "|", ms=5, color="black", mew=0.7)
        ax.text(2000.0 / 1538.0 * 1.05, yi - 0.25, "cap", fontsize=8, va="center", color=MUTED)
    if reg == "mixed":
        ax.annotate("", xy=(val / 1.18, yi), xytext=(val, yi), arrowprops=dict(arrowstyle="-|>", lw=0.6,
                    color=col, mutation_scale=5, shrinkA=2, shrinkB=0))
    if reg == "clock":
        ax.plot([extra], [yi], "|", ms=6, color="black", mew=0.8)
        ax.text(extra, yi + 0.27, r"$\mathit{D}^{-1/2}$", fontsize=8, ha="center")
    if reg == "second" and not isinstance(extra, tuple) and extra:
        ax.plot([val, extra], [yi, yi], color=col, lw=0.6, ls=":", zorder=1)
        ax.plot([extra], [yi], "|", ms=6, color=col, mew=0.8)
        ax.text(extra * 1.08, yi, "ceiling", fontsize=8, va="center")
    ax.text(-0.04, yi + 0.13, l1, transform=ax.get_yaxis_transform(), ha="right", va="center", fontsize=8)
    ax.text(-0.04, yi - 0.20, l2, transform=ax.get_yaxis_transform(), ha="right", va="center", fontsize=8,
            color=MUTED)
ax.axvline(1, color="black", lw=0.6, zorder=1)
log_axis(ax, "x", xlo, xhi)
ax.set_ylim(-0.6, n - 0.4)
ax.set_yticks([])
ax.spines["left"].set_visible(False)
ax.set_xlabel("TON with reservoir / TON without")
# legend for evidence type
h = [plt.Line2D([], [], ls="", marker="o", ms=4.2, mfc="black", mec="black", label="measured"),
     plt.Line2D([], [], ls="", marker="o", ms=4.2, mfc="#888888", mec="black", label="model fitted to data"),
     plt.Line2D([], [], ls="", marker="o", ms=4.2, mfc="white", mec="#888888", label="model / prediction")]
ax.legend(handles=h, loc="lower center", fontsize=8, bbox_to_anchor=(0.32, 1.03), handletextpad=0.2,
          ncol=3, columnspacing=1.0, borderaxespad=0)

num = dict(D=bates["TON_ratio_4h"], C_model=1.0, C_data_allowed_min=min(c_allowed), E_D10=e10["TON_ratio"],
           E_closed=e10["closed_form_D^-1/2"], A_ceiling_100nM=a1["reservoir_ceiling"]["100 nM"],
           F_D10=f1["reservoir_gain"]["50 ppm"]["D=10"], F_ceiling=f1["reservoir_gain"]["50 ppm"]["ceiling (D -> inf)"],
           B_operating=[min(g_op), max(g_op)], B_at_Dstar=[min(g_max), max(g_max)])
save(fig, OUT, "fig9_case_summary", num)
print(num)
