"""Figure 4 - optimal depth; reservoir, dilution or slow addition (brief: P4 briefs, Fig. 4).

(a) TON(T)/dosing bound vs D/sqrt(beta), pure second-order death, beta = 1e2, 1e4, 1e6 (one curve);
(b) best TON(T)/bound vs k_off T at beta = 1e4 for three start states (+ slow-release closed form);
(c) Pareto: product per batch vs TON per metal for dilution, fast reservoir at D*, slow release, constant addition, bound;
(d) regime map: gain of the best reservoir over a batch in (beta, gamma).
Reads p2_sweeps/outputs/{s3c_exchange_start,s3c_slow_release,s3a_beta_scan}.csv and p1_theory/{t5_pareto.csv,
t5_regime_map.npz}; dense curves from tonkit.closed_forms.
"""
from pathlib import Path
import csv

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from tonkit import closed_forms as cf
from tonkit.plotting import style, C, ramp, W2, panel_label, log_axis, save, MUTED

ROOT = Path(__file__).resolve().parents[3]
SW = ROOT / "03_calculations/02_toy_network_sweeps/p2_sweeps/outputs"
P1 = ROOT / "03_calculations/01_analytic_derivations/p1_theory"
OUT = ROOT / "05_reports/figures"
rows = lambda p: list(csv.DictReader(open(p)))
xs, ys = cf.xstar()
gs_ = cf.gstar()
num = {"x_star": xs, "y_star_beta_threshold": ys, "g_star": gs_}

style()
fig = plt.figure(figsize=(W2, 5.0))
g = fig.add_gridspec(2, 2, left=0.085, right=0.925, bottom=0.085, top=0.955, wspace=0.30, hspace=0.40)
ax = [fig.add_subplot(g[i, j]) for i in range(2) for j in range(2)]

# ------------------------------------------------------------- (a) universal optimum curve
a = ax[0]
x = np.logspace(-2, np.log10(50), 400)
for k, beta in enumerate((1e2, 1e4, 1e6)):
    D = x * np.sqrt(beta)
    ok = D >= 1
    eff = np.array([cf.ton_T_mixed(1.0, 0.0, 1.0, beta, 1.0, D=d) for d in D[ok]]) * np.sqrt(beta)
    if k == 1:
        a.plot(x[ok], eff, color=C["second"], lw=1.0, label=r"$\beta$ = $10^4$ (line)", zorder=2)
    else:
        sel = np.arange(0, ok.sum(), 22)
        a.plot(x[ok][sel], eff[sel], "o" if k == 0 else "s", ms=2.8, mfc="white", mec="black", mew=0.6,
               label=(r"$\beta$ = $10^2$" if k == 0 else r"$\beta$ = $10^6$"), zorder=3)
a.axvline(xs, color="#999999", lw=0.5)
a.axhline(gs_, color="#999999", lw=0.5)
a.text(xs * 1.12, 0.03, rf"$\mathit{{D}}^*/\sqrt{{\beta}}$ = {xs:.3f}", fontsize=8, color=MUTED)
a.text(0.012, gs_ + 0.025, f"best fast reservoir: {gs_:.3f}", fontsize=8, color=MUTED)
log_axis(a, "x", 0.01, 50)
a.set_ylim(0, 1.0)
a.set_xlabel(r"scaled depth, $\mathit{D}/\sqrt{\beta}$,   $\beta$ = $\mathit{k}_\mathrm{d2}\mathit{c}_0\mathit{T}$")
a.set_ylabel(r"TON($\mathit{T}$) / dosing bound")
a.legend(loc="upper right", title="second-order death", title_fontsize=8)
panel_label(a, "a")

# ------------------------------------------------------------- (b) start state and slow release
b = ax[1]
s3c = [r for r in rows(SW / "s3c_exchange_start.csv") if float(r["beta"]) == 1e4]
spec = {"eq": (C["second"], "-", "pre-equilibrated"), "X": (C["grey"], "--", "charged active"),
        "R": (C["release"], "-", "charged dormant")}
num["b_best"] = {}
for st, (col, ls, lab) in spec.items():
    d = np.array(sorted((float(r["koffT"]), float(r["eff"])) for r in s3c if r["start"] == st))
    b.plot(d[:, 0], d[:, 1], color=col, ls=ls, lw=1.0, marker="o", ms=2.4, mfc="white", mec=col, mew=0.6, label=lab)
    num["b_best"][lab] = float(d[:, 1].max())
sr = np.array(sorted((float(r["koffT"]), float(r["eff"])) for r in rows(SW / "s3c_slow_release.csv")
                     if float(r["beta"]) == 1e4))
kk = np.logspace(-2, 3, 300)
bound = cf.dosing_bound_P(1.0, 0.0, 1.0, 1e4, 1.0)
b.plot(kk, [cf.slow_release_P(1.0, 1.0, 1e4, k, 1.0) / bound for k in kk], color="black", lw=0.7,
       ls=(0, (1, 1.4)), label=r"$\mathit{k}_\mathrm{on}$ = 0, closed form")
b.plot(sr[:, 0], sr[:, 1], "s", ms=3.0, color="black", label=r"$\mathit{k}_\mathrm{on}$ = 0, kinetic model")
kopt, Popt = cf.slow_release_opt(1.0, 1.0, 1e4, 1.0)
num["b_slow_release_opt_koffT"] = float(kopt); num["b_slow_release_opt_eff"] = float(Popt / bound)
b.axhline(gs_, color="#999999", lw=0.5)
log_axis(b, "x", 0.01, 1e4)
b.set_ylim(0, 1.45); b.set_yticks([0, 0.2, 0.4, 0.6, 0.8, 1.0])
b.set_xlabel(r"release rate, $\mathit{k}_\mathrm{off}\mathit{T}$")
b.set_ylabel(r"best TON($\mathit{T}$) / dosing bound")
b.legend(loc="upper center", ncol=2, title=r"second-order death, $\beta$ = $10^4$", title_fontsize=8,
         columnspacing=1.0, fontsize=8)
panel_label(b, "b")

# ------------------------------------------------------------- (c) Pareto front
c = ax[2]
beta = np.logspace(-1.5, 6.5, 400)
Pn_batch, th_batch = np.log1p(beta), np.log1p(beta) / beta
c.plot(th_batch, Pn_batch, color=C["grey"], lw=1.2, label="batch (dilution)")
bres = beta[beta >= ys]
c.plot(gs_ / np.sqrt(bres), gs_ * np.sqrt(bres), color=C["second"], lw=1.0, label=r"fast reservoir at $\mathit{D}^*$")
sr_eff = Popt / bound
c.plot(sr_eff / np.sqrt(bres), sr_eff * np.sqrt(bres), color=C["release"], lw=1.0, label="slow release")
Pf = np.array([cf.const_feed_P(1.0, 1.0, bb, 1.0) for bb in beta])
c.plot(Pf / beta, Pf, color=C["feed"], lw=1.0, label="constant addition")
c.plot(1 / np.sqrt(beta), np.sqrt(beta), color="black", lw=0.6)
c.text(0.36, 4.6, "dosing bound", fontsize=8, rotation=-29, rotation_mode="anchor", ha="center", va="bottom")
t5 = rows(P1 / "t5_pareto.csv")
for key, col in (("batch", C["grey"]), ("fastres", C["second"]), ("release", C["release"]), ("feed", C["feed"])):
    pts = np.array([(float(r["theta"]), float(r[f"Pn_{key}"])) for r in t5 if r[f"Pn_{key}"] != "nan"])
    c.plot(pts[:, 0], pts[:, 1], "o", ms=2.6, mfc="white", mec=col, mew=0.6, zorder=4)
c.annotate("", xy=(0.4, 0.45), xytext=(0.012, 2.6),
           arrowprops=dict(arrowstyle="-|>", color=MUTED, lw=0.6, mutation_scale=6))
c.text(0.03, 1.0, "less catalyst", fontsize=8, color=MUTED, rotation=-22)
log_axis(c, "x", 1e-3, 1.2)
log_axis(c, "y", 0.3, 1e3)
c.set_xlabel(r"TON per metal, TON($\mathit{T}$)/($\mathit{k}_\mathrm{P}\mathit{T}$)")
c.set_ylabel(r"product per batch, $\mathit{P}\mathit{k}_\mathrm{d2}/\mathit{k}_\mathrm{P}$")
c.legend(loc="upper right", fontsize=8)
panel_label(c, "c")

# ------------------------------------------------------------- (d) regime map
d = ax[3]
M = np.load(P1 / "t5_regime_map.npz")
B, Gm, G = M["betas"], M["gammas"], M["G_res"]
lg = np.log10(np.clip(G, 1e-12, None))
levels = [0, 0.25, 0.5, 0.75, 1.0, 1.25, 1.5, 1.75, 2.0, 2.25]
cmap = matplotlib.colors.LinearSegmentedColormap.from_list("v", ["#ffffff", C["second"], "#5a2000"])
cs = d.contourf(np.log10(B), np.log10(Gm), lg, levels=levels, cmap=cmap, extend="max")
d.contour(np.log10(B), np.log10(Gm), lg, levels=[0.05], colors="black", linewidths=0.7)
bb = np.linspace(np.log10(B).min(), np.log10(B).max(), 10)
d.plot(bb, bb, color="black", lw=0.6, ls="--")
d.text(2.55, 2.05, r"$\rho$ = 1", fontsize=8, rotation=0)
d.text(-0.85, 2.55, "first-order death\ndominates", fontsize=8, va="center")
d.text(-0.85, -2.5, "no gain", fontsize=8, va="center")
d.text(1.25, -1.0, "gain\n= 1.1", fontsize=8, va="center")
d.text(4.0, -2.3, "reservoir helps", fontsize=8, color="white", ha="center")
d.set_xlim(np.log10(B).min(), np.log10(B).max()); d.set_ylim(np.log10(Gm).min(), np.log10(Gm).max())
d.set_xlabel(r"$\log_{10}\beta$,   $\beta$ = $\mathit{k}_\mathrm{d2}\mathit{c}_0\mathit{T}$")
d.set_ylabel(r"$\log_{10}\gamma$,   $\gamma$ = $\mathit{k}_\mathrm{d1}\mathit{T}$")
cb = fig.colorbar(cs, ax=d, pad=0.02, fraction=0.05, ticks=[0, 0.5, 1, 1.5, 2])
cb.ax.set_yticklabels(["1", "3", "10", "30", "100"])
cb.set_label("TON($\\mathit{T}$) gain over batch", fontsize=8)
cb.outline.set_linewidth(0.5)
num["d_beta_range"] = [float(B.min()), float(B.max())]; num["d_gamma_range"] = [float(Gm.min()), float(Gm.max())]
num["d_max_gain"] = float(G.max())
panel_label(d, "d")

save(fig, OUT, "fig4_optimum", num)
print(num)
