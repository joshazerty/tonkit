"""SI figures S1-S12 in the house style (P4, 2026-10-13). Map: P4 briefs section 6.

Inputs are saved outputs only (P1 outputs and data files, P2 sweep csv/npz, P3 out/*.json|csv including the
P4 exports b7_*, c6_*, e4_*) plus tonkit closed forms. Writes 05_reports/figures/si/figS*.{pdf,png} and
figS*_numbers.json. Run: python3 si_figures.py [S1 S2 ...] (default: all).
"""
from pathlib import Path
import csv, json, re, sys
from collections import defaultdict

import matplotlib
import matplotlib.ticker
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.special import exp1

from tonkit import closed_forms as cf
from tonkit.plotting import style, C, ramp, W2, panel_label, log_axis, save, MUTED

ROOT = Path(__file__).resolve().parents[3]
CALC = ROOT / "03_calculations"
P1 = CALC / "01_analytic_derivations/p1_theory"
SW = CALC / "02_toy_network_sweeps/p2_sweeps/outputs"
GI = CALC / "02_toy_network_sweeps/p2_gillespie"
LC = CALC / "03_literature_cases"
OUT = ROOT / "05_reports/figures/si"
rows = lambda p: list(csv.DictReader(open(p)))
fl = float
style()


def grid(nr, nc, h, wspace=0.34, hspace=0.42, left=0.08, right=0.98, bottom=None, top=None):
    fig = plt.figure(figsize=(W2, h))
    g = fig.add_gridspec(nr, nc, left=left, right=right, bottom=bottom or 0.42 / h, top=top or 1 - 0.28 / h,
                         wspace=wspace, hspace=hspace)
    return fig, [fig.add_subplot(g[i, j]) for i in range(nr) for j in range(nc)]


def letters(axs, dx=-0.40):
    for a, l in zip(axs, "abcdefghij"):
        panel_label(a, l, dx=dx)


def ccdf(x):
    x = np.sort(np.asarray(x, float)); return x, 1 - np.arange(len(x)) / len(x)


# ---------------------------------------------------------------------------------------------- S1
def S1():
    S = np.load(GI / "p2_gillespie_samples.npz"); summ = rows(GI / "p2_gillespie_summary.csv")
    fig, ax = grid(2, 2, 5.0)
    a, b, c, d = ax
    p = S["A1_p_exact"]; n = np.arange(len(p))
    a.plot(n, p, color="black", lw=1.0, label="exact law")
    for i, (k, mk, col, lab) in enumerate((("A1_N0", "o", C["grey"], "no reservoir"), ("A1_NR", "s", C["second"], "reservoirs"),
                                           ("A1_Nt", "^", C["first"], r"reservoirs, $\mathit{k}_\mathrm{on}(\mathit{t})$"))):
        h = np.bincount(S[k], minlength=len(p))[:len(p)] / len(S[k])
        sel = (n % 6 == 2 * i) & (n <= 150) & (h > 0)
        a.plot(n[sel], h[sel], mk, ms=2.8, mfc="white", mec=col, mew=0.6, label="stochastic, " + lab)
    a.set_yscale("log"); log_axis(a, "y", 1e-5, 0.1); a.set_xlim(0, 150)
    a.set_xlabel(r"turnovers before death, $\mathit{n}$"); a.set_ylabel(r"$\mathit{P}(\mathit{N}$ = $\mathit{n})$")
    a.legend(loc="lower left", fontsize=8)
    for k, col, lab in (("A1_t0", "black", "no reservoir"), ("A1_tR", C["second"], "reservoirs")):
        x, y = ccdf(S[k]); sel = np.linspace(0, len(x) - 1, 3000).astype(int)
        b.plot(x[sel], y[sel], color=col, lw=1.0, label=lab)
    log_axis(b, "x", 0.1, 3e3); b.set_ylim(0, 1.02)
    b.set_xlabel(r"lifetime, $\mathit{t}$ (model time)"); b.set_ylabel(r"$\mathit{P}(\tau \geq \mathit{t})$"); b.legend(loc="lower left")
    A2 = [r for r in summ if r["part"] == "A2"]
    topo = defaultdict(list)
    for r in A2:
        topo[r["case"].replace("cycle ", "")].append((fl(r["K_R"]), fl(r["mean_N"]), fl(r["se_N"])))
    ex = fl(A2[0]["exact_mean_N"])
    for i, (k, v) in enumerate(sorted(topo.items())):
        v = np.array(sorted(v)); off = 1 + 0.12 * (i - 1)
        c.errorbar((v[:, 0] + 1) * off, v[:, 1], yerr=2 * v[:, 2], fmt="os^"[i], ms=3.2, mfc="white", color=[C["first"], C["second"], C["grey"]][i],
                   mew=0.7, lw=0.7, capsize=1.5, label=re.sub(r"src (\w) att (\w)", r"death from \1, R on \2", k))
    c.axhline(ex, color="black", lw=0.7, ls="--"); c.text(1.1, ex + 0.75, f"exact {ex:.2f}", fontsize=8)
    log_axis(c, "x", 0.7, 2e3); c.set_ylim(96, 102)
    c.set_xlabel(r"1 + $\mathit{K}_\mathrm{R}$"); c.set_ylabel(r"mean $\mathit{N}$ (± 2 SE)"); c.legend(loc="lower right", fontsize=8)
    Bs = [r for r in summ if r["part"] == "B"]
    for lab, key, col, mk in (("first-order control", "first-order", C["first"], "o"), ("second order", "second order", C["second"], "s")):
        rr = [r for r in Bs if key in r["case"]]
        K = np.array([fl(r["K_R"]) for r in rr]); m = np.array([fl(r["mean_N"]) for r in rr])
        ref = np.array([fl(r["ode_TON_inf"]) for r in rr])
        se = np.array([fl(re.search(r"SE ([0-9.]+)", r["note"]).group(1)) for r in rr])
        d.errorbar(K + 1, 100 * (m / ref - 1), yerr=200 * se / ref, fmt=mk, ms=3.2, mfc="white", color=col, mew=0.7, lw=0.7,
                   capsize=1.5, label=lab)
    d.axhline(0, color="black", lw=0.6)
    log_axis(d, "x", 0.7, 200); d.set_ylim(-5, 5)
    d.set_xlabel(r"1 + $\mathit{K}_\mathrm{R}$"); d.set_ylabel("stochastic mean vs ODE (%, ± 2 SE)"); d.legend(loc="upper right", fontsize=8)
    letters(ax)
    save(fig, OUT, "figS1_nogo_stochastic", dict(exact_mean_A2=ex))


# ---------------------------------------------------------------------------------------------- S2
def S2():
    txt = (P1 / "outputs/t2_time_dependent_branching.txt").read_text()
    conv = [fl(x) for x in re.findall(r"\(conversion ([0-9.]+)\)", txt)]
    dev = [fl(x) for x in re.findall(r"max \|P_inf/P_inf\(K_R=0\) - 1\| = ([0-9.e+-]+)", txt)]
    c0s = [fl(x) for x in re.findall(r"c0 = ([0-9.e+-]+) M: predicted", txt)]
    fig, ax = grid(1, 3, 2.55, wspace=0.42, left=0.07)
    a, b, c = ax
    a.plot([100 * x for x in conv], dev, "o", ms=4, mfc="white", mec="black", mew=0.8, label="37 reservoir variants (max)")
    a.plot([100 * x for x in conv], [c / 0.1 for c in c0s], "s", ms=3.4, color=C["grey"], label=r"$\mathit{c}_0/\mathit{S}_0$")
    a.set_yscale("log"); log_axis(a, "y", 1e-4, 1e-2); a.set_xlim(0, 100)
    a.set_xlabel("final conversion (%)"); a.set_ylabel(r"max |$\mathit{P}_\infty$ change| with a reservoir"); a.legend(loc="upper left", fontsize=8)
    pts = []
    for m in re.finditer(r"ks = ([0-9.e+-]+) s-1.*?K_R=0: ODE ([0-9.]+).*?K_R=10: ODE ([0-9.]+).*?K_R=100: ODE ([0-9.]+)", txt):
        ks = fl(m.group(1)); tau0 = 1000 / (100 / 101)
        for K, ton in zip((0, 10, 100), m.groups()[1:]):
            pts.append((ks * tau0 * (1 + K * 100 / 101), fl(ton) / 1000, K))
    z = np.logspace(-3, 1.5, 200)
    x_ = 1 / z
    with np.errstate(over="ignore", invalid="ignore"):
        psi = np.where(x_ > 50, 1 - 1 / x_ + 2 / x_**2 - 6 / x_**3, x_ * np.exp(np.minimum(x_, 50)) * exp1(x_))
    b.plot(z, psi, color="black", lw=1.0, label=r"$\Psi(\mathit{z})$")
    for K, col, mk in ((0, C["grey"], "o"), (10, C["clock"], "s"), (100, C["first"], "^")):
        pp = np.array([p for p in pts if p[2] == K])
        b.plot(pp[:, 0], pp[:, 1], mk, ms=3.4, mfc="white", mec=col, mew=0.8, label=rf"kinetic model, $\mathit{{K}}_\mathrm{{R}}$ = {K}")
    log_axis(b, "x", 1e-3, 30); b.set_ylim(0, 1.05)
    b.set_xlabel(r"$\mathit{z}$ = $\lambda\mathit{D}\tau_0$"); b.set_ylabel("TON / TON(no clock)"); b.legend(loc="lower left", fontsize=8)
    pp = [(fl(k), fl(t)) for k, t in re.findall(r"K_R = +([0-9]+): ODE TON = ([0-9.]+)", txt)]
    D = np.array([1 + k for k, _ in pp]); T = np.array([t for _, t in pp])
    Dd = np.logspace(0, 2.1, 50)
    c.plot(Dd, T[0] / np.sqrt(Dd), color="black", lw=0.9, ls="--", label=r"TON(1)$\,\mathit{D}^{-1/2}$")
    c.plot(D, T, "o", ms=3.6, color=C["clock"], mec="black", mew=0.4, label="kinetic model")
    c.set_xscale("log"); c.set_yscale("log"); c.set_xlim(0.8, 150); c.set_ylim(2.5, 60)
    c.set_yticks([3, 10, 30], ["3", "10", "30"]); c.yaxis.set_minor_formatter(matplotlib.ticker.NullFormatter()); c.xaxis.set_minor_formatter(matplotlib.ticker.NullFormatter()); c.set_xticks([1, 10, 100], ["1", "10", r"$\mathregular{10^2}$"])
    c.set_xlabel(r"reservoir depth, $\mathit{D}$"); c.set_ylabel("TON"); c.legend(loc="lower left", fontsize=8)
    letters(ax, dx=-0.36)
    save(fig, OUT, "figS2_time_dependent_branching", dict(conversion=conv, max_dev=dev, poison=pp))


# ---------------------------------------------------------------------------------------------- S3
def S3():
    fig, ax = grid(1, 3, 2.55, wspace=0.40, left=0.07)
    a, b, c = ax
    Dd = np.logspace(0, 4, 200)
    for rho, col in zip((0.1, 10.0, 1e3), ramp(C["mixed"], 3)):
        g = [cf.ton_inf_mixed(1, 1, rho, 1, D=D) / cf.ton_inf_mixed(1, 1, rho, 1) for D in Dd]
        a.plot(Dd, g, color=col, lw=1.0, label=rf"$\rho$ = {rho:g}")
        a.axhline(rho / np.log1p(rho), color=col, lw=0.5, ls=":")
    a.plot(Dd, Dd, color="black", lw=0.6, ls=(0, (1, 1.5)))
    log_axis(a, "x", 1, 1e4); log_axis(a, "y", 0.8, 4e3)
    a.set_xlabel(r"depth, $\mathit{D}$"); a.set_ylabel(r"TON$_\infty$ gain"); a.legend(loc="upper left", fontsize=8)
    a.text(0.97, 0.05, r"dotted: ceilings $\rho$/ln(1 + $\rho$)", transform=a.transAxes, ha="right", fontsize=8, color=MUTED)
    s4b = defaultdict(list)
    for r in rows(SW / "s4b_decaying_reservoir.csv"):
        if fl(r["rho"]) == 10.0:
            s4b[fl(r["ratio"])].append((fl(r["D"]), fl(r["TON_ode"])))
    kd1, c0 = 1e-5, 1e-3
    for q, col in zip((0.0, 0.3, 1.0, 3.0), ["black"] + ramp(C["mixed"], 3)[::-1]):
        pts = np.array(sorted(s4b[q])); g0 = cf.ton_inf_mixed(1, kd1, 10 * kd1 / c0, c0, kdR=q * kd1)
        b.plot(Dd, [cf.ton_inf_mixed(1, kd1, 10 * kd1 / c0, c0, D=D, kdR=q * kd1) / g0 for D in Dd], color=col, lw=1.0,
               label="no decay" if q == 0 else rf"$\mathit{{k}}_\mathrm{{dR}}$ = {q:g} $\tilde{{\mathit{{k}}}}_\mathrm{{d1}}$")
        b.plot(pts[:, 0], pts[:, 1] / pts[0, 1], "o", ms=2.4, mfc="white", mec=col, mew=0.6)
    log_axis(b, "x", 1, 1e4); log_axis(b, "y", 0.5, 8)
    b.set_xlabel(r"depth, $\mathit{D}$"); b.set_ylabel(r"TON$_\infty$ gain"); b.legend(loc="lower right", fontsize=8, title=r"$\rho$ = 10", title_fontsize=8)
    s4c = defaultdict(list)
    for r in rows(SW / "s4c_cross_deactivation.csv"):
        if fl(r["rho"]) == 1e3:
            s4c[fl(r["xr"])].append((fl(r["D"]), fl(r["TON_ode"])))
    kd2 = 1e3 * kd1 / c0
    sel = [0.0, 0.5, 1.0, 2.0, 4.0]
    for xr, col in zip(sel, ["black", ramp(C["second"], 2)[0], C["grey"], ramp(C["first"], 2)[0], C["first"]]):
        pts = np.array(sorted(s4c[xr])); g0 = cf.ton_inf_mixed(1, kd1, kd2, c0)
        b_ = [cf.ton_inf_mixed(1, kd1, kd2, c0, D=D, kx=xr * kd2 / 2) / g0 for D in Dd]
        c.plot(Dd, b_, color=col, lw=1.0)
        c.text(2.5e3, b_[-1] * 1.18, f"{xr:g}", color=col, fontsize=8, ha="center", va="bottom")
        c.plot(pts[:, 0], pts[:, 1] / pts[0, 1], "o", ms=2.4, mfc="white", mec=col, mew=0.6)
    log_axis(c, "x", 1, 1e4); log_axis(c, "y", 0.2, 300)
    c.set_xlabel(r"depth, $\mathit{D}$"); c.set_ylabel(r"TON$_\infty$ gain"); c.text(0.03, 0.97, r"$\rho$ = $10^3$; labels: $\mathit{k}_\mathrm{x}$ / threshold," + "\n" + r"threshold = $\mathit{k}_\mathrm{d2}\mathit{f}_X$/2", transform=c.transAxes, fontsize=8, va="top")
    letters(ax, dx=-0.36)
    save(fig, OUT, "figS3_order_rule_variants", {})


# ---------------------------------------------------------------------------------------------- S4
def S4():
    fig, ax = grid(2, 3, 4.9, wspace=0.42, left=0.07)
    a, b, c, d, e, f = ax
    xs, ys = cf.xstar(); gs_ = cf.gstar()
    s3a = rows(SW / "s3a_beta_scan.csv")
    B = np.array([fl(r["beta"]) for r in s3a])
    a.plot(B, [fl(r["D_ode"]) for r in s3a], "o", ms=3, mfc="white", mec="black", mew=0.6, label="kinetic model")
    bb = np.logspace(-1, 8, 200)
    a.plot(bb, np.maximum(1, xs * np.sqrt(bb)), color=C["second"], lw=1.0, label=r"max(1, 0.505$\sqrt{\beta}$)")
    log_axis(a, "x", 0.1, 1e8, every=2); log_axis(a, "y", 0.7, 1e4)
    a.set_xlabel(r"$\beta$"); a.set_ylabel(r"optimal depth $\mathit{D}^*$"); a.legend(loc="upper left", fontsize=8)
    effs = {k: [] for k in ("batch", "fast", "rel", "feed")}
    bs = np.logspace(0.7, 7, 40)
    for bv in bs:
        bound = 1 / np.sqrt(bv)
        effs["batch"].append(cf.ton_T_mixed(1, 0, bv, 1, 1, D=1) / bound)
        effs["fast"].append(cf.ton_T_mixed(1, 0, bv, 1, 1, D=max(1, xs * np.sqrt(bv))) / bound)
        effs["rel"].append(cf.slow_release_opt(1, bv, 1, 1)[1] / bound)
        effs["feed"].append(cf.const_feed_P(1, bv, 1, 1) / bound)
    for k, col, lab in (("batch", C["grey"], "batch"), ("fast", C["second"], r"fast reservoir at $\mathit{D}^*$"),
                        ("rel", C["release"], "slow release, optimal"), ("feed", C["feed"], "constant addition")):
        b.plot(bs, effs[k], color=col, lw=1.0, label=lab)
    b.plot(B, [fl(r["eff"]) for r in s3a], "o", ms=2.6, mfc="white", mec=C["second"], mew=0.6)
    log_axis(b, "x", 3, 1e7, every=2); b.set_ylim(0, 1.03)
    b.set_xlabel(r"$\beta$"); b.set_ylabel("TON($\\mathit{T}$) / dosing bound"); b.legend(loc="lower left", fontsize=8)
    s3b = rows(SW / "s3b_gamma_scan.csv")
    G = np.array([fl(r["gamma"]) for r in s3b])
    c.plot(np.maximum(G, 1e-3), [fl(r["eff"]) for r in s3b], "-o", color=C["mixed"], ms=2.8, mfc="white", mec=C["mixed"], mew=0.6, lw=1.0)
    log_axis(c, "x", 1e-3, 1e3, every=2); c.set_ylim(0, 1.0)
    c.set_xlabel(r"$\gamma$ = $\mathit{k}_\mathrm{d1}\mathit{T}$ (β = $10^4$)"); c.set_ylabel("TON($\\mathit{T}$) / dosing bound, at $\\mathit{D}^*$")
    kk = np.logspace(-1, 2.5, 200)
    for bv, col in zip((1e2, 1e4, 1e6), ramp(C["release"], 3)):
        d.plot(kk, [cf.slow_release_P(1, bv, 1, k, 1) * np.sqrt(bv) for k in kk], color=col, lw=1.0, label=rf"$\beta$ = $10^{{{int(np.log10(bv))}}}$")
    sr = rows(SW / "s3c_slow_release.csv")
    for bv, col in zip((1e2, 1e4), ramp(C["release"], 3)[:2]):
        pp = np.array([(fl(r["koffT"]), fl(r["eff"])) for r in sr if fl(r["beta"]) == bv])
        d.plot(pp[:, 0], pp[:, 1], "s", ms=2.8, mfc="white", mec=col, mew=0.6)
    log_axis(d, "x", 0.1, 300); d.set_ylim(0, 1.0)
    d.set_xlabel(r"$\mathit{k}_\mathrm{off}\mathit{T}$ ($\mathit{k}_\mathrm{on}$ = 0, dormant start)"); d.set_ylabel("TON($\\mathit{T}$) / dosing bound"); d.legend(loc="lower center", fontsize=8)
    Yn = np.linspace(0.2, 8, 300)
    e.plot(Yn, np.expm1(Yn), color=C["grey"], lw=1.0, label="batch")
    e.plot(Yn, np.where(Yn > np.log1p(ys), (Yn / gs_) ** 2, np.expm1(Yn)), color=C["second"], lw=1.0, label=r"fast reservoir at $\mathit{D}^*$")
    e.plot(Yn, Yn ** 2, color="black", lw=0.6, label="bound (slow addition)")
    e.axvline(np.log1p(ys), color="#999999", lw=0.5); e.text(np.log1p(ys) + 0.15, 1.5e3, f"batch fastest\nbelow {np.log1p(ys):.2f}", fontsize=8, color=MUTED)
    e.set_yscale("log"); log_axis(e, "y", 0.1, 5e3)
    e.set_xlabel(r"target product, $\mathit{Y}\mathit{k}_\mathrm{d2}/\mathit{k}_\mathrm{P}$"); e.set_ylabel(r"time needed, $\mathit{k}_\mathrm{d2}\mathit{c}_0\mathit{t}$")
    e.legend(loc="lower right", fontsize=8)
    s3c = [r for r in rows(SW / "s3c_exchange_start.csv") if fl(r["beta"]) == 100]
    for st, col, ls, lab in (("eq", C["second"], "-", "pre-equilibrated"), ("X", C["grey"], "--", "charged active"), ("R", C["release"], "-", "charged dormant")):
        pp = np.array(sorted((fl(r["koffT"]), fl(r["eff"])) for r in s3c if r["start"] == st))
        f.plot(pp[:, 0], pp[:, 1], ls, color=col, lw=1.0, marker="o", ms=2.4, mfc="white", mec=col, mew=0.6, label=lab)
    log_axis(f, "x", 0.01, 1e4, every=2); f.set_ylim(0, 1.0)
    f.set_xlabel(r"$\mathit{k}_\mathrm{off}\mathit{T}$ ($\beta$ = 100)"); f.set_ylabel("best TON($\\mathit{T}$) / bound"); f.legend(loc="lower right", fontsize=8)
    letters(ax, dx=-0.36)
    save(fig, OUT, "figS4_optimum_details", dict(threshold_Y=float(np.log1p(ys)), y_star=ys))


# ---------------------------------------------------------------------------------------------- S5
def S5():
    fig, ax = grid(2, 2, 4.9)
    a, b, c, d = ax
    s4a = defaultdict(list)
    for r in rows(SW / "s4a_attachment_source.csv"):
        if fl(r["rho"]) == 1e3:
            s4a[(r["src"], r["att"])].append((fl(r["K_R"]), fl(r["TON_ode"]), fl(r["TON_closed"]), fl(r["D"])))
    for (src, att), col, mk in zip(sorted(s4a), [C["second"], C["mixed"], C["first"], "black"], "os^v"):
        pp = np.array(sorted(s4a[(src, att)]))
        a.plot(pp[:, 0] + 1, pp[:, 2] / pp[0, 2], color=col, lw=1.0)
        a.plot(pp[:, 0] + 1, pp[:, 1] / pp[0, 1], mk, ms=2.8, mfc="white", mec=col, mew=0.6, label=f"death from {src}, R on {att}")
    log_axis(a, "x", 0.8, 2e4); log_axis(a, "y", 0.8, 300)
    a.set_xlabel(r"1 + $\mathit{K}_\mathrm{R}$"); a.set_ylabel(r"TON$_\infty$ gain ($\rho$ = $10^3$)"); a.legend(loc="upper left", fontsize=8)
    s5a = [r for r in rows(SW / "s5a_depth.csv") if fl(r["K_R"]) >= 0]
    D = np.array([fl(r["D"]) for r in s5a])
    t0 = s5a[0]
    b.plot(D, [fl(r["TOF_x_D_over_TOF0"]) for r in s5a], "-o", color="black", ms=2.6, mfc="white", lw=0.8, label=r"TOF × $\mathit{D}$ / TOF$_0$")
    b.plot(D, [fl(r["TON_first"]) / fl(t0["TON_first"]) for r in s5a], "--s", color=C["first"], ms=2.6, mfc="white", lw=0.8,
           label=r"TON$_\infty$ (first order) / TON$_\infty$($\mathit{D}$ = 1)")
    b.plot(D, [fl(r["thalf_first"]) / fl(t0["thalf_first"]) / fl(r["D"]) for r in s5a], ":^", color=C["grey"], ms=2.6, mfc="white", lw=0.8,
           label=r"$\mathit{t}_{1/2}$ ratio / $\mathit{D}$ (first order)")
    log_axis(b, "x", 0.8, 2e4); b.set_ylim(0.9, 1.1)
    b.set_xlabel(r"depth, $\mathit{D}$ (energetic-span profile)"); b.set_ylabel("ratio"); b.legend(loc="lower left", fontsize=8)
    s5c = rows(SW / "s5c_map.csv")
    dg = np.array([fl(r["dGdim"]) for r in s5c])
    c.plot(dg, [fl(r["dG_R_best_ode"]) for r in s5c], "o", ms=3.2, mfc="white", mec="black", mew=0.7, label="kinetic model optimum")
    c.plot(dg, [fl(r["dG_R_pred"]) for r in s5c], color=C["second"], lw=1.0, label=r"from $\mathit{D}^*$ = 0.505$\sqrt{\beta}$")
    c.set_xlabel(r"barrier of 2 I2 → dead dimer (kcal mol$^{-1}$)"); c.set_ylabel(r"optimal $\Delta\mathit{G}_\mathrm{R}$ (kcal mol$^{-1}$)"); c.legend(loc="upper right", fontsize=8)
    d.plot(dg, [fl(r["gain_ode"]) for r in s5c], "-o", color=C["second"], ms=3, mfc="white", lw=1.0)
    d.set_yscale("log"); log_axis(d, "y", 0.8, 80); d.axhline(1, color="#999999", lw=0.5)
    d.set_xlabel(r"barrier of 2 I2 → dead dimer (kcal mol$^{-1}$)"); d.set_ylabel("TON($\\mathit{T}$) gain at the optimum")
    letters(ax)
    save(fig, OUT, "figS5_attachment_profiles", {})


# ---------------------------------------------------------------------------------------------- S6
def S6():
    fig, ax = grid(1, 2, 2.7, wspace=0.32)
    a, b = ax
    lad = defaultdict(list)
    for r in rows(SW / "s4d_ligand_ladder.csv"):
        lad[(r["a"], r["b"], r["mode"])].append((10 ** fl(r["log_L"]), fl(r["TON_ode"])))
    for (aa, bb, mode), col in zip([("1", "0", "mixed"), ("1", "1", "mixed"), ("0", "0", "mixed"), ("0", "1", "mixed")],
                                   [C["first"], C["mixed"], "black", C["grey"]]):
        pp = np.array(sorted(lad[(aa, bb, mode)]))
        a.plot(pp[:, 0], pp[:, 1], "-o", color=col, ms=2.4, mfc="white", mec=col, mew=0.6, lw=1.0,
               label=rf"turnover from B{aa}, death from B{bb}  ($\Delta\mathit{{n}}_\mathrm{{L}}$ = {(int(aa) - int(bb)) or 0:+d})".replace("+0", "0").replace("-1", "\u22121"))
    log_axis(a, "x", 2e-3, 5e2); log_axis(a, "y", 0.5, 1e6, every=2)
    a.set_xlabel(r"additive, $\mathit{K}_1$[L]"); a.set_ylabel(r"TON$_\infty$ (mixed-order death)"); a.legend(loc="upper left", fontsize=8)
    s5d = rows(SW / "s5d_ton_control.csv")
    keys = [k for k in s5d[0] if k != "label"]
    x = np.arange(len(keys))
    for i, (r, col) in enumerate(zip([s5d[0], s5d[1]], [C["first"], C["mixed"]])):
        b.bar(x + (i - 0.5) * 0.38, [fl(r[k]) for k in keys], width=0.38, color=col, label=r["label"])
    b.axhline(0, color="black", lw=0.5)
    b.set_xticks(x, [k.split(":")[1] for k in keys], rotation=45, ha="right", fontsize=8)
    b.set_ylabel(r"degree of TON control, $\mathit{X}_\mathrm{TON}$"); b.legend(loc="lower left", fontsize=8)
    letters(ax)
    save(fig, OUT, "figS6_additives_ton_control", {r["label"]: {k: fl(r[k]) for k in keys} for r in s5d})


# ---------------------------------------------------------------------------------------------- S7
def S7():
    fig, ax = grid(1, 2, 2.7, wspace=0.32)
    a, b = ax
    s2 = [r for r in rows(SW / "s2_loading.csv") if fl(r["K_R"]) == 0]
    c0 = np.array([fl(r["c0"]) for r in s2])
    for key, col, lab, ls in (("TON_inf", "black", r"TON$_\infty$ (catalyst-limited)", "-"), ("TON_T", C["first"], r"TON($\mathit{T}$)", "--"),
                              ("TON_cap", C["second"], r"TON$_\mathrm{cap}$ ($\mathit{S}_0$ = 0.1 M)", "-.")):
        a.plot(c0, [fl(r[key]) for r in s2], ls, color=col, lw=1.0, label=lab)
    a.plot(c0, [fl(r["cap"]) for r in s2], color="#999999", lw=0.5, ls=":")
    a.text(1e-3, 600, r"cap $\mathit{S}_0/\mathit{c}_0$", color=MUTED, fontsize=8, rotation=-33, ha="center", va="center", rotation_mode="anchor")
    log_axis(a, "x", 1e-9, 0.1, every=2); log_axis(a, "y", 0.1, 1e6, every=2)
    a.set_xlabel(r"$\mathit{c}_0$ (M)"); a.set_ylabel("TON"); a.legend(loc="lower left", fontsize=8)
    for key, col, lab, ls in (("s_TON_inf", "black", r"TON$_\infty$", "-"), ("s_TON_T", C["first"], r"TON($\mathit{T}$)", "--"),
                              ("s_TON_cap", C["second"], r"TON$_\mathrm{cap}$", "-.")):
        b.plot(c0, [fl(r[key]) for r in s2], ls, color=col, lw=1.0, label=lab)
    unus = [fl(r["c0"]) for r in s2 if r["usable"] in ("0", "False")]
    if unus:
        b.axvspan(min(unus), max(unus), color="#eeeeee", lw=0, zorder=0)
        b.text(np.sqrt(min(unus) * max(unus)), -0.08, "TON$_\\mathrm{cap}$ above\n50 % of cap", fontsize=8, ha="center", va="top", color=MUTED)
    log_axis(b, "x", 1e-9, 0.1, every=2); b.set_ylim(-1.1, 0.1)
    b.set_xlabel(r"$\mathit{c}_0$ (M)"); b.set_ylabel(r"loading slope, $\mathit{s}$"); b.legend(loc="lower left", fontsize=8)
    letters(ax)
    save(fig, OUT, "figS7_loading_slopes", {})


# ---------------------------------------------------------------------------------------------- S8
def S8():
    B = LC / "caseB_cuh/out"
    fig = plt.figure(figsize=(W2, 4.1))
    g = fig.add_gridspec(2, 5, left=0.095, right=0.99, bottom=0.17, top=0.92, wspace=0.48, hspace=0.30)
    num = {}
    rep = rows(B / "b2_reproduce.csv")
    for j in range(5):
        d = rows(B / f"b7_ds{j+1}_data.csv"); m = rows(B / f"b7_ds{j+1}_model.csv")
        td = np.array([fl(r["t_s"]) for r in d]) / 3600; tm = np.array([fl(r["t_s"]) for r in m]) / 3600
        st = max(1, len(td) // 30)
        a1 = fig.add_subplot(g[0, j]); a2 = fig.add_subplot(g[1, j], sharex=a1)
        for k, v, col in (("cyclopentene", "CP", "black"), ("(cyclopentyl)Bpin", "P", C["grey"])):
            a1.plot(td[::st], [fl(r[k]) for r in d][::st], "o", ms=1.8, mfc="white", mec=col, mew=0.5)
            a1.plot(tm, [fl(r[v]) for r in m], color=col, lw=0.9)
        for k, v, col in (("LCu(H2Bpin)", "R", C["second"]), ("LCu(cyclopentyl)", "LCuCp", C["first"])):
            a2.plot(td[::st], [1e3 * fl(r[k]) for r in d][::st], "o", ms=1.8, mfc="white", mec=col, mew=0.5)
            a2.plot(tm, [1e3 * fl(r[v]) for r in m], color=col, lw=0.9)
        a1.set_title(f"DS{j+1} (S{7+j} → S{25+j})", fontsize=8)
        plt.setp(a1.get_xticklabels(), visible=False)
        a2.set_xlabel("time (h)")
        if j == 0:
            a1.set_ylabel("conc. (M)"); a2.set_ylabel("conc. (mM)")
        r2 = {r["species"]: fl(r["r2"]) for r in rep if r["case"] == f"cyclopentene DS{j+1}"}
        num[f"DS{j+1}"] = r2
    from matplotlib.lines import Line2D
    h = [Line2D([], [], color=c_, lw=0.9, marker="o", ms=2.5, mfc="white", mec=c_) for c_ in ("black", C["grey"], C["second"], C["first"])]
    fig.legend(h, ["cyclopentene", "(cyclopentyl)Bpin", r"L*Cu(H$_2$Bpin)", "L*Cu(cyclopentyl)"], loc="lower center", ncol=4,
               fontsize=8, frameon=False, bbox_to_anchor=(0.5, 0.0))
    save(fig, OUT, "figS8_caseB_reproduction", num)


# ---------------------------------------------------------------------------------------------- S9
def S9():
    B = LC / "caseB_cuh/out"
    fig, ax = grid(2, 2, 4.9)
    a, b, c, d = ax
    s38 = rows(B / "b7_s38.csv")
    for i, col in zip((1, 2, 3), ramp(C["second"], 3)):
        rr = [r for r in s38 if int(r["dataset"]) == i]
        t = np.array([fl(r["t_s"]) for r in rr])
        a.plot(t, [1 / fl(r["LCuH"]) for r in rr], "o", ms=2.2, mfc="white", mec=col, mew=0.5)
        a.plot(t, [1 / fl(r["fit"]) for r in rr], color=col, lw=0.9, label=f"dataset {i}: slope {fl(rr[0]['a']):.3f}")
    b1 = json.load(open(B / "b1_factor2.json"))
    a.set_xlabel("time (s), 230 K"); a.set_ylabel(r"1/[L*CuH] (M$^{-1}$)")
    a.legend(loc="upper left", fontsize=8, title=rf"$\mathit{{k}}_\mathrm{{dim}}$(S17) = {b1['S17']['kdim']:.3f}: slope ≈ 2$\mathit{{k}}_\mathrm{{dim}}$", title_fontsize=8)
    s33 = rows(B / "b7_s33.csv")
    for i, col in zip((1, 2, 3), ramp(C["second"], 3)):
        rr = [r for r in s33 if int(r["dataset"]) == i]
        t = np.array([fl(r["t_s"]) for r in rr]) / 3600
        b.plot(t, [1e3 * fl(r["R"]) for r in rr], "o", ms=2.0, mfc="white", mec=col, mew=0.5)
        b.plot(t, [1e3 * fl(r["model"]) for r in rr], color=col, lw=0.9, label=f"dataset {i}")
    b.set_xlabel("time (h)"); b.set_ylabel(r"[L*Cu(H$_2$Bpin)] (mM)"); b.legend(loc="upper right", fontsize=8)
    hx = rows(B / "b7_hexene.csv"); t = np.array([fl(r["t_s"]) for r in hx]) / 3600; st = max(1, len(t) // 40)
    for k, v, col in (("trans-3-hexene", "CP", "black"), ("(hexan-3-yl)Bpin", "P", C["grey"])):
        c.plot(t[::st], [fl(r[k]) for r in hx][::st], "o", ms=2.0, mfc="white", mec=col, mew=0.5)
        c.plot(t, [fl(r[f"model_{v}"]) for r in hx], color=col, lw=0.9, label=k)
    c.set_xlabel("time (h)"); c.set_ylabel("conc. (M)"); c.legend(loc="center right", fontsize=8)
    s13 = rows(B / "b7_s13.csv")
    num = {}
    for runlab, col in (("racemic", C["second"]), ("enantiopure", C["first"])):
        rr = [r for r in s13 if r["run"] == runlab]
        t = np.array([fl(r["t_s"]) for r in rr]) / 3600; st = max(1, len(t) // 40)
        y = np.array([fl(r["(hexan-3-yl)Bpin"]) for r in rr])
        d.plot(t[::st], y[::st], "o", ms=2.0, mfc="white", mec=col, mew=0.5)
        yp = np.array([fl(r["printed_P"]) for r in rr]); yr = np.array([fl(r["refit_P"]) for r in rr])
        d.plot(t, yp, color=col, lw=0.8, ls="--"); d.plot(t, yr, color=col, lw=1.0, label=f"{runlab}: refit (solid), printed (dashed)")
        r2 = lambda m: 1 - np.sum((y - m) ** 2) / np.sum((y - y.mean()) ** 2)
        num[runlab] = dict(r2_printed=float(r2(yp)), r2_refit=float(r2(yr)))
    d.set_xlabel("time (h)"); d.set_ylabel("product (M)"); d.legend(loc="lower right", fontsize=8)
    letters(ax)
    num["slopes"] = [fl(r["a"]) for r in b1["fits"]]
    save(fig, OUT, "figS9_caseB_other_fits", num)


# ---------------------------------------------------------------------------------------------- S10
def S10():
    B = LC / "caseB_cuh/out"
    t = json.load(open(B / "b4_trends.json"))
    fig, ax = grid(1, 3, 2.6, wspace=0.42, left=0.07)
    a, b, c = ax
    f9 = t["fig9B"]
    pub = np.array([r["ratio_published"] for r in f9])
    a.plot(pub, [r["ratio_t0"] for r in f9], "o", ms=3.4, mfc="white", mec=C["second"], mew=0.8, label="model, t = 0 (after pre-equilibrium)")
    a.plot(pub, [r["ratio_integrated"] for r in f9], "s", ms=3.0, color=C["grey"], label="model, integrated over the run")
    xx = np.logspace(-1.2, 1.2, 10); a.plot(xx, xx, color="black", lw=0.6, ls=":")
    log_axis(a, "x", 0.05, 20); log_axis(a, "y", 0.05, 40)
    a.set_xlabel("published contour (Fig. 9B), uni : bimolecular"); a.set_ylabel("model flux ratio"); a.legend(loc="upper left", fontsize=8)
    f11 = t["fig11B"]
    for lab, col, mk in (("DTBM-SEGPHOS (15.8)", C["second"], "o"), ("SEGPHOS (8.1)", C["first"], "s")):
        rr = [r for r in f11 if r["curve"] == lab]
        b.plot([r["dG_published"] for r in rr], [r["dG_model"] for r in rr], mk, ms=3.4, mfc="white", mec=col, mew=0.8, label=lab.split(" (")[0])
    xx = np.linspace(12, 20.5, 5); b.plot(xx, xx, color="black", lw=0.6, ls=":")
    b.set_xlabel(r"published $\Delta\mathit{G}^\ddagger_\mathrm{ins}$ (Fig. 11B, kcal mol$^{-1}$)"); b.set_ylabel(r"model $\Delta\mathit{G}^\ddagger_\mathrm{ins}$ (kcal mol$^{-1}$)")
    b.legend(loc="upper left", fontsize=8)
    sh = rows(B / "b3_shared_sets.csv")
    sets = ["own table (S7)", "own table (S8)", "own table (S9)", "own table (S10)", "own table (S11)", "S1 consensus", "global refit"]
    sp = ["cyclopentene", "(cyclopentyl)Bpin", "LCu(H2Bpin)", "LCu(cyclopentyl)"]
    for i, s in enumerate(sets):
        rr = [r for r in sh if r["set"] == s]
        for j, (spc, col, mk) in enumerate(zip(sp, ["black", C["grey"], C["second"], C["first"]], "os^v")):
            v = [fl(r["r2"]) for r in rr if r["species"] == spc]
            c.plot([i + (j - 1.5) * 0.12] * len(v), v, mk, ms=2.4, mfc="white", mec=col, mew=0.5, label=spc if i == 0 else None)
    c.set_xticks(range(len(sets)), ["S7", "S8", "S9", "S10", "S11", "S1", "global"], fontsize=8)
    c.set_ylim(0.5, 1.01); c.set_ylabel(r"$\mathit{R}^2$ against DS1–5"); c.set_xlabel("constant set (own tables: own dataset only)")
    c.legend(loc="lower left", fontsize=8)
    letters(ax, dx=-0.36)
    save(fig, OUT, "figS10_caseB_trends_sets", {})


# ---------------------------------------------------------------------------------------------- S11
def S11():
    Cc = LC / "caseC_ath/out"
    cur = rows(Cc / "c6_curves.csv"); dat = rows(Cc / "c6_data_as_fitted.csv")
    c4 = json.load(open(Cc / "c4_judge.json")); c5 = json.load(open(Cc / "c5_profile.json"))
    best = c4["best_by_AIC"]
    fig, ax = grid(2, 2, 4.9)
    a, b, c, d = ax
    for panel, axx, ylab in (("fig9", a, "conversion (%)"), ("fig10", b, "Ru hydride 3 (mM)")):
        eqs = sorted({fl(r["equiv"]) for r in dat if r["panel"] == panel})
        cols = ["black"] + ramp(C["first"], len(eqs) - 1)
        for e, col in zip(eqs, cols):
            dd = np.array([(fl(r["t_min"]), fl(r["value"])) for r in dat if r["panel"] == panel and fl(r["equiv"]) == e])
            axx.plot(dd[:, 0], dd[:, 1], "o", ms=1.4, color=col, alpha=0.7)
            for model, ls in ((best, "-"), ("M0 fast pure reservoir", "--")):
                mm = np.array([(fl(r["t_min"]), fl(r["value"])) for r in cur if r["panel"] == panel and r["model"] == model and fl(r["equiv"]) == e])
                axx.plot(mm[:, 0], mm[:, 1], ls, color=col, lw=0.8, label=(f"{e:g} equiv" if ls == "-" else None))
        axx.set_xlabel("time after acetophenone (min)"); axx.set_ylabel(ylab)
    a.legend(loc="lower right", fontsize=8, title=f"solid {best.split()[0]}, dashed M0", title_fontsize=8)
    s2 = c5["s2"]
    for prof, col, mk, lab in (("k7", C["first"], "o", "base attack on 2"), ("k6", C["second"], "s", "adduct decays")):
        pp = sorted((e["TON_ratio_40_vs_1"], e["dchi2"] / s2) for e in c5["profiles"][prof])
        pp = np.array(pp)
        c.plot(pp[:, 0], pp[:, 1], "-" + mk, color=col, ms=3, mfc="white", mew=0.7, lw=0.9, label=lab)
    c.axhline(4, color="#999999", lw=0.5); c.text(0.98, 4.4, "2σ", fontsize=8, color=MUTED, ha="right")
    c.set_yscale("symlog", linthresh=1); c.set_ylim(0, 2e3)
    c.set_xlabel("TON(40 equiv) / TON(1 equiv), catalyst-limited"); c.set_ylabel(r"$\Delta\chi^2/\mathit{s}^2$"); c.legend(loc="upper right", fontsize=8)
    names = list(c4["fits"])
    x = np.arange(len(names))
    d.bar(x, [c4["fits"][n]["rmse_conv_pct"] for n in names], width=0.6, color=C["first"])
    for i, n in enumerate(names):
        d.text(i, c4["fits"][n]["rmse_conv_pct"] + 0.05, f"ΔAIC {c4['fits'][n]['dAIC']:.0f}", ha="center", fontsize=8)
    d.set_xticks(x, [n.split()[0] for n in names]); d.set_ylim(0, 3.2)
    d.set_ylabel("RMSE, conversion (%)"); d.set_xlabel("model (M0–M4, see SI text)")
    letters(ax)
    save(fig, OUT, "figS11_caseC_fits", {n: dict(rmse_conv=c4["fits"][n]["rmse_conv_pct"], rmse_h=c4["fits"][n]["rmse_hydride_mM"],
                                                 dAIC=c4["fits"][n]["dAIC"]) for n in names})


# ---------------------------------------------------------------------------------------------- S12
def S12():
    E = LC / "caseE_pdgphos"
    fig, ax = grid(1, 3, 2.6, wspace=0.42, left=0.07)
    a, b, c = ax
    dat = rows(E / "digitised/fig2a.csv"); cur = rows(E / "out/e4_curves.csv")
    for ser, mol, col in (("0.9 mol%", 0.9, "black"), ("0.45 mol%", 0.45, C["clock"])):
        dd = np.array([(fl(r["t_min"]), fl(r["P_M"])) for r in dat if r["series"] == ser])
        a.plot(dd[:, 0], dd[:, 1], "o", ms=1.8, mfc="white", mec=col, mew=0.5)
        for model, ls in (("M2", "-"), ("M9", "--")):
            mm = np.array([(fl(r["t_min"]), fl(r["P_M"])) for r in cur if r["model"] == model and fl(r["mol_pct"]) == mol])
            a.plot(mm[:, 0], mm[:, 1], ls, color=col, lw=0.9, label=f"{model}, {ser}")
    a.set_xlabel("time (min)"); a.set_ylabel("[3a] (M)"); a.legend(loc="lower right", fontsize=8)
    e1 = json.load(open(E / "out/e1_reichert_m2.json"))
    for key, col, mk, lab in (("reservoir_fixed_substrates_trace_Pd", C["clock"], "o", "trace Pd (0.32 µM)"),
                              ("reservoir_fixed_substrates", "black", "s", "3.2 mM Pd (poison titrated)")):
        rr = e1[key]
        b.plot([r["D"] for r in rr], [r["TON_ratio"] for r in rr], mk, ms=3.2, mfc="white", mec=col, mew=0.8, label=lab)
    Dd = np.logspace(0, 2, 40); b.plot(Dd, Dd ** -0.5, color="black", lw=0.7, ls="--", label=r"$\mathit{D}^{-1/2}$")
    log_axis(b, "x", 0.8, 130); log_axis(b, "y", 0.03, 1.4)
    b.set_xlabel(r"reservoir depth, $\mathit{D}$"); b.set_ylabel(r"TON / TON($\mathit{D}$ = 1)"); b.legend(loc="lower left", fontsize=8)
    a1 = json.load(open(LC / "caseA_feTAML/out/a1_checks.json"))
    for nt, col in ((1e-8, C["grey"]), (1e-7, C["mixed"])):
        rr = [r for r in a1["bimolecular_share"] if r["NT7_M"] == nt]
        h = [1e3 * r["H2O2_M"] for r in rr]
        c.plot(h, [100 * r["share_instantaneous"] for r in rr], "-o", color=col, ms=3, mfc="white", lw=0.9, label=f"{nt*1e9:.0f} nM, instantaneous")
        c.plot(h, [100 * r["share_integrated"] for r in rr], "--s", color=col, ms=3, mfc="white", lw=0.9, label=f"{nt*1e9:.0f} nM, integrated")
    c.axhline(16.4, color="#999999", lw=0.5); c.text(1.08, 17.2, "16.4 % (Ma 2024)", fontsize=8, color=MUTED, ha="left")
    c.set_xlabel(r"[H$_2$O$_2$] (mM)"); c.set_ylabel("bimolecular share of Fe-TAML death (%)"); c.legend(loc="upper right", fontsize=8)
    letters(ax, dx=-0.36)
    save(fig, OUT, "figS12_cases_E_A", dict(reservoir_ceiling=a1["reservoir_ceiling"]))


ALL = dict(S1=S1, S2=S2, S3=S3, S4=S4, S5=S5, S6=S6, S7=S7, S8=S8, S9=S9, S10=S10, S11=S11, S12=S12)
if __name__ == "__main__":
    for k in (sys.argv[1:] or ALL):
        ALL[k](); print("ok", k)
