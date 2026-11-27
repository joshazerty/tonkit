"""Working figures for SI S3 (P2 sweeps). Reads outputs/*.csv, writes figs/S3_*.pdf/png. Okabe-Ito palette."""
import csv
import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__))
OUT, FIGS = os.path.join(HERE, "outputs"), os.path.join(HERE, "figs")
os.makedirs(FIGS, exist_ok=True)
C = dict(blue="#0072B2", orange="#E69F00", green="#009E73", verm="#D55E00", sky="#56B4E9", pink="#CC79A7", yellow="#F0E442", grey="#666666")
plt.rcParams.update({"font.size": 8, "axes.spines.top": False, "axes.spines.right": False, "axes.linewidth": 0.7,
                     "lines.linewidth": 1.4, "figure.dpi": 150, "legend.frameon": False, "axes.titlesize": 8.5, "axes.titleweight": "bold"})


def load(name):
    with open(os.path.join(OUT, name)) as fh:
        rows = list(csv.DictReader(fh))
    for r in rows:
        for k, v in r.items():
            try:
                r[k] = float(v)
            except (ValueError, TypeError):
                pass
    return rows


def sel(rows, **kw):
    return [r for r in rows if all(r.get(k) == v for k, v in kw.items())]


def save(fig, name):
    fig.savefig(os.path.join(FIGS, name + ".pdf"), bbox_inches="tight")
    fig.savefig(os.path.join(FIGS, name + ".png"), bbox_inches="tight", dpi=200)
    plt.close(fig)


def panel(ax, s):
    ax.text(-0.14, 1.06, s, transform=ax.transAxes, fontsize=10, fontweight="bold")


# ------------------------------------------------------------------ S3-A order rule
def fig_order():
    rows = load("s1_order_matrix.csv")
    fig, axs = plt.subplots(1, 2, figsize=(7.2, 3.0))
    ax = axs[0]
    cases = [("C12m", C["blue"], "$n_p=1$, $n_d=1{+}2$ ($\\rho=10^3$)"), ("C12p", C["sky"], "$n_p=1$, $n_d=2$, $\\beta=10^4$ (horizon)"),
             ("C11", C["grey"], "$n_p=1$, $n_d=1$"), ("C22", C["green"], "$n_p=2$, $n_d=2$"),
             ("C22m", C["orange"], "$n_p=2$, $n_d=1{+}2$"), ("C21", C["verm"], "$n_p=2$, $n_d=1$")]
    for cid, col, lab in cases:
        s = sorted(sel(rows, case=cid), key=lambda r: r["D"])
        D = np.array([r["D"] for r in s]); g = np.array([r["gain_ode"] for r in s]); gc = np.array([r["gain_closed"] for r in s])
        ax.plot(D, gc, "-", color=col, lw=1.0, alpha=0.8)
        ax.plot(D, g, "o", color=col, ms=3.2, label=lab, mfc="none")
    Dg = np.logspace(0, 5, 50)
    ax.plot(Dg, Dg, ":", color="k", lw=0.8); ax.plot(Dg, 1 / Dg, ":", color="k", lw=0.8)
    ax.text(1.4, 2.2e3, "$D^{+1}$", fontsize=7); ax.text(1.4, 2.5e-4, "$D^{-1}$", fontsize=7)
    ax.set_xscale("log"); ax.set_yscale("log"); ax.set_xlabel("reservoir depth $D=1+K_R$"); ax.set_ylabel("TON gain vs $D=1$")
    ax.set_ylim(1e-5, 1e4); ax.legend(fontsize=6, loc="lower left"); ax.set_title("Order rule through the full engine")
    panel(ax, "a")
    ax = axs[1]
    for cid, col, lab in [("C11", C["grey"], "$n_d=1$, $n_p=1$"), ("C12m", C["blue"], "mixed, $n_p=1$"), ("C12p", C["sky"], "2nd order, $n_p=1$"), ("C21", C["verm"], "$n_d=1$, $n_p=2$")]:
        s = sorted([r for r in sel(rows, case=cid) if np.isfinite(r["t_half_ratio"])], key=lambda r: r["D"])
        if s:
            ax.plot([r["D"] for r in s], [r["t_half_ratio"] for r in s], "o-", color=col, ms=3, mfc="none", label=lab)
    ax.plot(Dg, Dg, ":", color="k", lw=0.8); ax.text(2, 4e4, "$\\propto D$", fontsize=7)
    ax.set_xscale("log"); ax.set_yscale("log"); ax.set_xlabel("reservoir depth $D$"); ax.set_ylabel("$t_{1/2}(D)\\,/\\,t_{1/2}(1)$")
    ax.legend(fontsize=6, loc="upper left"); ax.set_title("Time stretching")
    panel(ax, "b")
    fig.tight_layout(); save(fig, "S3_A_order_rule")


# ------------------------------------------------------------------ S3-B loading
def fig_loading():
    rows = load("s2_loading.csv")
    cols = {0.0: C["grey"], 10.0: C["sky"], 100.0: C["blue"], 1000.0: C["verm"]}
    fig, axs = plt.subplots(1, 3, figsize=(7.4, 2.7))
    ax = axs[0]
    for K, col in cols.items():
        s = sorted(sel(rows, K_R=K), key=lambda r: r["c0"])
        ax.plot([r["c0"] for r in s], [r["TON_inf"] for r in s], "-", color=col, label=f"$K_R={K:g}$")
        ax.plot([r["c0"] for r in s], [r["TON_cap"] for r in s], "--", color=col, lw=0.9)
    c = np.logspace(-9, -1, 30)
    ax.plot(c, 0.1 / c, ":", color="k", lw=0.8); ax.text(2e-9, 4e7, "cap $S_0/c_0$", fontsize=6.5, rotation=-28)
    ax.set_xscale("log"); ax.set_yscale("log"); ax.set_xlabel("$c_0$ (M)"); ax.set_ylabel("TON"); ax.legend(fontsize=6)
    ax.set_title("solid: catalyst-limited, dashed: $S_0=0.1$ M"); panel(ax, "a")
    ax = axs[1]
    for K, col in cols.items():
        s = sorted(sel(rows, K_R=K), key=lambda r: r["c0"])[2:-2]
        ax.plot([r["c0"] for r in s], [r["s_TON_inf"] for r in s], "-", color=col)
    ax.axhline(0, color="k", lw=0.5); ax.axhline(-1, color="k", lw=0.5, ls=":")
    ax.set_xscale("log"); ax.set_xlabel("$c_0$ (M)"); ax.set_ylabel("loading slope $s=d\\ln$TON$/d\\ln c_0$"); ax.set_title("Reservoir shifts the crossover $c^*\\to Dc^*$")
    panel(ax, "b")
    ax = axs[2]
    x = np.logspace(-4, 6, 200); ax.plot(x, x / ((1 + x) * np.log1p(x)) - 1, "-", color="k", lw=2.2, alpha=0.25, label="$s^*(x)$")
    for K, col in cols.items():
        s = sorted(sel(rows, K_R=K), key=lambda r: r["c0"])[2:-2]
        ax.plot([r["u_over_D"] for r in s], [r["s_TON_inf"] for r in s], ".", color=col, ms=3)
    ax.set_xscale("log"); ax.set_xlabel("$x=k_{d2}f_Xc_0/(k_{d1}D)$"); ax.set_ylabel("$s$"); ax.set_title("Data collapse onto one curve"); ax.legend(fontsize=6)
    panel(ax, "c")
    fig.tight_layout(); save(fig, "S3_B_loading")


# ------------------------------------------------------------------ S3-C horizon
def fig_horizon():
    a = load("s3a_beta_scan.csv"); c = load("s3c_exchange_start.csv"); rel = load("s3c_slow_release.csv"); d = load("s3d_pareto.csv")
    fig, axs = plt.subplots(2, 2, figsize=(7.2, 5.4))
    ax = axs[0, 0]
    b = np.array([r["beta"] for r in a]); Dode = np.array([r["D_ode"] for r in a])
    ax.plot(b, Dode, "o", color=C["blue"], ms=3.5, mfc="none", label="ODE optimum")
    bb = np.logspace(-1, 8, 100); ax.plot(bb, np.maximum(1, 0.504976 * np.sqrt(bb)), "-", color=C["verm"], lw=1, label="$0.505\\sqrt{\\beta}$")
    ax.set_xscale("log"); ax.set_yscale("log"); ax.set_xlabel("$\\beta=k_{d2}c_0T$"); ax.set_ylabel("optimal depth $D^*$"); ax.legend(fontsize=6.5)
    ax.set_title("Optimal depth"); panel(ax, "a")
    ax = axs[0, 1]
    ax.plot(b, [r["eff"] for r in a], "o-", color=C["blue"], ms=3, mfc="none", label="fast reservoir (ODE)")
    ax.axhline(0.804742, color=C["verm"], lw=0.8, ls="--"); ax.text(2e-1, 0.82, "$g^*=0.805$", fontsize=6.5, color=C["verm"])
    ax.set_xscale("log"); ax.set_ylim(0, 1.0); ax.set_xlabel("$\\beta$"); ax.set_ylabel("TON(T) / dosing bound"); ax.set_title("Efficiency of the best fast reservoir"); panel(ax, "b")
    ax = axs[1, 0]
    st = {"eq": (C["blue"], "pre-equilibrated"), "X": (C["verm"], "charged active"), "R": (C["green"], "charged dormant")}
    for key, (col, lab) in st.items():
        s = sorted(sel(c, beta=1e4, start=key), key=lambda r: r["koffT"])
        ax.plot([r["koffT"] for r in s], [r["eff"] for r in s], "o-", color=col, ms=3, mfc="none", label=lab)
    s = sorted(sel(rel, beta=1e4), key=lambda r: r["koffT"])
    ax.plot([r["koffT"] for r in s], [r["eff"] for r in s], "s", color="k", ms=3.5, label="$k_{on}=0$ (Bessel check)")
    ax.axhline(0.804742, color=C["grey"], lw=0.6, ls="--"); ax.axhline(1.0, color=C["grey"], lw=0.6, ls=":")
    ax.set_xscale("log"); ax.set_ylim(0, 1.05); ax.set_xlabel("$k_{off}T$"); ax.set_ylabel("best TON(T) / dosing bound"); ax.legend(fontsize=6, loc="lower right")
    ax.set_title("Finite exchange and start state ($\\beta=10^4$)"); panel(ax, "c")
    ax = axs[1, 1]
    strat = [("batch", C["grey"], "batch / dilution"), ("fast", C["blue"], "fast reservoir"), ("slow", C["green"], "slow release"), ("feed", C["verm"], "constant feed")]
    for key, col, lab in strat:
        s = sorted([r for r in sel(d, strategy=key) if np.isfinite(r["beta"])], key=lambda r: r["theta"])
        ax.plot([r["theta"] for r in s], [r["beta"] for r in s], "o-", color=col, ms=3.5, mfc="none", label=lab)
    ax.set_xscale("log"); ax.set_yscale("log"); ax.invert_xaxis(); ax.set_xlabel("target TON$(T)/(k_PT)$"); ax.set_ylabel("metal needed, $\\beta=k_{d2}mT$")
    ax.legend(fontsize=6.5); ax.set_title("Metal needed per TON target"); panel(ax, "d")
    fig.tight_layout(); save(fig, "S3_C_horizon")


# ------------------------------------------------------------------ S3-D variants
def fig_variants():
    b = load("s4b_decaying_reservoir.csv"); cx = load("s4c_cross_deactivation.csv"); lad = load("s4d_ligand_ladder.csv")
    fig, axs = plt.subplots(1, 3, figsize=(7.4, 2.8))
    ax = axs[0]
    cmap = [C["grey"], C["sky"], C["blue"], C["green"], C["orange"], C["verm"]]
    for q, col in zip((0.0, 0.3, 1.0, 3.0, 10.0, 100.0), cmap):
        s = sorted(sel(b, rho=1e3, ratio=q), key=lambda r: r["D"])
        s = [r for r in s if r["K_R"] > 0 or True]
        t0 = s[0]["TON_ode"]
        ax.plot([r["D"] for r in s], [r["TON_ode"] / t0 for r in s], "-", color=col, label=f"$k_{{dR}}/\\tilde k_{{d1}}={q:g}$")
        ax.plot([r["D"] for r in s], [r["TON_closed"] / t0 for r in s], ".", color=col, ms=2.5)
    ax.set_xscale("log"); ax.set_yscale("log"); ax.set_xlabel("depth $D$"); ax.set_ylabel("TON gain"); ax.legend(fontsize=5.5, loc="lower left")
    ax.set_title("Decaying reservoir ($\\rho=10^3$)"); panel(ax, "a")
    ax = axs[1]
    for rho, col in ((10.0, C["blue"]), (1000.0, C["verm"])):
        xs = sorted(set(r["xr"] for r in sel(cx, rho=rho)))
        g = [sel(cx, rho=rho, xr=x, K_R=1000.0)[0]["TON_ode"] / sel(cx, rho=rho, xr=x, K_R=0.0)[0]["TON_ode"] for x in xs]
        gc = [sel(cx, rho=rho, xr=x, K_R=1000.0)[0]["TON_closed"] / sel(cx, rho=rho, xr=x, K_R=0.0)[0]["TON_closed"] for x in xs]
        ax.plot(xs, g, "o", color=col, ms=3.5, mfc="none", label=f"$\\rho={rho:g}$"); ax.plot(xs, gc, "-", color=col, lw=0.8)
    ax.axhline(1, color="k", lw=0.5); ax.axvline(1, color="k", lw=0.5, ls=":")
    ax.set_yscale("log"); ax.set_xlabel("$k_x\\,/\\,(k_{d2}f_X/2)$"); ax.set_ylabel("gain at $K_R=10^3$"); ax.legend(fontsize=6.5); ax.set_title("Cross-deactivation threshold"); panel(ax, "b")
    ax = axs[2]
    for (a, bb), col in (((0, 0), C["grey"]), ((1, 0), C["blue"]), ((0, 1), C["verm"]), ((1, 1), C["green"])):
        s = sorted(sel(lad, a=float(a), b=float(bb), mode="first"), key=lambda r: r["log_L"])[1:-1]
        ax.plot([r["log_L"] for r in s], [r["slope"] for r in s], "-", color=col, label=f"$a={a},b={bb}$ first")
        s = sorted(sel(lad, a=float(a), b=float(bb), mode="mixed"), key=lambda r: r["log_L"])[1:-1]
        ax.plot([r["log_L"] for r in s], [r["slope"] for r in s], "--", color=col, lw=0.9)
    ax.set_xlabel("$\\log_{10}[L]\\,K_1$"); ax.set_ylabel("$d\\ln$TON$/d\\ln[L]$"); ax.legend(fontsize=5.5); ax.set_title("Ligand: composition rule (solid) + parking (dashed)"); panel(ax, "c")
    fig.tight_layout(); save(fig, "S3_D_variants")


# ------------------------------------------------------------------ S3-E energetic span
def fig_span():
    a = load("s5a_depth.csv"); bb = load("s5b_attachment.csv"); cc = load("s5c_map.csv")
    fig = plt.figure(figsize=(7.4, 5.4))
    gs = fig.add_gridspec(2, 3)
    ax = fig.add_subplot(gs[0, 0])
    # profile with reservoir
    G = dict(I0=0, I1=-4, I2=-6, I3=-2); TS = dict(TS01=8, TS12=6, TS23=12, TS30=4)
    order = ["I0", "TS01", "I1", "TS12", "I2", "TS23", "I3", "TS30"]
    xs = {k: i for i, k in enumerate(order)}
    for k in order:
        e = G[k] if k in G else TS[k]
        ax.plot([xs[k] - 0.3, xs[k] + 0.3], [e, e], "-", color="k", lw=1.2 if k in G else 0.8)
        ax.text(xs[k], e + (-1.2 if k in G else 0.5), k, ha="center", fontsize=6)
    for i in range(len(order) - 1):
        e1 = G.get(order[i], TS.get(order[i])); e2 = G.get(order[i + 1], TS.get(order[i + 1]))
        ax.plot([xs[order[i]] + 0.3, xs[order[i + 1]] - 0.3], [e1, e2], "-", color=C["grey"], lw=0.6)
    ax.plot([xs["I2"] - 0.3, xs["I2"] + 0.3], [-9, -9], "-", color=C["verm"], lw=1.4); ax.text(xs["I2"], -10.6, "R ($\\Delta G_R=3$)", color=C["verm"], ha="center", fontsize=6)
    ax.plot([xs["I2"], xs["I2"]], [-6, -9], ":", color=C["verm"], lw=0.8)
    ax.annotate("", xy=(xs["TS23"], 12), xytext=(xs["TS23"], -6), arrowprops=dict(arrowstyle="<->", color=C["blue"], lw=0.8)); ax.text(xs["TS23"] + 0.1, 3, "$\\delta E=18$", color=C["blue"], fontsize=6)
    ax.set_xticks([]); ax.set_ylabel("G (kcal/mol)"); ax.set_title("Profile with reservoir"); panel(ax, "a")
    ax = fig.add_subplot(gs[0, 1])
    s = [r for r in a if r["dG_R"] >= 0]
    D = np.array([r["D"] for r in s])
    r0 = [r for r in a if r["dG_R"] < 0][0]
    ax.plot(D, [r["TON_first"] / r0["TON_first"] for r in s], "-", color=C["grey"], label="first order only")
    ax.plot(D, [r["TON_mixed"] / r0["TON_mixed"] for r in s], "o", color=C["blue"], ms=3.5, mfc="none", label="mixed (ODE)")
    ax.plot(D, [r["TON_mixed_cf"] / r0["TON_mixed"] for r in s], "-", color=C["blue"], lw=0.8, label="mixed (T3)")
    ax.plot(D, [r["TON_second_T"] / r0["TON_second_T"] for r in s], "s", color=C["verm"], ms=3, mfc="none", label="2nd order, $T=4\\times10^7$ s")
    ax.plot(D, [r["TON_second_T_cf"] / r0["TON_second_T"] for r in s], "-", color=C["verm"], lw=0.8)
    ax.set_xscale("log"); ax.set_yscale("log"); ax.set_xlabel("depth $D=1+K_R\\theta_{I2}$"); ax.set_ylabel("TON gain"); ax.legend(fontsize=5.5)
    ax.set_title("Depth sweep on the profile"); panel(ax, "b")
    ax = fig.add_subplot(gs[0, 2])
    ax.plot(D, [r["thalf_first"] / r0["thalf_first"] for r in s], "-", color=C["grey"], label="$t_{1/2}$, first order")
    ax.plot(D, [r["thalf_mixed"] / r0["thalf_mixed"] for r in s], "-", color=C["blue"], label="$t_{1/2}$, mixed")
    ax.plot(D, [1 / (r["TOF"] / r0["TOF"]) for r in s], "o", color=C["orange"], ms=3, mfc="none", label="1/TOF ratio")
    ax.plot(D, D, ":", color="k", lw=0.8)
    ax.set_xscale("log"); ax.set_yscale("log"); ax.set_xlabel("depth $D$"); ax.set_ylabel("time stretch"); ax.legend(fontsize=5.5); ax.set_title("TOF falls as $1/D$"); panel(ax, "c")
    ax = fig.add_subplot(gs[1, 0])
    atts = ["I0", "I1", "I2", "I3"]; cols = [C["sky"], C["blue"], C["verm"], C["grey"]]
    for att, col in zip(atts, cols):
        s2 = sorted([r for r in bb if r["att"] == att], key=lambda r: r["K_target"])
        ax.plot([r["K_target"] for r in s2], [r["TON_mixed"] / 58960.0 for r in s2], "o-", color=col, ms=3.5, mfc="none", label=f"R on {att} ($\\theta$={s2[0]['theta_att']:.2g})")
    ax.set_xscale("log"); ax.set_yscale("log"); ax.set_xlabel("$K_R=[R]/[att]$"); ax.set_ylabel("TON gain (mixed)"); ax.legend(fontsize=5.5); ax.set_title("Attachment state"); panel(ax, "d")
    ax = fig.add_subplot(gs[1, 1])
    cc = sorted(cc, key=lambda r: r["dGdim"])
    dgd = [r["dGdim"] for r in cc]
    ax.plot(dgd, [r["dG_R_best_ode"] for r in cc], "o", color=C["blue"], ms=4, mfc="none", label="ODE optimum")
    ax.plot(dgd, [r["dG_R_pred"] for r in cc], "-", color=C["verm"], lw=1, label="$D^*=0.505\\sqrt{\\beta}$")
    ax.set_xlabel("barrier of $2\\,$I2$\\to$D2 (kcal/mol)"); ax.set_ylabel("optimal $\\Delta G_R$ (kcal/mol)"); ax.legend(fontsize=6); ax.set_title("Optimal depth, $T=3\\times10^7$ s"); panel(ax, "e")
    ax = fig.add_subplot(gs[1, 2])
    ax.plot(dgd, [r["gain_ode"] for r in cc], "o-", color=C["blue"], ms=3.5, mfc="none")
    ax.set_yscale("log"); ax.axhline(1, color="k", lw=0.5); ax.set_xlabel("barrier of $2\\,$I2$\\to$D2 (kcal/mol)"); ax.set_ylabel("TON(T) gain at optimum"); ax.set_title("No gain below $\\beta=3.9$"); panel(ax, "f")
    fig.tight_layout(); save(fig, "S3_E_energetic_span")


if __name__ == "__main__":
    for f in (fig_order, fig_loading, fig_horizon, fig_variants, fig_span):
        f()
        print("ok", f.__name__)
