"""Working figure for the P2 Gillespie runs (candidate panels for main-text Fig. 2 and SI S3).
Reads p2_gillespie_samples.npz; writes figs/p2_gillespie_distributions.{pdf,png}."""
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
S = np.load(os.path.join(HERE, "p2_gillespie_samples.npz"))
os.makedirs(os.path.join(HERE, "figs"), exist_ok=True)

# palette (dataviz reference instance): categorical slots 1-3; sequential blue ramp for K_R levels
CAT = ["#2a78d6", "#eb6834", "#1baf7a"]
SEQ4 = ["#86b6ef", "#3987e5", "#1c5cab", "#0d366b"]
SEQ5 = ["#9ec5f4", "#6da7ec", "#2a78d6", "#1c5cab", "#0d366b"]
INK, MUTED, GRID = "#0b0b0b", "#52514e", "#e4e3df"
plt.rcParams.update({"font.size": 8, "axes.edgecolor": MUTED, "axes.labelcolor": INK, "xtick.color": MUTED,
                     "ytick.color": MUTED, "axes.spines.top": False, "axes.spines.right": False,
                     "lines.linewidth": 1.5, "legend.frameon": False, "font.family": "DejaVu Sans"})


def ccdf(x):
    x = np.sort(x)
    return x, 1.0 - np.arange(len(x)) / len(x)


fig, ax = plt.subplots(2, 3, figsize=(7.0, 4.6), constrained_layout=True)
a, b, c, d, e, f = ax.ravel()

# (a) T1 network: exact law and three SSA histograms
p = S["A1_p_exact"]; n = np.arange(len(p))
a.semilogy(n, p, color=INK, lw=1.0, label="exact law (no reservoir)")
for key, lab, col, mk in (("A1_N0", "SSA, no reservoir", CAT[0], "o"), ("A1_NR", "SSA, reservoirs", CAT[1], "s"),
                          ("A1_Nt", r"SSA, $k_{on}(t)$", CAT[2], "^")):
    N = S[key]; h = np.bincount(N, minlength=len(p))[:len(p)] / len(N)
    sel = (n % 6 == ["A1_N0", "A1_NR", "A1_Nt"].index(key) * 2) & (n <= 150) & (h > 0)
    a.semilogy(n[sel], h[sel], mk, ms=3.2, mfc="none", mec=col, mew=0.9, label=lab)
a.set_xlim(0, 150); a.set_ylim(1e-5, 0.1)
a.set_xlabel("turnovers before death, N"); a.set_ylabel("P(N = n)")
a.set_title("(a) T1 network, exact vs SSA", loc="left", fontsize=8)
a.legend(fontsize=6.5, loc="lower left")

# (b) cycle, first order: CCDF of N for K_R = 0..1000 (all on top of each other)
for i, K in enumerate((0, 10, 100, 1000)):
    x, y = ccdf(S[f"A2_BB_N_K{K}"])
    b.semilogy(x, y, color=SEQ4[i], lw=1.4 if K == 0 else 1.0, ls="-" if K == 0 else (0, (3, 1.5 + i)),
               label=f"$K_R$ = {K}")
b.set_xlim(0, 700); b.set_ylim(1e-4, 1.05)
b.set_xlabel("N"); b.set_ylabel("P(N ≥ n)")
b.set_title("(b) 1st-order death: N unchanged", loc="left", fontsize=8)
b.legend(fontsize=6.5)

# (c) same runs: lifetime CCDF, stretched by D
for i, K in enumerate((0, 10, 100, 1000)):
    x, y = ccdf(S[f"A2_BB_t_K{K}"])
    c.loglog(x, y, color=SEQ4[i], lw=1.2, label=f"D = {float(S[f'A2_BB_D_K{K}']):.0f}")
c.set_xlim(1, 1e7); c.set_ylim(1e-4, 1.05)
c.set_xlabel("catalyst lifetime τ (s)"); c.set_ylabel("P(τ ≥ t)")
c.set_title("(c) same runs: time stretches", loc="left", fontsize=8)
c.legend(fontsize=6.5, loc="lower left")

# (d) second order (agents): CCDF of N shifts right with K_R
Ks = (0, 3, 10, 30, 100)
for i, K in enumerate(Ks):
    x, y = ccdf(S[f"B2_N_K{K}"])
    d.semilogy(x, y, color=SEQ5[i], lw=1.2, label=f"$K_R$ = {K}")
d.set_ylim(1e-4, 1.05); d.set_xlim(0, None)
d.set_xlabel("N"); d.set_ylabel("P(N ≥ n)")
d.set_title("(d) 2nd-order death: N shifts", loc="left", fontsize=8)
d.legend(fontsize=6.5)

# (e) TON(t) from the agent runs vs ODE TON_inf plateaus
tg = S["B_tgrid"]
for i, K in enumerate(Ks):
    e.semilogx(tg, S[f"B2_TONt_K{K}"], color=SEQ5[i], lw=1.2)
    e.axhline(float(S[f"B2_ode_K{K}"]), color=SEQ5[i], lw=0.8, ls=":")
e.set_xlim(1, 1e9)
e.set_xlabel("t (s)"); e.set_ylabel("TON(t), SSA mean")
e.set_title("(e) 2nd order: TON(t); dots = ODE", loc="left", fontsize=8)

# (f) mean N against depth: first order flat, second order rising
D1 = [float(S[f"B1_D_K{K}"]) for K in (0, 10, 100)]
M1 = [S[f"B1_N_K{K}"].mean() for K in (0, 10, 100)]
D2 = [float(S[f"B2_D_K{K}"]) for K in Ks]
M2 = [S[f"B2_N_K{K}"].mean() for K in Ks]
O2 = [float(S[f"B2_ode_K{K}"]) for K in Ks]
C2 = [float(S[f"B2_cf_K{K}"]) for K in Ks]
Dg = np.geomspace(1, 110, 100)
f.semilogx(D1, M1, "o", ms=5, color=CAT[0], label="SSA, first order")
f.axhline(float(S["B1_cf_K0"]), color=CAT[0], lw=1.0)
f.semilogx(D2, M2, "s", ms=5, color=CAT[1], label="SSA, second order")
f.semilogx(D2, O2, "-", color=CAT[1], lw=1.0, label="ODE (same rates)")
f.semilogx(D2, C2, ":", color=INK, lw=1.0, label="closed form (fast reservoir)")
f.set_xlabel("reservoir depth D"); f.set_ylabel("TON$_∞$ = ⟨N⟩")
f.set_title("(f) ⟨N⟩ against depth", loc="left", fontsize=8)
f.set_ylim(0, None)
f.legend(fontsize=6.5, loc="upper left", bbox_to_anchor=(0.0, 0.9))

for axx in ax.ravel():
    axx.grid(True, color=GRID, lw=0.5)
    axx.set_axisbelow(True)
for ext in ("pdf", "png"):
    fig.savefig(os.path.join(HERE, "figs", f"p2_gillespie_distributions.{ext}"), dpi=200)
print("figure written")
