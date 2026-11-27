"""F1: Ru metathesis (Fogg / Plenio) - the loading dependence of TON read through the order rule.

Data. Nascimento et al. JACS 2019, 141, 19236, SI section S1.2 and Table S1 (read 2026-10-13 in the built-in
browser; checked 2026-10-14 against the SI PDF, 01_literature/si/Nascimento2019_CAACProductivity_SI.pdf, see f2_si_check.py):
styrene self-metathesis, styrene 200 mM in C6H6, 50 C, 24 h, GC-FID;
ppm = mol Ru per mol styrene (0.005 mol% = 50 ppm = 10 uM Ru; 0.0001 mol% = 1 ppm = 0.2 uM Ru).
    nG      50 ppm 19.6e3   1 ppm 19.3e3
    nG(C1)  50 ppm  6.5e3   1 ppm 27.8e3
TON is per styrene converted (inferred: nG at 50 ppm = 19.6e3 is 98 % of S0/c0 = 20 000; a per-stilbene TON
would exceed its own cap of 10 000).

Analysis.
(1) Cap correction: closed batch, turnover first order in styrene, first-order death gives
    TON_cap = (S0/c0)(1 - exp(-TON_inf c0/S0)); invert for the catalyst-limited TON_inf.
(2) Mixed-order closed form (T3, fast free pool): TON_inf(c0) = tau1 ln(1+u)/u, u = c0/c*.
    Two loadings fix tau1 = kP/kd1 and c* = kd1/kd2 (effective, per free pool); +-10 % Monte Carlo on each TON.
(3) Reservoir prediction without any rate constant: a fast pendant reservoir of depth D on the coupling species
    gives TON_inf(c0, D) = TON_inf(c0/D) (exact reservoir-dilution correspondence, T3), ceiling rho/ln(1+rho).
(4) Makol & Plenio 2026 binuclear series 7Ba-c: TON vs quoted local [Ru]; compare the slope with the bound
    |s| <= n_d - n_p = 1 for bimolecular death.
"""
import json, os
import numpy as np
from scipy.optimize import brentq
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__))
S0 = 0.200
data = {"nG": {50: 19.6e3, 1: 19.3e3}, "nG(C1)": {50: 6.5e3, 1: 27.8e3}}
c0 = {50: S0 * 50e-6, 1: S0 * 1e-6}
out = {"data": data, "c0_M": c0, "S0_M": S0}


def cap(ppm):
    return 1.0 / (ppm * 1e-6)


def ton_inf_from_cap(ton, ppm):
    f = ton / cap(ppm)
    return np.inf if f >= 1 else -cap(ppm) * np.log1p(-f)


corr = {cat: {p: ton_inf_from_cap(v, p) for p, v in d.items()} for cat, d in data.items()}
out["cap_fraction"] = {cat: {p: v / cap(p) for p, v in d.items()} for cat, d in data.items()}
out["TON_inf_corrected"] = corr
slope_raw = np.log(data["nG(C1)"][50] / data["nG(C1)"][1]) / np.log(50)
slope_cor = np.log(corr["nG(C1)"][50] / corr["nG(C1)"][1]) / np.log(50)
out["slope_nGC1_raw"], out["slope_nGC1_capcorrected"] = slope_raw, slope_cor


def phi(u):
    return np.log1p(u) / u


def solve(t1, t50):
    R = t50 / t1
    g = lambda lu: phi(50 * np.exp(lu)) / phi(np.exp(lu)) - R
    lu = brentq(g, np.log(1e-8), np.log(1e6))
    u1 = np.exp(lu)
    tau1 = t1 / phi(u1)
    return u1, tau1


u1, tau1 = solve(corr["nG(C1)"][1], corr["nG(C1)"][50])
cstar = c0[1] / u1
rng = np.random.default_rng(7)
mc = []
for _ in range(4000):
    t1 = data["nG(C1)"][1] * (1 + 0.10 * rng.standard_normal())
    t50 = data["nG(C1)"][50] * (1 + 0.10 * rng.standard_normal())
    try:
        a, b = solve(ton_inf_from_cap(t1, 1), ton_inf_from_cap(t50, 50))
        mc.append((a, b, c0[1] / a))
    except ValueError:
        pass
mc = np.array(mc)
q = lambda x: [float(np.percentile(x, 5)), float(np.percentile(x, 50)), float(np.percentile(x, 95))]
out["fit"] = dict(u_at_1ppm=u1, u_at_50ppm=50 * u1, tau1=tau1, c_star_M=cstar, c_star_ppm=cstar / S0 * 1e6,
                  mc_5_50_95=dict(u1=q(mc[:, 0]), tau1=q(mc[:, 1]), c_star_uM=q(1e6 * mc[:, 2])))
# local slope (T8): s(u) = -1 + 1/((1+u) phi(u))
s_loc = lambda u: -1 + 1.0 / ((1 + u) * phi(u))
out["local_slope"] = {"1 ppm": s_loc(u1), "50 ppm": s_loc(50 * u1), "500 ppm": s_loc(500 * u1)}
# reservoir predictions
pred = {}
for ppm in (50, 200, 1000):
    u = ppm * u1
    row = {}
    for D in (2, 5, 10, 50, 100):
        row[f"D={D}"] = phi(u / D) / phi(u)
    row["ceiling (D -> inf)"] = 1 / phi(u)
    row["TON_inf no reservoir"] = tau1 * phi(u)
    pred[f"{ppm} ppm"] = row
out["reservoir_gain"] = pred

# Makol & Plenio 2026 7B series (TON vs quoted local [Ru]; Fig. 2c; 0.4 mol %, 50 C, 0.4 mM Ru)
mk = {"7Bc": (31e-3, 122), "7Bb": (40e-3, 85), "7Ba": (53e-3, 50)}
x = np.log([v[0] for v in mk.values()]); y = np.log([v[1] for v in mk.values()])
out["makol_7B_slope"] = float(np.polyfit(x, y, 1)[0])

json.dump(out, open(os.path.join(HERE, "out", "f1_loading.json"), "w"), indent=1, default=float)
print(json.dumps({k: out[k] for k in ("cap_fraction", "TON_inf_corrected", "slope_nGC1_raw", "slope_nGC1_capcorrected", "fit", "local_slope", "reservoir_gain", "makol_7B_slope")}, indent=1, default=float))

# figure
fig, axs = plt.subplots(1, 2, figsize=(11, 4.3))
pp = np.geomspace(0.1, 3000, 200)
axs[0].loglog(pp, tau1 * phi(pp * u1), "k-", label="mixed-order fit (T3), no reservoir")
for D in (10, 100):
    axs[0].loglog(pp, tau1 * phi(pp * u1 / D), "--", label=f"same with reservoir D = {D}")
axs[0].loglog(pp, 1e6 / pp, ":", color="0.5", label="cap S0/c0")
axs[0].loglog([1, 50], [corr["nG(C1)"][1], corr["nG(C1)"][50]], "o", color="C3", label="nG(C1), cap-corrected")
axs[0].loglog([1, 50], [data["nG(C1)"][1], data["nG(C1)"][50]], "x", color="C3", label="nG(C1), reported")
axs[0].loglog([1, 50], [data["nG"][1], data["nG"][50]], "s", mfc="none", color="C0", label="nG, reported (50 ppm capped)")
axs[0].set_xlabel("Ru loading / ppm (mol Ru / mol styrene)"); axs[0].set_ylabel("TON (styrene per Ru)")
axs[0].set_ylim(1e2, 1e6); axs[0].legend(fontsize=7); axs[0].set_title("Case F: Nascimento 2019, styrene 0.2 M, 50 C")
uu = np.geomspace(1e-3, 1e3, 200)
axs[1].semilogx(uu, s_loc(uu), "k-")
for lab, u in [("1 ppm", u1), ("50 ppm", 50 * u1)]:
    axs[1].plot(u, s_loc(u), "o"); axs[1].annotate(lab, (u, s_loc(u)), textcoords="offset points", xytext=(5, 5), fontsize=8)
axs[1].axhline(out["slope_nGC1_capcorrected"], color="C3", ls="--", lw=0.8, label="secant slope 1-50 ppm (corrected)")
axs[1].axhline(-1, color="0.5", ls=":", lw=0.8); axs[1].set_ylim(-1.1, 0.05)
axs[1].set_xlabel("u = c0/c*"); axs[1].set_ylabel("local loading slope s"); axs[1].legend(fontsize=7)
axs[1].set_title("T8 diagnostic: where nG(C1) sits")
fig.tight_layout(); fig.savefig(os.path.join(HERE, "figs", "f1_loading.png"), dpi=130); plt.close(fig)
