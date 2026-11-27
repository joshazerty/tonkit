"""B4: reported trends of Ryan 2026 rebuilt from the published parameter sets.

(1) Main-text Fig. 9B: ratio of unimolecular (R -> clusters, kdiss1) to bimolecular (2 LCuH -> L2Cu2H2)
    deactivation flux over [Cu_TOT]0 and [HBpin]0, deactivation-only network of Fig. S69 with the
    Table S18 constants. NB: the captions of Tables S18 and S19 are swapped in the SI: S18 (k1, k-1,
    kdim, kdiss1, [LCuH]0 and [HBpin]0 varied) is the Fig. 9B set; S19 (kins and kdim varied) is Fig. 11B.
(2) Main-text Fig. 11B: % conversion at 10 h vs dG_ins for dG_dim = 15.8 (DTBM-SEGPHOS) and 8.1 kcal/mol
    (SEGPHOS), Table S19 constants, Fig. S67 network.
Digitised points from the published figures (read off a 250 dpi render, +-0.002 M / +-0.1 kcal/mol)
are compared with the rebuilt curves. Writes out/b4_trends.json and figs/b4_*.png.
"""
import json, os
import numpy as np
from scipy.optimize import brentq
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from cuh_model import build, run, HERE
from tonkit.ode import simulate

KBT_H = 1.380649e-23 * 298.15 / 6.62607015e-34
RT = 8.314462618 * 298.15 / 4184.0
eyring = lambda dG: KBT_H * np.exp(-dG / RT)
out = {}

# ------------------------------------------------------------------------------------- Fig. 9B
S18 = dict(k1=1.89e9, km1=1.0e6, kdim=17.4, kdiss1=3.0e-5)


def flux_ratio(cu, hb, T=None):
    """Integrated event counts: unimolecular kdiss1*R vs bimolecular kdim*LCuH^2 (until Cu is dead).
    Also the t = 0 ratio after the fast pre-equilibrium."""
    net = build(dict(kins=0.0, ktm=0.0, kBHE=0.0, kdiss2=0.0, **S18), LCuH0=cu, HBpin0=hb, CP0=0.0)
    # add counters
    net.add_species("Nuni"); net.add_species("Nbi")
    net.rx("diss1").products["Nuni"] = 1
    net.rx("dim").products["Nbi"] = 1
    res, _ = simulate(net, 1e7, rtol=1e-8, scale="auto", stop_dead=1e-4)
    y = {n: res.y[i, -1] for i, n in enumerate(res.names)}
    # t=0 after pre-equilibrium: solve F(1 + K h) = cu, h = hb - (cu - F)
    K = S18["k1"] / S18["km1"]
    g = lambda F: F * (1 + K * (hb - (cu - F))) - cu
    F = brentq(g, 0.0, cu) if hb > 0 else cu
    h = hb - (cu - F)
    r0 = S18["kdiss1"] * K * h * F / (S18["kdim"] * F**2)
    return y["Nuni"] / y["Nbi"], r0


cus = np.linspace(0.25e-3, 10e-3, 24)
hbs = np.linspace(1e-3, 0.10, 26)
Rint = np.zeros((len(hbs), len(cus))); R0 = np.zeros_like(Rint)
for i, hb in enumerate(hbs):
    for j, cu in enumerate(cus):
        Rint[i, j], R0[i, j] = flux_ratio(cu, hb)
# digitised contour points from main-text Fig. 9B (x = [Cu]0 / mM, y = [HBpin]0 / M)
dig9 = {"10:1": [(4.97, 0.100)], "5:1": [(10.0, 0.100)], "2:1": [(10.0, 0.0668)],
        "1:1": [(10.0, 0.0497), (4.0, 0.0304), (2.0, 0.021)], "1:2": [(10.0, 0.0328)],
        "1:5": [(10.0, 0.0273)], "1:10": [(10.0, 0.0217)]}
ratio_of = {"10:1": 10, "5:1": 5, "2:1": 2, "1:1": 1, "1:2": 0.5, "1:5": 0.2, "1:10": 0.1}
cmp9 = []
for lab, pts in dig9.items():
    for (x, y) in pts:
        ri, r0 = flux_ratio(x * 1e-3, y)
        cmp9.append(dict(contour=lab, cu_mM=x, hb_M=y, ratio_published=ratio_of[lab], ratio_integrated=ri, ratio_t0=r0))
out["fig9B"] = cmp9
fig, axs = plt.subplots(1, 2, figsize=(12, 4.8))
for ax, Z, ttl in [(axs[0], Rint, "integrated over the decay"), (axs[1], R0, "at t = 0 (after pre-equilibrium)")]:
    cs = ax.contour(cus * 1e3, hbs, np.log10(Z), levels=np.log10([0.1, 0.2, 0.5, 1, 2, 5, 10]), colors="k", linewidths=0.8)
    ax.clabel(cs, fmt={np.log10(v): l for l, v in ratio_of.items()}, fontsize=7)
    im = ax.pcolormesh(cus * 1e3, hbs, np.log10(Z), cmap="RdBu", vmin=-1, vmax=1, shading="auto")
    for lab, pts in dig9.items():
        for (x, y) in pts:
            ax.plot(x, y, "o", mfc="none", mec="g", ms=7)
    ax.set_xlabel("[Cu_TOT]0 / mM"); ax.set_ylabel("[HBpin]0 / M"); ax.set_title(f"Fig. 9B rebuilt: {ttl}")
fig.colorbar(im, ax=axs, label="log10(unimolecular : bimolecular)")
fig.savefig(os.path.join(HERE, "figs", "b4_fig9B.png"), dpi=130); plt.close(fig)

# ------------------------------------------------------------------------------------- Fig. 11B
S19 = dict(kBHE=0.0, ktm=3.18e6, k1=6.79e5, km1=3.57e2, kdiss1=3.0e-5, kdiss2=0.0)


def conv10h(dG_ins, dG_dim):
    k = dict(S19, kins=eyring(dG_ins), kdim=eyring(dG_dim))
    net = build(k, LCuH0=0.02, CP0=0.4, HBpin0=0.2)
    s = run(net, np.array([36000.0]), rtol=1e-8)
    return float(s["P"][-1] / 0.2)


dGs = np.arange(8.0, 24.01, 0.1)
curves = {}
for lab, dd in [("DTBM-SEGPHOS (15.8)", 15.8), ("SEGPHOS (8.1)", 8.1)]:
    curves[lab] = [conv10h(g, dd) for g in dGs]
# digitised from main-text Fig. 11B: (dG_ins, % conversion)
dig11 = {"DTBM-SEGPHOS (15.8)": [(18.47, 80), (18.98, 50), (19.75, 20)],
         "SEGPHOS (8.1)": [(12.6, 80), (12.98, 50), (13.6, 20)]}
cmp11 = []
for lab, pts in dig11.items():
    dd = 15.8 if "DTBM" in lab else 8.1
    for (g, pc) in pts:
        # dG_ins at which the rebuilt curve passes the same conversion
        f = lambda x: conv10h(x, dd) - pc / 100
        g_model = brentq(f, g - 3, g + 3, xtol=1e-3)
        cmp11.append(dict(curve=lab, conv_pct=pc, dG_published=g, dG_model=g_model, shift=g_model - g,
                          conv_model_at_published_dG=100 * conv10h(g, dd)))
# where the plateau ends (conversion < 99 %)
for lab, dd in [("DTBM-SEGPHOS (15.8)", 15.8), ("SEGPHOS (8.1)", 8.1)]:
    c = np.array(curves[lab]); out.setdefault("fig11B_plateau_end", {})[lab] = float(dGs[np.argmax(c < 0.99)])
out["fig11B"] = cmp11
# substrates marked on Fig. 11B: cyclopentene 17.1, trans-3-hexene 18.1 (Table S1)
out["fig11B_marked"] = {f"{name} ({g})": 100 * conv10h(g, 15.8) for name, g in [("cyclopentene", 17.1), ("trans-3-hexene", 18.1)]}
out["SEGPHOS_cyclopentene_conv10h_pct"] = 100 * conv10h(17.1, 8.1)
fig, ax = plt.subplots(figsize=(6, 4.2))
for lab, c in curves.items():
    ax.plot(dGs, 100 * np.array(c), lw=2, label=lab)
for lab, pts in dig11.items():
    ax.plot([p[0] for p in pts], [p[1] for p in pts], "ko", mfc="none")
ax.set_xlabel("dG_ins / kcal mol-1"); ax.set_ylabel("% conversion at 10 h"); ax.legend(); ax.set_title("Fig. 11B rebuilt (Table S19); circles = digitised")
fig.tight_layout(); fig.savefig(os.path.join(HERE, "figs", "b4_fig11B.png"), dpi=130); plt.close(fig)
json.dump(out, open(os.path.join(HERE, "out", "b4_trends.json"), "w"), indent=1)
for r in cmp9: print({k: (round(v, 3) if isinstance(v, float) else v) for k, v in r.items()})
for r in cmp11: print({k: (round(v, 3) if isinstance(v, float) else v) for k, v in r.items()})
print(out["fig11B_plateau_end"], out["fig11B_marked"], out["SEGPHOS_cyclopentene_conv10h_pct"])
