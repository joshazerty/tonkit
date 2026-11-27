"""C5: how much base-induced TON loss do the Hall 2019 data allow? Profile likelihood on the dense data.

For the two no-go-breaking extensions of c4 (M3: the base adduct 4 decays to dead Ru at k6; M4: base attacks 2,
2 -> dead at k7 [KOH_ex]^n), fix the death constant on a grid, refit the other constants (K4, n, k5, k3, k-3),
and record chi2 and the catalyst-limited TON ratio TON(40 equiv)/TON(1 equiv) at fixed composition.
The residuals are systematic (reduced chi2 ~27 with sigma 0.5 % / 0.02 mM), so the errors are rescaled by
s^2 = chi2_min / (N - k) before the cut: allowed = chi2 - chi2_min <= 4 s^2 (about 2 sigma for one parameter).
Writes out/c5_profile.json and figs/c5_profile.png.
"""
import json, os
import numpy as np
from scipy.optimize import least_squares
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__))
src = open(os.path.join(HERE, "c4_judge_base_effect.py")).read()
exec(compile(src[:src.index("fits = {}")], "c4_judge_base_effect", "exec"))      # models, data, residuals, ton_ratio

c4 = json.load(open(os.path.join(HERE, "out", "c4_judge.json")))
start = c4["fits"]["M0 fast pure reservoir"]["params"]
FREE = ["k4", "n", "k5", "k3", "km3"]
x0 = [np.log(start[nm]) if nm in LOGP else start[nm] for nm in FREE]
lo = [x - 6 if nm in LOGP else 0.05 for nm, x in zip(FREE, x0)]
hi = [x + 6 if nm in LOGP else 1.5 for nm, x in zip(FREE, x0)]


def refit(extra):
    def f(x):
        p = unpack(FREE, x); p.update(extra); return residuals(p)
    r = least_squares(f, x0, bounds=(lo, hi), diff_step=1e-4)
    p = unpack(FREE, r.x); p.update(extra)
    return p, float(np.sum(r.fun ** 2))


base_p, chi2_0 = refit({})
N = int(c4["n_points"]["fig9"] + c4["n_points"]["fig10"]); s2 = chi2_0 / (N - len(FREE))
cut = 4 * s2
prof = {}
for key, grid in [("k7", [1e-5, 3e-5, 1e-4, 3e-4, 1e-3, 3e-3]), ("k6", [1e-5, 3e-5, 1e-4, 3e-4, 1e-3])]:
    rows = []
    for v in grid:
        p, chi2 = refit({key: v})
        ratio, _ = ton_ratio(p)
        rows.append(dict(value=v, chi2=chi2, dchi2=chi2 - chi2_0, allowed=bool(chi2 - chi2_0 <= cut),
                         TON_ratio_40_vs_1=ratio, k5=p["k5"], n=p["n"]))
        print(f"{key} = {v:8.1e}  dchi2 {chi2 - chi2_0:9.1f} (cut {cut:.1f})  TON(40)/TON(1) {ratio:.3f}  k5 {p['k5']:.2e}")
    prof[key] = rows
allowed = [r["TON_ratio_40_vs_1"] for k in prof for r in prof[k] if r["allowed"]]
out = dict(chi2_min=chi2_0, N=N, s2=s2, cut=cut, base_fit=base_p, profiles=prof,
           max_TON_loss_allowed_40equiv=1 - min(allowed) if allowed else 0.0)
json.dump(out, open(os.path.join(HERE, "out", "c5_profile.json"), "w"), indent=1, default=float)
print(f"largest TON loss at 40 equiv allowed by the data (2 sigma, rescaled): {100 * out['max_TON_loss_allowed_40equiv']:.1f} %")

fig, ax = plt.subplots(figsize=(6.5, 4.2))
for key, mk in (("k7", "o-"), ("k6", "s-")):
    r = prof[key]
    ax.plot([x["TON_ratio_40_vs_1"] for x in r], [x["dchi2"] / s2 for x in r], mk, label={"k7": "base attack on 2 (M4)", "k6": "adduct decays (M3)"}[key])
ax.axhline(4, color="k", ls=":", lw=1); ax.set_xlabel("TON(40 equiv KOH) / TON(1 equiv), catalyst-limited")
ax.set_ylabel("delta chi2 / s^2"); ax.set_yscale("symlog", linthresh=1); ax.set_ylim(0, 2e3); ax.legend(fontsize=8)
ax.set_title("Hall 2019 dense data: TON loss allowed by the fit")
fig.tight_layout(); fig.savefig(os.path.join(HERE, "figs", "c5_profile.png"), dpi=130); plt.close(fig)
