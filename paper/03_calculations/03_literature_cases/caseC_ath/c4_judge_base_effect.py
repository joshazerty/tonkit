"""C4: does the Hall 2019 base effect behave as a pure reservoir? A judgement of the Case C fit on dense data.

The P3 refit (c1) used 26 hand-read points. Here the published Figs. 9 and 10 are digitised densely by colour
(c3_digitise.py: ~390 conversion points, ~310 hydride points) and two questions are asked.

(1) Model-free test of the no-go fingerprint. A pure reservoir with fast exchange slows every catalyst-time
    process by the same factor D, so each run must be the 1-equiv run with its clock slowed:
    conv_e(t) = conv_1(t / D_e), one constant D_e per base level (T1/T2). D_e is read point by point by
    inverting the 1-equiv curve; a constant D_e passes, a D_e that drifts with conversion fails.
(2) Model comparison on all dense points (own scipy right-hand sides, no tonkit), SI network with k2/k-2
    swapped, cycle constants k3, k-3 and the deactivation k5 refitted in every model:
      M0  fast pure reservoir on 2 (K4 [KOH_ex]^n), death k5 from 3 only            (the c1 refit; no-go holds)
      M1  M0 with slow exchange (k-4 free)                                           (no-go holds)
      M2  M0 + product-alkoxide reservoir on 2 (K_P [KOH_ex]^n [PE])                 (no-go holds: T2)
      M3  M0 + the reservoir itself decays, 4 -> dead (k6)                           (no-go broken)
      M4  M0 + base attack on 2, 2 -> dead at k7 [KOH_ex]^n                          (no-go broken)
    Each model's catalyst-limited TON (fixed composition, 20 uM Ru, 40 vs 1 equiv) is reported: M0-M2 give
    exactly 1 by Theorem 1; M3-M4 give the TON lost to base.
Weights: sigma = 0.5 % conversion, 0.02 mM hydride (digitising ~0.15 % / 0.007 mM plus the point scatter).
Writes out/c4_judge.json and figs/c4_judge.png.
"""
import csv, json, os
import numpy as np
from scipy.integrate import solve_ivp
from scipy.optimize import least_squares
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__))
RU, AP0, IPA0, T_PRE = 2e-3, 0.4, 12.64, 1000.0      # Fig. 10: catalyst at 10.4 min, acetophenone at 27.1 min
T_AP_FIG10 = 27.1                                      # min, dashed line in Fig. 10
SIG_C, SIG_H = 0.5, 0.02
EQ9 = [1, 2.5, 5, 10, 20, 40]; EQ10 = [1, 10, 20, 40]


def load():
    f9 = {}
    for r in csv.DictReader(open(os.path.join(HERE, "digitised", "fig9_conversion.csv"))):
        f9.setdefault(float(r["equiv"]), []).append((float(r["t_min"]), float(r["conv_pct"])))
    f10 = {}
    for r in csv.DictReader(open(os.path.join(HERE, "digitised", "fig10_hydride.csv"))):
        t = float(r["t_min"]) - T_AP_FIG10
        if t > 1.5:                                    # skip the mixing transient right after the addition
            f10.setdefault(float(r["equiv"]), []).append((t, float(r["hydride_mM"])))
    return ({k: np.array(sorted(v)) for k, v in f9.items()}, {k: np.array(sorted(v)) for k, v in f10.items()})


F9, F10 = load()

# ------------------------------------------------------------------ (1) model-free time-rescaling test
ref = F9[1.0]
c_ref = np.maximum.accumulate(ref[:, 1]); t_ref = ref[:, 0]
BANDS = [(10, 30), (30, 50), (50, 65), (65, 75)]
collapse = {}
for e in EQ9[1:]:
    t, c = F9[e][:, 0], F9[e][:, 1]
    m = (c > c_ref[0]) & (c < 75.0)
    D = t[m] / np.interp(c[m], c_ref, t_ref)
    collapse[e] = {f"{lo}-{hi} %": float(np.median(D[(c[m] >= lo) & (c[m] < hi)])) for lo, hi in BANDS
                   if np.any((c[m] >= lo) & (c[m] < hi))}
    vals = list(collapse[e].values())
    collapse[e]["drift (last band / first band)"] = vals[-1] / vals[0]


# ------------------------------------------------------------------ (2) models
BASE = dict(k1=1000.0, k2=0.032, km2=1.0, k3=1.0, km3=0.168, k4=1.0, km4=0.1, k5=1e-4,
            n=1.0, kP4=0.0, k6=0.0, k7=0.0)


def rhs(t, y, p, ex, ap_on):
    C1, C2, C3, C4, C4p, C5, IPA, Ac, AP, PE = y
    exn = ex ** p["n"] if ex > 0 else 0.0
    act = p["k1"] * C1 * (ex + RU)                     # activation by KOH (fast)
    r2 = p["k2"] * C2 * IPA - p["km2"] * C3 * Ac
    r3 = (p["k3"] * C3 * AP - p["km3"] * C2 * PE) if ap_on else 0.0
    r4 = p["k4"] * exn * C2 - p["km4"] * C4            # base adduct 4 (the reservoir on 2)
    r4p = p["kP4"] * exn * PE * C2 - p["km4"] * C4p     # product-alkoxide adduct (M2)
    d5 = p["k5"] * C3; d6 = p["k6"] * C4; d7 = p["k7"] * exn * C2
    return [-act, act - r2 + r3 - r4 - r4p - d7, r2 - r3 - d5, r4 - d6, r4p, d5 + d6 + d7,
            -r2, r2, -r3, r3]


def run(p, equiv, t_eval_s):
    ex = RU * (equiv - 1.0)
    y0 = [RU, 0, 0, 0, 0, 0, IPA0, 0, 0, 0]
    s1 = solve_ivp(rhs, (0, T_PRE), y0, args=(p, ex, False), method="LSODA", rtol=1e-8, atol=1e-13)
    y = s1.y[:, -1].copy(); y[8] = AP0
    s2 = solve_ivp(rhs, (0, max(t_eval_s) * 1.0000001), y, args=(p, ex, True), t_eval=t_eval_s, method="LSODA",
                   rtol=1e-8, atol=1e-13)
    return s2.y


MODELS = {
    "M0 fast pure reservoir": ["k4", "n", "k5", "k3", "km3"],
    "M1 slow-exchange reservoir": ["k4", "km4", "n", "k5", "k3", "km3"],
    "M2 + product-alkoxide reservoir": ["k4", "kP4", "n", "k5", "k3", "km3"],
    "M3 + decaying reservoir (4 -> dead)": ["k4", "k6", "n", "k5", "k3", "km3"],
    "M4 + base attack on 2 (2 -> dead)": ["k4", "k7", "n", "k5", "k3", "km3"],
}
X0 = dict(k4=1.1, km4=0.1, kP4=1.0, n=0.6, k5=3.3e-5, k3=0.6, km3=0.18, k6=1e-4, k7=1e-3)
LOGP = {"k4", "km4", "kP4", "k5", "k3", "km3", "k6", "k7"}


def unpack(names, x):
    p = dict(BASE)
    for nm, v in zip(names, x):
        p[nm] = float(np.exp(v)) if nm in LOGP else float(v)
    return p


def residuals(p):
    r = []
    for e in EQ9:
        d = F9[e]; y = run(p, e, d[:, 0] * 60)
        r.append((100 * y[9] / AP0 - d[:, 1]) / SIG_C)
    for e in EQ10:
        d = F10[e]; y = run(p, e, d[:, 0] * 60)
        r.append((1e3 * y[2] - d[:, 1]) / SIG_H)
    return np.concatenate(r)


def ton_ratio(p, equiv=40.0, ru=2e-5):
    """Catalyst-limited TON at fixed composition (AP 0.4 M, PE 0, Ac 0, IPA 12.64 M held), equiv vs 1."""
    out = []
    for e in (1.0, equiv):
        ex = RU * (e - 1.0)
        def f(t, y):
            C2, C3, C4, C4p, P = y
            exn = ex ** p["n"] if ex > 0 else 0.0
            r2 = p["k2"] * C2 * IPA0; r3 = p["k3"] * C3 * AP0
            r4 = p["k4"] * exn * C2 - p["km4"] * C4; r4p = 0.0       # no product at fixed composition
            return [-r2 + r3 - r4 - p["k7"] * exn * C2, r2 - r3 - p["k5"] * C3, r4 - p["k6"] * C4, r4p, r3]
        ev = lambda t, y: y[0] + y[1] + y[2] - 1e-9 * ru
        ev.terminal = True
        s = solve_ivp(f, (0, 1e12), [ru, 0, 0, 0, 0], method="LSODA", rtol=1e-10, atol=1e-18, events=ev)
        out.append(s.y[4, -1] / ru)
    return out[1] / out[0], out


fits = {}
for name, names in MODELS.items():
    x0 = [np.log(X0[nm]) if nm in LOGP else X0[nm] for nm in names]
    lo = [x - 9 if nm in LOGP else 0.05 for nm, x in zip(names, x0)]
    hi = [x + 9 if nm in LOGP else 1.5 for nm, x in zip(names, x0)]
    r = least_squares(lambda x: residuals(unpack(names, x)), x0, bounds=(lo, hi), x_scale=1.0, diff_step=1e-4)
    p = unpack(names, r.x)
    res = residuals(p); n9 = sum(len(F9[e]) for e in EQ9); chi2 = float(np.sum(res**2)); N = len(res); k = len(names)
    rc = res[:n9] * SIG_C; rh = res[n9:] * SIG_H
    ratio, tons = ton_ratio(p)
    fits[name] = dict(params={nm: p[nm] for nm in names}, chi2=chi2, N=N, k=k, AIC=chi2 + 2 * k,
                      BIC=chi2 + k * np.log(N), rmse_conv_pct=float(np.sqrt(np.mean(rc**2))),
                      rmse_hydride_mM=float(np.sqrt(np.mean(rh**2))), TON_ratio_40_vs_1=ratio, TON_1_40=tons)
    print(f"{name:38s} chi2 {chi2:8.1f} (N {N}, k {k})  AIC {chi2 + 2*k:8.1f}  rmse {fits[name]['rmse_conv_pct']:.2f} % / "
          f"{fits[name]['rmse_hydride_mM']:.3f} mM  TON(40)/TON(1) {ratio:.3f}", {a: f"{b:.3g}" for a, b in fits[name]['params'].items()})

best = min(fits, key=lambda n: fits[n]["AIC"])
for n in fits:
    fits[n]["dAIC"] = fits[n]["AIC"] - fits[best]["AIC"]
out = dict(collapse_test=collapse, fits=fits, best_by_AIC=best, sigma=dict(conv_pct=SIG_C, hydride_mM=SIG_H),
           n_points=dict(fig9=int(sum(len(F9[e]) for e in EQ9)), fig10=int(sum(len(F10[e]) for e in EQ10))))
json.dump(out, open(os.path.join(HERE, "out", "c4_judge.json"), "w"), indent=1, default=float)
print("collapse test D_e by conversion band:", json.dumps(collapse, indent=0))
print("best by AIC:", best, {n: round(fits[n]["dAIC"], 1) for n in fits})

# ------------------------------------------------------------------ figure
fig, axs = plt.subplots(1, 3, figsize=(17, 4.6))
cols = dict(zip(EQ9, ["k", "r", "g", "b", "c", "m"]))
tt = np.linspace(0.01, 120, 200) * 60
show = [best] + [n for n in ("M0 fast pure reservoir",) if n != best]
for e in EQ9:
    axs[0].plot(F9[e][:, 0], F9[e][:, 1], ".", color=cols[e], ms=3)
    for n, ls in zip(show, ("-", "--")):
        y = run(unpack(MODELS[n], [np.log(fits[n]["params"][nm]) if nm in LOGP else fits[n]["params"][nm]
                                  for nm in MODELS[n]]), e, tt)
        axs[0].plot(tt / 60, 100 * y[9] / AP0, ls, color=cols[e], lw=1)
for e in EQ10:
    axs[1].plot(F10[e][:, 0], F10[e][:, 1], ".", color=cols[e], ms=3)
    for n, ls in zip(show, ("-", "--")):
        tt2 = np.linspace(1.5, 123, 200) * 60
        y = run(unpack(MODELS[n], [np.log(fits[n]["params"][nm]) if nm in LOGP else fits[n]["params"][nm]
                                  for nm in MODELS[n]]), e, tt2)
        axs[1].plot(tt2 / 60, 1e3 * y[2], ls, color=cols[e], lw=1)
axs[0].set_xlabel("t after acetophenone / min"); axs[0].set_ylabel("conversion / %")
axs[0].set_title(f"Fig. 9 dense; solid {show[0].split()[0]}, dashed M0")
axs[1].set_xlabel("t after acetophenone / min"); axs[1].set_ylabel("[3] / mM"); axs[1].set_title("Fig. 10 dense")
for e in EQ9[1:]:
    b = collapse[e]; ks = [k for k in b if k.endswith("%")]
    axs[2].plot(range(len(ks)), [b[k] for k in ks], "o-", color=cols[e], label=f"{e} equiv")
axs[2].set_xticks(range(len(BANDS))); axs[2].set_xticklabels([f"{lo}-{hi}%" for lo, hi in BANDS])
axs[2].set_ylabel("effective clock factor D_e"); axs[2].set_xlabel("conversion band")
axs[2].set_title("pure reservoir: D_e flat in each run"); axs[2].legend(fontsize=7)
fig.tight_layout(); fig.savefig(os.path.join(HERE, "figs", "c4_judge.png"), dpi=130); plt.close(fig)
