"""C1: reproduce Hall 2019 (Case C) with the published model and constants.

(a) Rebuild vs the authors' own simulations (Figs. 8b/11a: catalyst speciation; Fig. 11b: equilibrium conversion).
(b) Published constants vs the experimental FlowNMR data digitised from Fig. 9 (conversion vs time, 1-40 equiv KOH,
    2 mM Ru) and Fig. 10 (hydride 3 vs time, 1-40 equiv).
(c) Minimal refit: the adduct constant K4 = k4/k-4 and the order n in KOH (Scheme 3 writes 1/4 KOH), with k5 and
    the cycle constants kept; tests whether a pure reservoir (no base-dependent death) explains Figs. 9-10.
Digitised values: read from 220 dpi renders, +-1.5 % conversion, +-0.03 mM.
"""
import json, os
import numpy as np
from scipy.optimize import least_squares
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from ath_model import run_events, HALL, HALL_PRINTED

HERE = os.path.dirname(os.path.abspath(__file__))
out = {}
# ---------------------------------------------------------------- (a) authors' simulation
s = run_events(t_pre=600, t_after=9000, t_eval=np.array([0.0, 60.0, 600.0, 3000.0, 9000.0]))
s_pr = run_events(HALL_PRINTED, t_pre=600, t_after=9000, t_eval=np.array([0.0, 60.0, 9000.0, 2e5]))
out["a_printed_constants"] = {"1 min after AP (mM)": {n: 1e3 * s_pr[n][1] for n in ("C2", "C3", "C4", "C5")},
                              "150 min after AP (mM)": {n: 1e3 * s_pr[n][2] for n in ("C2", "C3", "C4", "C5")},
                              "conversion at 2e5 s": float(s_pr["conv"][-1])}
pre_end = {n: s["pre"][n][-1] for n in ("C2", "C3", "C4", "C5")}
fig11a_read = {"t=20 min (just after AP)": dict(C2=0.85, C3=0.88, C4=0.15), "t=170 min": dict(C2=0.53, C3=0.60, C4=0.10, C5=0.80)}
# times: Fig. 11a x axis counts from t = 0 with AP at 20 min, so 170 min = 9000 s after AP
out["a_rebuild"] = {"end of pre-incubation (mM)": {k: 1e3 * v for k, v in pre_end.items()},
                    "1 min after AP (mM)": {n: 1e3 * s[n][1] for n in ("C2", "C3", "C4", "C5")},
                    "150 min after AP (mM)": {n: 1e3 * s[n][-1] for n in ("C2", "C3", "C4", "C5")},
                    "conversion 150 min after AP": float(s["conv"][-1]),
                    "Fig11a_read_mM": fig11a_read}
s_long = run_events(t_pre=600, t_after=2e5, t_eval=np.array([2e5]))
out["a_rebuild"]["conversion at 2e5 s (equilibrium/dead)"] = float(s_long["conv"][-1])
eq = {}
for neq in (1, 2.5, 5, 10, 20, 40):
    sl = run_events(KOH=0.002 * neq, t_pre=600, t_after=1e5, t_eval=np.array([1e5]))
    eq[neq] = float(sl["conv"][-1])
out["a_rebuild"]["final conversion vs equiv KOH (Hall constants)"] = eq

# ---------------------------------------------------------------- (b) data digitised from Figs. 9 and 10
EQ = [1, 2.5, 5, 10, 20, 40]
fig9 = {1: {20: 54, 40: 73, 120: 84}, 2.5: {20: 49, 40: 69, 120: 82.5}, 5: {20: 46, 40: 65, 120: 78},
        10: {20: 43, 40: 62, 120: 76.5}, 20: {20: 37, 40: 57, 120: 74.5}, 40: {20: 32, 40: 51, 120: 72}}
# Fig. 10: hydride 3 (mM) ~8 min and ~123 min after acetophenone addition (t = 35 and 150 min on the plot)
fig10 = {1: {8: 1.15, 123: 0.92}, 10: {8: 0.86, 123: 0.66}, 20: {8: 0.76, 123: 0.55}, 40: {8: 0.63, 123: 0.43}}
T_PRE = 1020.0
out["digitised"] = dict(fig9_conversion_pct=fig9, fig10_hydride_mM=fig10, pre_incubation_s=T_PRE)


def predict(k, n_KOH=1.0):
    pc, ph = {}, {}
    tt = np.array([0, 8, 20, 40, 120, 123]) * 60.0
    for neq in EQ:
        s = run_events(k, KOH=0.002 * neq, t_pre=T_PRE, t_eval=tt, n_KOH=n_KOH)
        pc[neq] = {20: 100 * s["conv"][2], 40: 100 * s["conv"][3], 120: 100 * s["conv"][4]}
        ph[neq] = {8: 1e3 * s["C3"][1], 123: 1e3 * s["C3"][5]}
    return pc, ph


def resid(k, n_KOH=1.0):
    pc, ph = predict(k, n_KOH)
    r = [(pc[e][t] - fig9[e][t]) / 1.5 for e in EQ for t in (20, 40, 120)]
    r += [(ph[e][t] - fig10[e][t]) / 0.03 for e in fig10 for t in (8, 123)]
    return np.array(r)


def summarise(label, k, n_KOH=1.0):
    pc, ph = predict(k, n_KOH)
    r = resid(k, n_KOH)
    d9 = np.array([pc[e][t] - fig9[e][t] for e in EQ for t in (20, 40, 120)])
    d10 = np.array([ph[e][t] - fig10[e][t] for e in fig10 for t in (8, 123)])
    return dict(label=label, chi2=float(np.sum(r**2)), n=len(r), rmse_conv_pct=float(np.sqrt(np.mean(d9**2))),
                max_abs_conv_pct=float(np.max(np.abs(d9))), rmse_hydride_mM=float(np.sqrt(np.mean(d10**2))),
                pred_conv=pc, pred_hydride=ph)

res = [summarise("printed constants (k2, k-2 as in SI)", HALL_PRINTED),
       summarise("published constants, k2/k-2 swapped (n = 1, K4 = 10 M^-1)", HALL)]
# refit K4 (k4 with k-4 fixed) and the KOH order n; optionally k5 as a control
def fitter(free, n_free):
    def f(x):
        k = dict(HALL); i = 0
        for nm in free:
            k[nm] = np.exp(x[i]); i += 1
        n = x[i] if n_free else 1.0
        return resid(k, n)
    x0 = [np.log(HALL[nm]) for nm in free] + ([0.5] if n_free else [])
    if n_free:      # n != 1 uses the pseudo-first-order adduct step (constant excess KOH)
        pass
    lo = [np.log(HALL[nm]) - 7 for nm in free] + ([0.05] if n_free else []); hi = [np.log(HALL[nm]) + 7 for nm in free] + ([1.0] if n_free else [])
    r = least_squares(f, x0, bounds=(lo, hi))
    k = dict(HALL); i = 0
    for nm in free:
        k[nm] = float(np.exp(r.x[i])); i += 1
    n = float(r.x[i]) if n_free else 1.0
    return k, n
for free, nf, lab in [(["k4"], False, "refit K4 (n = 1)"), (["k4"], True, "refit K4 and n"),
                      (["k4", "k5"], True, "refit K4, n and k5 (control)"),
                      (["k4", "k5", "k3", "km3"], True, "refit K4, n, k5, k3, k-3")]:
    k, n = fitter(free, nf)
    d = summarise(lab, k, n); d.update(k4=k["k4"], K4=k["k4"] / k["km4"], n_KOH=n, k5=k["k5"], k3=k["k3"], km3=k["km3"])
    res.append(d)
out["b_fits"] = res
for d in res:
    print(f"{d['label']:42s} chi2={d['chi2']:8.1f}/{d['n']}  rmse conv {d['rmse_conv_pct']:.2f} %  max {d['max_abs_conv_pct']:.1f} %  rmse hydride {d['rmse_hydride_mM']:.3f} mM",
          {k: round(d[k], 4) for k in ("K4", "n_KOH", "k5") if k in d})

# figure
best = min(res[2:], key=lambda d: d['chi2'])
k_best = dict(HALL, k4=best["k4"], k5=best["k5"], k3=best["k3"], km3=best["km3"]); n_best = best["n_KOH"]
out["best_fit"] = dict(label=best["label"], k=k_best, n_KOH=n_best)
fig, axs = plt.subplots(1, 3, figsize=(16, 4.4))
tt = np.linspace(0, 7200, 241)
cols = dict(zip(EQ, ["k", "r", "g", "b", "c", "m"]))
for neq in EQ:
    s_pub = run_events(HALL, KOH=0.002 * neq, t_pre=T_PRE, t_eval=tt)
    s_fit = run_events(k_best, KOH=0.002 * neq, t_pre=T_PRE, t_eval=tt, n_KOH=n_best)
    axs[0].plot(tt / 60, 100 * s_pub["conv"], "--", color=cols[neq], lw=1)
    axs[0].plot(tt / 60, 100 * s_fit["conv"], "-", color=cols[neq], lw=1.2, label=f"{neq} equiv")
    axs[0].plot(list(fig9[neq].keys()), list(fig9[neq].values()), "o", color=cols[neq])
    axs[1].plot(tt / 60, 1e3 * s_pub["C3"], "--", color=cols[neq], lw=1)
    axs[1].plot(tt / 60, 1e3 * s_fit["C3"], "-", color=cols[neq], lw=1.2)
    if neq in fig10:
        axs[1].plot(list(fig10[neq].keys()), list(fig10[neq].values()), "s", color=cols[neq])
axs[0].set_xlabel("t after acetophenone / min"); axs[0].set_ylabel("conversion / %"); axs[0].legend(fontsize=7)
axs[0].set_title("Fig. 9: dashed = published (k2 swap), solid = best refit")
axs[1].set_xlabel("t after acetophenone / min"); axs[1].set_ylabel("[3] / mM"); axs[1].set_title("Fig. 10 (hydride)")
s = run_events(t_pre=600, t_after=9000, t_eval=np.linspace(0, 9000, 301))
for n_, c in zip(("C2", "C3", "C4", "C5"), ("b", "r", "orange", "g")):
    axs[2].plot((s["pre"]["t"] + 1200) / 60, 1e3 * s["pre"][n_], color=c)
    axs[2].plot((s["t"] + 1200) / 60, 1e3 * s[n_], color=c, label=n_)
for lab_, pts in fig11a_read.items():
    tm = 20 if "20" in lab_ else 170
    for n_, v in pts.items():
        axs[2].plot(tm, v, "kx")
axs[2].legend(); axs[2].set_xlabel("t / min (Fig. 11a axis)"); axs[2].set_ylabel("mM"); axs[2].set_title("rebuild of Fig. 11a (x = read off)")
fig.tight_layout(); fig.savefig(os.path.join(HERE, "figs", "c1_reproduce.png"), dpi=130); plt.close(fig)
json.dump(out, open(os.path.join(HERE, "out", "c1_reproduce.json"), "w"), indent=1, default=float)
print(json.dumps(out["a_rebuild"], indent=1, default=float))
