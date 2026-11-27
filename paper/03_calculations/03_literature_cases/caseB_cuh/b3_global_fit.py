"""B3: one parameter set for all five cyclopentene datasets, and a check of Table S13.

(a) Shared-constant tests on DS1-5 (initial concentrations from Tables S7-S11):
    'S1 consensus'  = Table S1 values (kins 1.86, kdim 17.4, K = 1.89e3 M^-1 with k-1 as in S7) + S7 for the rest
    'median S7-S11' = per-parameter median of the five published fits
    'global refit'  = least squares on all five datasets at once (8 shared constants), with the
                      Jacobian covariance (log scale) as the uncertainty.
(b) Table S13 (trans-3-hexene, racemic / enantiopure, Fig. S68): the printed constants do not
    reproduce Fig. S68 in this rebuild (b2); refit with the Fig. S68 network (kdiss2 acts on LCuH),
    shared constants except kdim, R0 and HBpin0 free per run (the authors fitted initial states too).
Writes out/b3_global_fit.json, out/b3_shared_sets.csv, figs/b3_global_fit.png, figs/b3_s13_refit.png.
"""
import csv, json, os
import numpy as np
from scipy.optimize import least_squares
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from cuh_model import (read_param_table, read_timecourse, build, table_k, table_init, run, metrics,
                       noise_floor, HERE)

COLS = {"cyclopentene": "CP", "(cyclopentyl)Bpin": "P", "LCu(cyclopentyl)": "LCuCp", "LCu(H2Bpin)": "R"}
SETS = [(7, 25), (8, 26), (9, 27), (10, 28), (11, 29)]
NAMES = ["kins", "kBHE", "ktm", "k1", "km1", "kdim", "kdiss1", "kdiss2"]
P = [read_param_table(t) for t, _ in SETS]
D = [read_timecourse(d) for _, d in SETS]
INIT = [table_init(p) for p in P]
# weights: 1/noise per species and dataset, floored
W = []
for d in D:
    w = {}
    for col, sp in COLS.items():
        nf = noise_floor(None, d[col])
        floor = 1.5e-4 if sp in ("CP", "P") else 2.0e-5
        w[col] = 1.0 / max(nf if np.isfinite(nf) else floor, floor)
    W.append(w)


def sims(k):
    return [run(build(k, **ini), d["t"], rtol=1e-8) for ini, d in zip(INIT, D)]


def resid_k(k):
    out = []
    for s, d, w in zip(sims(k), D, W):
        for col, sp in COLS.items():
            r = (s[sp] - d[col]) * w[col]
            out.append(r[np.isfinite(r)])
    return np.concatenate(out)


def score_set(label, k):
    rows = []
    for (tab, dat), s, d in zip(SETS, sims(k), D):
        for col, sp in COLS.items():
            m = metrics(d[col], s[sp])
            if m["n"] < 2:
                continue
            rows.append(dict(set=label, data=f"S{dat}", species=col, r2=m["r2"], rmse=m["rmse"], nrmse=m["nrmse"]))
    return rows


# ------------------------------------------------------------------ shared sets
S7 = table_k(P[0])
consensus = dict(S7); consensus.update(kins=1.86, kdim=17.4, k1=1.89e3 * S7["km1"])
median = {n: float(np.median([table_k(p)[n] for p in P])) for n in NAMES}
x0 = np.log([median[n] for n in NAMES])
lo = x0 - np.log(1e3); hi = x0 + np.log(1e3)
lo[NAMES.index("ktm")] = np.log(1e2); hi[NAMES.index("ktm")] = np.log(1e8)   # partially identifiable (SI Fig. S56)
fun = lambda x: resid_k(dict(zip(NAMES, np.exp(x))))
fit = least_squares(fun, x0, bounds=(lo, hi), x_scale=1.0, max_nfev=400)
kg = dict(zip(NAMES, np.exp(fit.x)))
J = fit.jac
dof = len(fit.fun) - len(x0)
s2 = 2 * fit.cost / dof
try:
    cov = np.linalg.pinv(J.T @ J) * s2
    se = np.sqrt(np.clip(np.diag(cov), 0, None))
except Exception:
    se = np.full(len(x0), np.nan)

rows = score_set("S1 consensus", consensus) + score_set("median S7-S11", median) + score_set("global refit", kg)
per = []
for (tab, dat), p in zip(SETS, P):
    per += [dict(r, set="own table (S%d)" % tab) for r in score_set("x", table_k(p)) if r["data"] == f"S{dat}"]
rows += per
with open(os.path.join(HERE, "out", "b3_shared_sets.csv"), "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=list(rows[0].keys())); w.writeheader(); w.writerows(rows)

summary = {}
for lab in ["own table (S7)", "S1 consensus", "median S7-S11", "global refit"]:
    rr = [r for r in rows if r["set"] == lab or (lab.startswith("own") and r["set"].startswith("own"))]
    summary[lab if not lab.startswith("own") else "own tables (S7-S11)"] = dict(
        min_r2=float(np.min([r["r2"] for r in rr])), median_r2=float(np.median([r["r2"] for r in rr])),
        max_nrmse=float(np.max([r["nrmse"] for r in rr])))
out = dict(consensus=consensus, median=median, global_fit=kg,
           global_fit_se_log=dict(zip(NAMES, se.tolist())),
           global_fit_ci95=dict((n, [float(np.exp(x - 1.96 * e)), float(np.exp(x + 1.96 * e))]) for n, x, e in zip(NAMES, fit.x, se)),
           K_global=kg["k1"] / kg["km1"], chi2_per_dof=float(s2), n_resid=int(len(fit.fun)), summary=summary)

# ------------------------------------------------------------------ figure: global refit on DS1-5
fig, axs = plt.subplots(2, 5, figsize=(20, 7))
for j, ((tab, dat), s, d) in enumerate(zip(SETS, sims(kg), D)):
    t = d["t"] / 3600
    for col, sp, c, row in [("cyclopentene", "CP", "C0", 0), ("(cyclopentyl)Bpin", "P", "C4", 0),
                            ("LCu(H2Bpin)", "R", "C1", 1), ("LCu(cyclopentyl)", "LCuCp", "C9", 1)]:
        axs[row, j].plot(t, d[col], "o", ms=3, color=c, alpha=.6); axs[row, j].plot(t, s[sp], "k-", lw=1)
    axs[0, j].set_title(f"DS{j+1} (S{dat}): global constants")
    axs[1, j].set_xlabel("t / h")
fig.tight_layout(); fig.savefig(os.path.join(HERE, "figs", "b3_global_fit.png"), dpi=120); plt.close(fig)

# ------------------------------------------------------------------ (b) Table S13 refit (Fig. S68 network)
HX = {"trans-3-hexene": "CP", "(hexan-3-yl)Bpin": "P", "LCu(H2Bpin)": "R"}
ps = [read_param_table(13, column=c) for c in (0, 1)]
ds = [read_timecourse(31), read_timecourse(32)]
nm = ["kins", "kBHE", "ktm", "k1", "km1", "kdiss1", "kdiss2"]
base = table_k(ps[0])


def s13_sims(x):
    out = []
    for j, (p, d) in enumerate(zip(ps, ds)):
        k = dict(base); k.update(dict(zip(nm, np.exp(x[:7])))); k["kdim"] = np.exp(x[7 + j])
        ini = table_init(p, alkene_key="[trans-3-hexene]0"); ini["R0"] = np.exp(x[9 + j]); ini["HBpin0"] = np.exp(x[11 + j])
        out.append((run(build(k, **ini, diss2_from="LCuH"), d["t"], rtol=1e-7), ini))
    return out


def s13_resid(x):
    out = []
    for (s, _), d in zip(s13_sims(x), ds):
        for col, sp in HX.items():
            out.append((s[sp] - d[col]) / (2e-5 if sp == "R" else 1e-4))
    return np.concatenate(out)


xp = np.log([base[n] for n in nm] + [ps[0]["kdim"], ps[1]["kdim"], ps[0]["[LCuH2Bpin]0"], ps[1]["[LCuH2Bpin]0"],
                                     ps[0]["[HBpin]0"], ps[1]["[HBpin]0"]])
best = None
rng = np.random.default_rng(1)
for trial in range(6):
    xs = xp + (rng.normal(0, 1.0, len(xp)) * np.r_[np.ones(9), np.zeros(4)] if trial else 0)
    try:
        r = least_squares(s13_resid, xs, max_nfev=150)
    except Exception:
        continue
    if best is None or r.cost < best.cost:
        best = r
xb = best.x
s13 = {"published_ssr": float(np.sum(s13_resid(xp) ** 2)), "refit_ssr": float(2 * best.cost),
       "refit": dict(zip(nm + ["kdim_racemic", "kdim_enantiopure", "R0_rac", "R0_enant", "HBpin0_rac", "HBpin0_enant"],
                         np.exp(xb).tolist())),
       "published": dict(zip(nm + ["kdim_racemic", "kdim_enantiopure"], [base[n] for n in nm] + [ps[0]["kdim"], ps[1]["kdim"]]))}
fig, axs = plt.subplots(1, 2, figsize=(12, 4.2))
for j, ((s, ini), d, lab) in enumerate(zip(s13_sims(xb), ds, ["racemic (S31)", "enantiopure (S32)"])):
    m = {col: metrics(d[col], s[sp]) for col, sp in HX.items()}
    conv = (s["P"][-1] - ini["P0"]) / (ini["HBpin0"] + ini["R0"])
    s13[lab] = dict(r2={c: v["r2"] for c, v in m.items()}, conversion_of_HBpin=float(conv))
    ax = axs[j]
    for col, sp in HX.items():
        ax.plot(d["t"] / 3600, d[col], "o", ms=2, alpha=.6); ax.plot(d["t"] / 3600, s[sp], "k-", lw=1)
    ax.set_title(f"{lab}: refit, HBpin conversion {conv:.2f}"); ax.set_xlabel("t / h")
fig.tight_layout(); fig.savefig(os.path.join(HERE, "figs", "b3_s13_refit.png"), dpi=120); plt.close(fig)
out["table_S13"] = s13
json.dump(out, open(os.path.join(HERE, "out", "b3_global_fit.json"), "w"), indent=1, default=float)
print(json.dumps({k: out[k] for k in ["global_fit", "global_fit_ci95", "K_global", "chi2_per_dof", "summary"]}, indent=1, default=float))
print(json.dumps({k: v for k, v in s13.items()}, indent=1, default=float))
