"""B1: resolve the factor 2 in Ryan 2026 kdim (flag 3 of the P3 constants log).

Fit the raw 230 K LCuH decay (SI Table S38, three datasets) with X(t) = X0/(1 + a X0 t).
COPASI mass action for 'LCuH + LCuH -> L2Cu2H2' gives a = 2 kdim (event convention);
a rate constant defined on LCuH consumption gives a = kdim. Table S17 reports kdim = 0.125 M^-1 s^-1,
[LCuH]0 = 8.74e-3 M (dataset 1). Also fits Table S16/S35-S37 (insertion + dimerisation at 230 K) both ways.
"""
import json, os
import numpy as np
from scipy.optimize import least_squares
from cuh_model import read_multi_timecourse, read_param_table, HERE

out = {}
sets = read_multi_timecourse(38)
def fit(t, c):
    f = lambda p: p[0] / (1 + p[1] * p[0] * t) - c
    r = least_squares(f, [c[0], 0.2], x_scale=[1e-3, 0.1])
    J = r.jac; s2 = np.sum(r.fun**2) / (len(c) - 2)
    cov = np.linalg.inv(J.T @ J) * s2
    return r.x, np.sqrt(np.diag(cov)), np.sqrt(np.mean(r.fun**2))
S17 = read_param_table(17)
rows = []
for i, (t, c) in enumerate(sets, 1):
    (X0, a), (sX0, sa), rmse = fit(t, c)
    rows.append(dict(dataset=i, n=len(t), X0=X0, a=a, sd_a=sa, rmse=rmse,
                     kdim_if_event=a / 2, kdim_if_consumption=a))
# dataset 1 with X0 fixed at the published value
t, c = sets[0]
f = lambda p: S17["[LCuH]0"] / (1 + p[0] * S17["[LCuH]0"] * t) - c
r = least_squares(f, [0.2])
out["S17"] = S17
out["fits"] = rows
out["dataset1_X0_fixed_a"] = float(r.x[0])
# residual of the two readings of the published constant on dataset 1
for conv, a in [("event (a = 2k)", 2 * S17["kdim"]), ("consumption (a = k)", S17["kdim"])]:
    sim = S17["[LCuH]0"] / (1 + a * S17["[LCuH]0"] * t)
    out[f"rmse_published_{conv}"] = float(np.sqrt(np.mean((sim - c) ** 2)))
json.dump(out, open(os.path.join(HERE, "out", "b1_factor2.json"), "w"), indent=1)
for r_ in rows:
    print({k: (round(v, 5) if isinstance(v, float) else v) for k, v in r_.items()})
print("dataset 1, X0 fixed at 8.74e-3: a =", round(out["dataset1_X0_fixed_a"], 4), " -> kdim(event) =", round(out["dataset1_X0_fixed_a"] / 2, 4))
for k, v in out.items():
    if k.startswith("rmse_published"):
        print(k, f"{v:.3e}")
