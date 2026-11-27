"""E3: judge the Reichert M2 / M9 rebuilds against the published time courses (Fig. 2A, digitised in e2).

Own scipy right-hand sides (no tonkit), constants from SI p. S39, read per second (e1 showed per minute fails).
M2: I + 1a -> II (k1); II + NaOTMS -> III (k2); III + 2a -> IV (k3); IV -> I + 3a (k4);
    1a + NaOTMS -> 1a-dec (kb); I + 1a-dec -> dead (kd2).
M9: M2 constants refitted by the authors plus II + 2a <-> V (forward 1e3, K_A = 0.14 M^-1: 'uppercase K is an
    equilibrium constant with a forward rate of 1.0E+03'), V off-cycle (step B' reversible, C' absent).
Conditions (SI General Procedure A / Fig. 2): 1a 0.35 M, NaOTMS 0.37 M, 2a 0.42 M, Pd 0.9 or 0.45 mol % of 1a.
Writes out/e3_judge.json and figs/e3_judge.png.
"""
import csv, json, os
import numpy as np
from scipy.integrate import solve_ivp
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
HERE = os.path.dirname(os.path.abspath(__file__))
M2 = dict(k1=1.0e2, k2=1.3, k3=0.20, k4=57.0, kb=5.7e-6, kd2=2.1e3, KA=0.0)
M9 = dict(k1=3.5e1, k2=8.9, k3=0.18, k4=3.2e2, kb=6.6e-6, kd2=3.9e2, KA=0.14)
A0, B0, N0 = 0.35, 0.37, 0.42
data = {}
for r in csv.DictReader(open(os.path.join(HERE, "digitised", "fig2a.csv"))):
    data.setdefault(r["series"], []).append((float(r["t_min"]), float(r["P_M"])))
data = {k: np.array(v) for k, v in data.items()}


def run(k, mol, t_s, KR=0.0, kex=1e3):
    Pd = A0 * mol / 100
    def f(t, y):
        I, II, III, IV, V, R, A, B, N, P, Ad, dead = y
        r1 = k["k1"] * I * A; r2 = k["k2"] * II * B; r3 = k["k3"] * III * N; r4 = k["k4"] * IV
        rV = 1e3 * II * N - (1e3 / k["KA"]) * V if k["KA"] > 0 else 0.0
        rR = kex * (KR * III - R)                      # hypothetical pendant reservoir on the resting state III
        rb = k["kb"] * A * B; rd = k["kd2"] * I * Ad
        return [-r1 + r4 - rd, r1 - r2 - rV, r2 - r3 - rR, r3 - r4, rV, rR, -r1 - rb, -r2 - rb, -r3 - rV, r4, rb - rd, rd]
    y0 = [Pd, 0, 0, 0, 0, 0, A0, B0, N0, 0, 0, 0]
    s = solve_ivp(f, (0, t_s[-1]), y0, t_eval=t_s, method="LSODA", rtol=1e-9, atol=1e-14)
    return s.y


out = {}
fig, ax = plt.subplots(figsize=(6.5, 4.3))
for name, k, ls in [("M2", M2, "-"), ("M9", M9, "--")]:
    out[name] = {}
    for lab, mol, col in [("0.9 mol%", 0.9, "C0"), ("0.45 mol%", 0.45, "0.5")]:
        d = data[lab]; y = run(k, mol, d[:, 0] * 60)
        res = y[9] - d[:, 1]
        pick = {t: float(y[9][np.argmin(abs(d[:, 0] - t))]) for t in (30, 60, 120, 179)}
        out[name][lab] = dict(rmse_M=float(np.sqrt(np.mean(res ** 2))), max_abs_M=float(np.max(abs(res))),
                              model_at=pick, data_at={t: float(d[np.argmin(abs(d[:, 0] - t)), 1]) for t in (30, 60, 120, 179)},
                              final_yield_model=float(y[9][-1] / A0), final_yield_data=float(d[-1, 1] / A0))
        ax.plot(d[:, 0], d[:, 1], ".", color=col, ms=2)
        ax.plot(d[:, 0], y[9], ls, color=col, lw=1.2, label=f"{name} {lab}")
        print(f"{name} {lab}: RMSE {out[name][lab]['rmse_M']:.4f} M, final yield model {out[name][lab]['final_yield_model']:.2f} vs data {out[name][lab]['final_yield_data']:.2f};",
              "model", {t: round(v, 3) for t, v in pick.items()}, "data", {t: round(v, 3) for t, v in out[name][lab]["data_at"].items()})
ax.set_xlabel("t / min"); ax.set_ylabel("[3a] / M"); ax.legend(fontsize=7)
ax.set_title("Reichert Fig. 2A (dots) vs published M2 / M9 constants")
fig.tight_layout(); fig.savefig(os.path.join(HERE, "figs", "e3_judge.png"), dpi=130); plt.close(fig)
json.dump(out, open(os.path.join(HERE, "out", "e3_judge.json"), "w"), indent=1)
