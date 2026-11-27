"""E1: Pd-GPhos C-N coupling (Reichert et al., JACS 2024), mechanism M2 of SI Fig. S35, rebuilt in tonkit.

M2 (Fig. S35, SI p. S39; best of M1-M4, main-text Fig. 5): all steps forward,
    I   + 1a      -> II              k1  = 1.0e2
    II  + NaOTMS  -> III + NaBr      k2  = 1.3
    III + 2a      -> IV + TMSOH      k3  = 0.20     (tight: 0.17-0.22)
    IV            -> I + 3a          k4  = 57
    1a  + NaOTMS  -> 1a-dec          kb  = 5.7e-6   (tight: 4.5e-6-9.5e-6; no Pd involved)
    I   + 1a-dec  -> dead            kd2 = 2.1e3    (Pd death is FIRST order in Pd; 'kd2' is the authors' name)
Units are not printed; second-order constants are taken as M^-1 s^-1 and k4 as s^-1: per second gives an initial
rate within 2x of the measured one and a stall at half loading; per minute is 30x too slow. The printed constants
do NOT reproduce the published traces quantitatively (e3_judge_fig2a.py: 1.5-2x too fast, stall at 56 % instead
of 37 % at 0.45 mol %), so this case is used for its structure (external clock), not for its numbers.
Standard conditions (SI General Procedure A): 1a 0.35 M, 2a 0.42 M (1.2 equiv), NaOTMS 0.37 M (1.05 equiv),
P1 0.9 mol % ([Pd] 3.2 mM), THF, 50 C, 3 h. Catalyst started as I (precatalyst activation not modelled).

Classification: 1a-dec is made by the base independently of Pd, so the Pd hazard grows with real time
(an external clock, T2). Prediction: a pendant reservoir of depth D on the resting state LOWERS TON as
D^-1/2 (poison-clock closed form ton_poison, linear poison growth), and the loading slope is 0 (first order).
"""
import json, os
import numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from tonkit import Network
from tonkit.ode import simulate
from tonkit.closed_forms import ton_poison

HERE = os.path.dirname(os.path.abspath(__file__))
M2 = dict(k1=1.0e2, k2=1.3, k3=0.20, k4=57.0, kb=5.7e-6, kd2=2.1e3)
STD = dict(A=0.35, B=0.37, N=0.42, Pd=0.0032)


def build(k=M2, Pd=0.0032, A=0.35, B=0.37, N=0.42, KR=0.0, kex=1e3, fixed=False, time_unit=1.0):
    """time_unit = 60 treats the printed constants as per minute."""
    s = 1.0 / time_unit
    net = Network("reichert_M2")
    for sp, c in [("I", Pd), ("II", 0.0), ("III", 0.0), ("IV", 0.0), ("R", 0.0)]:
        net.add_species(sp, catalyst=True, conc0=c)
    net.add_species("Dead", dead=True)
    for sp, c in [("A", A), ("B", B), ("N", N), ("P", 0.0), ("NaBr", 0.0), ("TMSOH", 0.0), ("Adec", 0.0)]:
        net.add_species(sp, conc0=c, fixed=fixed and sp in ("A", "B", "N"))
    net.add_reaction("I + A -> II", k=k["k1"] * s, id="ox")
    net.add_reaction("II + B -> III + NaBr", k=k["k2"] * s, id="base")
    net.add_reaction("III + N -> IV + TMSOH", k=k["k3"] * s, id="amine")
    net.add_reaction("IV -> I + P", k=k["k4"] * s, id="re")
    net.add_reaction("A + B -> Adec", k=k["kb"] * s, id="bdec")
    net.add_reaction("I + Adec -> Dead", k=k["kd2"] * s, id="deact")
    if KR > 0:   # hypothetical pendant reservoir on the resting state III (fast exchange)
        net.add_reaction("III -> R", k=kex * KR * s, id="res_on")
        net.add_reaction("R -> III", k=kex * s, id="res_off")
    return net


def run(net, t_end, n=400):
    tt = np.linspace(0, t_end, n)
    r, _ = simulate(net, t_end * 1.0000001, t_eval=tt, rtol=1e-9, scale="auto")
    return {nm: r.y[i] for i, nm in enumerate(r.names)} | {"t": tt}


out = {}
# ---- (1) units and the reported loading behaviour
for unit, lab in [(1.0, "per s"), (60.0, "per min")]:
    rows = {}
    for mol in (0.9, 0.45):
        Pd = STD["A"] * mol / 100
        s = run(build(Pd=Pd, time_unit=unit), 3 * 3600)
        conv = s["P"] / STD["A"]
        live = (s["I"] + s["II"] + s["III"] + s["IV"]) / Pd
        i15 = np.argmin(abs(s["t"] - 1.5 * 3600)); i2 = np.argmin(abs(s["t"] - 2 * 3600))
        rows[f"{mol} mol%"] = dict(conv_1h=float(conv[np.argmin(abs(s['t'] - 3600))]), conv_1p5h=float(conv[i15]), conv_2h=float(conv[i2]),
                                   conv_3h=float(conv[-1]), live_3h=float(live[-1]), TON_3h=float(s["P"][-1] / Pd),
                                   resting=dict(I=float(s["I"][50] / Pd), II=float(s["II"][50] / Pd), III=float(s["III"][50] / Pd), IV=float(s["IV"][50] / Pd)))
    out[f"units {lab}"] = rows
    print(lab, json.dumps(rows, indent=0, default=float)[:900])

# ---- (2) reservoir on the resting state (per-s reading), fixed substrates so only the poison clock acts
# P6 fix (2026-10-15): D is the true depth 1 + K_R theta_III (theta_III = share of the on-cycle pool in III at fixed
# substrates); before, K_R = D - 1 was used, so the old column "D" was K_R + 1 (true depth 1 + 0.85 (D - 1)).
_s = run(build(Pd=STD["Pd"], fixed=True), 200.0, n=200)
_pool = _s["I"][-1] + _s["II"][-1] + _s["III"][-1] + _s["IV"][-1]
THETA_III = float(_s["III"][-1] / _pool)
out["theta_III"] = THETA_III
print("theta_III =", THETA_III)
rows = []
Pd = STD["Pd"]
for D in (1, 2, 5, 10, 30, 100):
    net = build(Pd=Pd, KR=(D - 1.0) / THETA_III, fixed=True)
    s = run(net, 2e6, n=2000)
    rows.append(dict(D=D, TON=float(s["P"][-1] / Pd), live_end=float((s["I"] + s["II"] + s["III"] + s["IV"] + s["R"])[-1] / Pd)))
T0 = rows[0]["TON"]
for r in rows:
    r["TON_ratio"] = r["TON"] / T0
    r["closed_form_D^-1/2"] = r["D"] ** -0.5
out["reservoir_fixed_substrates"] = rows
# same at a trace loading where Pd death does not consume a significant part of the 1a-dec (poison not titrated)
rows_t = []
for D in (1, 2, 5, 10, 30, 100):
    s = run(build(Pd=3.2e-7, KR=(D - 1.0) / THETA_III, fixed=True), 2e6, n=2000)
    rows_t.append(dict(D=D, TON=float(s["P"][-1] / 3.2e-7)))
for r in rows_t:
    r["TON_ratio"] = r["TON"] / rows_t[0]["TON"]; r["closed_form_D^-1/2"] = r["D"] ** -0.5
out["reservoir_fixed_substrates_trace_Pd"] = rows_t
print("trace Pd:", [(r["D"], round(r["TON_ratio"], 4), round(r["closed_form_D^-1/2"], 4)) for r in rows_t], "TON(D=1)", rows_t[0]["TON"])
# closed form check at D = 1: hazard h(t) = kd2 f_I g t, g = kb A B; TON = kP sqrt(pi/(2 kd2 f_I g))
kb, A, B = M2["kb"], STD["A"], STD["B"]
g = kb * A * B
s = run(build(Pd=Pd, fixed=True), 200.0, n=200)
fI = float(s["I"][-1] / (s["I"][-1] + s["II"][-1] + s["III"][-1] + s["IV"][-1]))
kP = float(M2["k4"] * s["IV"][-1] / (s["I"][-1] + s["II"][-1] + s["III"][-1] + s["IV"][-1]))
out["closed_form"] = dict(f_I=fI, kP=kP, g=g, TON_closed=float(ton_poison(kP, M2["kd2"] * fI, g, 1.0)), TON_engine_3p2mM=T0,
                         TON_engine_trace=rows_t[0]["TON"],
                         note="at 3.2 mM Pd each dead Pd consumes one 1a-dec, so the poison is partly titrated and TON exceeds the closed form")
print(json.dumps(rows, indent=0)); print(out["closed_form"])

# ---- (3) loading slope in the real batch (per-s reading): final TON (or capped) vs loading
rows = []
for mol in (0.1, 0.2, 0.45, 0.9, 1.8):
    Pdm = STD["A"] * mol / 100
    s = run(build(Pd=Pdm), 4e5, n=800)
    rows.append(dict(mol_pct=mol, TON=float(s["P"][-1] / Pdm), conv=float(s["P"][-1] / STD["A"]), cap=100 / mol))
out["loading_batch"] = rows
print(json.dumps(rows, indent=0))
json.dump(out, open(os.path.join(HERE, "out", "e1_reichert_m2.json"), "w"), indent=1, default=float)

fig, axs = plt.subplots(1, 2, figsize=(11, 4))
for mol in (0.9, 0.45):
    Pdm = STD["A"] * mol / 100
    s = run(build(Pd=Pdm), 3 * 3600)
    axs[0].plot(s["t"] / 3600, 100 * s["P"] / STD["A"], label=f"{mol} mol % (M2, constants per s)")
axs[0].set_xlabel("t / h"); axs[0].set_ylabel("yield of 3a / %"); axs[0].legend(); axs[0].set_title("Case E: Reichert M2 rebuilt")
Ds = np.array([r["D"] for r in out["reservoir_fixed_substrates"]])
axs[1].loglog(Ds, [r["TON_ratio"] for r in out["reservoir_fixed_substrates"]], "o", label="engine, 3.2 mM Pd (poison titrated)")
axs[1].loglog(Ds, [r["TON_ratio"] for r in out["reservoir_fixed_substrates_trace_Pd"]], "s", mfc="none", label="engine, 0.32 uM Pd")
axs[1].loglog(Ds, Ds ** -0.5, "k--", label="poison clock, TON ~ D^-1/2 (T2)")
axs[1].set_xlabel("reservoir depth D on the resting state"); axs[1].set_ylabel("TON / TON(D=1)"); axs[1].legend(); axs[1].set_title("a reservoir hurts under an external clock")
fig.tight_layout(); fig.savefig(os.path.join(HERE, "figs", "e1_reichert_m2.png"), dpi=130); plt.close(fig)
