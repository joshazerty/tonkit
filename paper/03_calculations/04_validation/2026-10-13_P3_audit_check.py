"""P3 audit (second session, 2026-10-13): separately written checks of the claims NOT covered by
2026-10-13_P3_independent_check.py, plus the corrections the audit found. Own right-hand sides (scipy), constants
re-read from the docx CSVs or typed from the papers; case outputs are read only to compare.

  1. Case B factor 2 on all three 230 K datasets (S38), not only dataset 1.
  2. Case B Table S13: printed constants with kdiss2 on LCuH (Fig. S68 drawing) vs on the alkyl (all other figures).
  3. Case B reservoir numbers for S10 and the global refit (the range ends), and the DS1 batch counterfactuals.
  4. Case B operating depth / optimum: per-set ratio (the first write-up said 3-7x).
  5. Case C: equilibrium conversion in closed form from the printed and the swapped k2/k-2.
  6. Case C: own Hall right-hand side at the c1 refit constants vs the c1 predictions.
  7. Case E: initial rate of the printed M2 constants (per s) vs the measured initial rate (Reichert Fig. 2B).
Writes 2026-10-13_P3_audit_check.json.
"""
import csv, json, os, re
import numpy as np
from scipy.integrate import solve_ivp
from scipy.optimize import brentq, minimize_scalar

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
DOCX = os.path.join(ROOT, "03_calculations", "00_literature_data", "ryan2026", "docx_tables")
CASES = os.path.join(ROOT, "03_calculations", "03_literature_cases")
res = []


def check(name, mine, ref, tol, rel=True, note=""):
    dev = abs(mine / ref - 1) if rel else abs(mine - ref)
    ok = bool(dev <= tol)
    res.append(dict(check=name, audit=float(mine), reference=float(ref), deviation=float(dev), tolerance=tol, ok=ok, note=note))
    print(f"{'OK ' if ok else 'BAD'} {name:66s} audit {mine:11.5g}  ref {ref:11.5g}  dev {dev:.1e}  {note}")


def table(n):
    out = {}
    for r in list(csv.reader(open(os.path.join(DOCX, f"table_S{n}.csv"), encoding="utf8")))[1:]:
        v = r[1].replace("–", "-").replace("×", "x")
        m = re.match(r"\s*(-?[0-9.]+)\s*x\s*10\s*(-?\d+)", v)
        try:
            out[r[0].replace("–", "-").strip()] = float(m.group(1)) * 10 ** int(m.group(2)) if m else float(re.match(r"\s*(-?[0-9.]+)", v).group(1))
        except AttributeError:
            pass
    return out


def tc(n):
    r = list(csv.reader(open(os.path.join(DOCX, f"table_S{n}.csv"), encoding="utf8")))
    a = []
    for x in r[1:]:
        try:
            a.append([float(v.replace("–", "-")) if v.strip() not in ("–", "") else np.nan for v in x])
        except ValueError:
            pass
    return np.array(a)


def r2(o, s):
    m = np.isfinite(o); o, s = o[m], s[m]
    return 1 - np.sum((s - o) ** 2) / np.sum((o - o.mean()) ** 2)


# ------------------------------------------------------------------ 1. factor 2, all S38 datasets
rows = list(csv.reader(open(os.path.join(DOCX, "table_S38.csv"), encoding="utf8")))
for j in range(3):
    t, c = [], []
    for r in rows[2:]:
        try:
            t.append(float(r[2 * j])); c.append(float(r[2 * j + 1]))
        except (ValueError, IndexError):
            pass
    slope = np.polyfit(np.array(t), 1 / np.array(c), 1)[0]
    check(f"B factor 2, S38 dataset {j + 1}: slope(1/[LCuH]) / kdim(S17)", slope / 0.125, 2.0, 0.05)

# ------------------------------------------------------------------ 2. Table S13 printed constants, both readings
k13 = dict(kins=0.524, kBHE=5.0e-3, ktm=32.9, k1=6.15e5, km1=4.42e2, kd1=4.11e-5, kd2=8.77e-4)
runs = {"racemic": (31, 16.7, dict(R=7.81e-3, A=8.86e-2, H=4.82e-2, P=6.80e-3)),
        "enantiopure": (32, 22.2, dict(R=7.53e-3, A=8.42e-2, H=5.00e-2, P=9.01e-3))}
b2 = {(x["case"], x["species"]): float(x["r2"]) for x in csv.DictReader(open(os.path.join(CASES, "caseB_cuh/out/b2_reproduce.csv")))}
s13 = {}
for lab, (n, kdim, y0d) in runs.items():
    a = tc(n); t = a[:, 0]
    for where in ("LCuH", "alkyl"):
        def f(_, y, where=where, kdim=kdim):
            X, R, L, A, H, P = y
            ins = k13["kins"] * X * A; bhe = k13["kBHE"] * L; tm = k13["ktm"] * L * H
            ads = k13["k1"] * X * H; des = k13["km1"] * R; dim = kdim * X * X; d1 = k13["kd1"] * R
            dX = k13["kd2"] * X if where == "LCuH" else 0.0; dL = k13["kd2"] * L if where == "alkyl" else 0.0
            return [-ins + bhe + tm - ads + des - 2 * dim - dX, ads - des - d1, ins - bhe - tm - dL, -ins + bhe + dL, -tm - ads + des + d1, tm]
        y = solve_ivp(f, (0, t[-1]), [0, y0d["R"], 0, y0d["A"], y0d["H"], y0d["P"]], t_eval=t, method="LSODA", rtol=1e-10, atol=1e-14).y
        s13[f"{lab}, kdiss2 on {where}"] = dict(r2_alkene=r2(a[:, 1], y[3]), r2_product=r2(a[:, 2], y[5]), r2_adduct=r2(a[:, 3], y[1]),
                                                HBpin_conversion=1 - y[4, -1] / y0d["H"])
    check(f"B S13 {lab}, kdiss2 on LCuH: R^2 alkene vs b2", s13[f"{lab}, kdiss2 on LCuH"]["r2_alkene"],
          b2[(f"hexene {lab}", "trans-3-hexene")], 1e-3)
print("S13 printed constants, both readings:", json.dumps({k: {a: round(b, 4) for a, b in v.items()} for k, v in s13.items()}, indent=0))

# ------------------------------------------------------------------ 3. reservoir numbers at the range ends + batch
t7, t10 = table(7), table(10)
kset = lambda t: dict(kins=t["kins"], kBHE=t.get("kBHE", 0), ktm=t["ktm"], k1=t["k1"], km1=t["k-1"], kdim=t["kdim"], kd1=t["kdiss1"], kd2=t.get("kdiss2", 0))
g = json.load(open(os.path.join(CASES, "caseB_cuh/out/b3_global_fit.json")))["global_fit"]
G = dict(kins=g["kins"], kBHE=g["kBHE"], ktm=g["ktm"], k1=g["k1"], km1=g["km1"], kdim=g["kdim"], kd1=g["kdiss1"], kd2=g["kdiss2"])
CP0, HB0, C0 = t7["[cyclopentene]0"], t7["[HBpin]0"], t7["[LCuH2Bpin]0"] + t7["[LCu(cyclopentyl)]0"]


def ton_inf(k, Ks=1.0, c0=C0):
    k1 = k["k1"] * Ks
    def f(t, y):
        X, R, A, P = y
        ins = k["kins"] * X * CP0; bhe = k["kBHE"] * A; tm = k["ktm"] * A * HB0; ads = k1 * X * HB0; des = k["km1"] * R
        return [-ins + bhe + tm - ads + des - 2 * k["kdim"] * X * X, ads - des - k["kd1"] * R, ins - bhe - tm - k["kd2"] * A, tm]
    ev = lambda t, y: y[0] + y[1] + y[2] - 1e-10 * c0
    ev.terminal = True
    s = solve_ivp(f, (0, 1e14), [0, c0, 0, 0] if Ks > 0 else [c0, 0, 0, 0], method="LSODA", rtol=1e-10, atol=[1e-18] * 3 + [1e-14], events=ev)
    return s.y[3, -1] / c0


b5 = {x["set"]: x for x in csv.DictReader(open(os.path.join(CASES, "caseB_cuh/out/b5b_operating_point.csv")))}
b5f = {x["set"]: x for x in csv.DictReader(open(os.path.join(CASES, "caseB_cuh/out/b5f_crossover_death_timing.csv")))}
for lab, k in (("S10", kset(t10)), ("global refit", G)):
    t0, top = ton_inf(k, 0.0), ton_inf(k, 1.0)
    r = minimize_scalar(lambda x: -ton_inf(k, np.exp(x)), bounds=(np.log(1e-3), np.log(3.0)), method="bounded", options=dict(xatol=1e-4))
    fX = 1 / (1 + k["kins"] * CP0 / (k["ktm"] * HB0 + k["kBHE"])); K = k["k1"] / k["km1"]
    cx = np.exp(brentq(lambda lc: np.log(ton_inf(k, 1.0, np.exp(lc)) / ton_inf(k, 0.0, np.exp(lc))), np.log(1e-4), np.log(5e-2), xtol=1e-5))
    check(f"B {lab}: TON_inf without reservoir", t0, float(b5[lab]["TON_noRes"]), 5e-3)
    check(f"B {lab}: TON_inf at the operating depth", top, float(b5[lab]["TON_operating"]), 5e-3)
    check(f"B {lab}: optimum depth D*", 1 + K * np.exp(r.x) * HB0 * fX, float(b5[lab]["D_star"]), 0.03)
    check(f"B {lab}: maximum gain", -r.fun / t0, float(b5[lab]["gain_max"]), 5e-3)
    check(f"B {lab}: crossover loading (mM)", 1e3 * cx, float(b5f[lab]["c_cross_mM"]), 0.01)


def batch(k, Ks):
    k1 = k["k1"] * Ks
    def f(t, y):
        X, R, A, CP, HB, P = y
        ins = k["kins"] * X * CP; bhe = k["kBHE"] * A; tm = k["ktm"] * A * HB; ads = k1 * X * HB; des = k["km1"] * R
        return [-ins + bhe + tm - ads + des - 2 * k["kdim"] * X * X, ads - des - k["kd1"] * R, ins - bhe - tm - k["kd2"] * A,
                -ins + bhe + k["kd2"] * A, -tm - ads + des + k["kd1"] * R, tm]
    R0, A0, P0 = t7["[LCuH2Bpin]0"], t7["[LCu(cyclopentyl)]0"], t7["[(cyclopentyl)Bpin]0"]
    y0 = [0, R0, A0, CP0, HB0, P0] if Ks > 0 else [R0, 0, A0, CP0, HB0 + R0, P0]
    tt = np.linspace(0, 36000, 3601)
    s = solve_ivp(f, (0, 36000), y0, t_eval=tt, method="LSODA", rtol=1e-10, atol=1e-15)
    conv = (s.y[5] - P0) / (HB0 + R0)
    i90 = int(np.argmax(conv >= 0.9)) if conv[-1] >= 0.9 else None
    return conv[-1], (tt[i90] / 3600 if i90 is not None else np.nan)


b5d = {(x["set"], x["case"]): x for x in csv.DictReader(open(os.path.join(CASES, "caseB_cuh/out/b5d_counterfactual_batch.csv")))}
for lab, k in (("S7", kset(t7)), ("S10", kset(t10))):
    c, _ = batch(k, 0.0); check(f"B {lab} batch: conversion at 10 h without the adduct", c, float(b5d[(lab, "no reservoir (k1 = 0)")]["conv10h"]), 5e-3)
    # b5 samples every 100 s (0.028 h), so t90 is compared to within that grid step
    _, t90 = batch(k, 0.1); check(f"B {lab} batch: t90 with K x 0.1 (h)", t90, float(b5d[(lab, "K x 0.1")]["t90_h"]), 0.03, rel=False)
    _, t90p = batch(k, 1.0); check(f"B {lab} batch: t90 published (h)", t90p, float(b5d[(lab, "published")]["t90_h"]), 0.03, rel=False)

# ------------------------------------------------------------------ 4. depth ratio per set
ratios = {s: float(r["D_operating"]) / float(r["D_star"]) for s, r in b5.items()}
print("B operating depth / optimum per set:", {s: round(v, 2) for s, v in ratios.items()})
check("B min D_op/D* over the 7 sets (first write-up: '3-7x')", min(ratios.values()), 2.89, 0.01)
check("B max D_op/D* over the 7 sets", max(ratios.values()), 5.88, 0.01)

# ------------------------------------------------------------------ 5. Case C equilibrium in closed form
def eq_conv(k2, km2, k3=1.0, km3=0.168, IPA=12.64, AP=0.4):
    K = (k2 / km2) * (k3 / km3)                       # IPA + AP = Ac + PE
    f = lambda x: x * x - K * (IPA - x) * (AP - x)
    return brentq(f, 0, AP * (1 - 1e-12)) / AP
c1 = json.load(open(os.path.join(CASES, "caseC_ath/out/c1_reproduce.json")))
check("C equilibrium conversion, printed k2 = 1, k-2 = 0.032 (closed form)", eq_conv(1.0, 0.032), c1["a_printed_constants"]["conversion at 2e5 s"], 2e-4)
check("C equilibrium conversion, swapped (closed form; paper 86-87 %)", eq_conv(0.032, 1.0), c1["a_rebuild"]["conversion at 2e5 s (equilibrium/dead)"], 2e-3)
check("C initial [2]:[3] ratio, swapped: (k3 AP)/(k2 IPA) (paper: 1:1)", (1.0 * 0.4) / (0.032 * 12.64), 1.0, 0.02)

# ------------------------------------------------------------------ 6. Case C own RHS at the c1 refit
b = c1["best_fit"]; kk = b["k"]; n = b["n_KOH"]
def hall(equiv, t_eval, Ru=2e-3, tpre=1020.0):
    ex = Ru * (equiv - 1)
    exn = ex ** n if ex > 0 else 0.0
    def f(t, y, on):
        C1, C2, C3, C4, C5, IPA, Ac, AP, PE = y
        act = kk["k1"] * C1 * (ex + Ru); r2_ = kk["k2"] * C2 * IPA - kk["km2"] * C3 * Ac
        r3 = (kk["k3"] * C3 * AP - kk["km3"] * C2 * PE) if on else 0.0
        r4 = kk["k4"] * exn * C2 - kk["km4"] * C4; d5 = kk["k5"] * C3
        return [-act, act - r2_ + r3 - r4, r2_ - r3 - d5, r4, d5, -r2_, r2_, -r3, r3]
    s = solve_ivp(f, (0, tpre), [Ru, 0, 0, 0, 0, 12.64, 0, 0, 0], args=(False,), method="LSODA", rtol=1e-9, atol=1e-14)
    y = s.y[:, -1].copy(); y[7] = 0.4
    return solve_ivp(f, (0, t_eval[-1]), y, args=(True,), t_eval=t_eval, method="LSODA", rtol=1e-9, atol=1e-14).y
pred = [f for f in c1["b_fits"] if f["label"].startswith("refit K4, n, k5, k3")][0]
for e in ("1", "40"):
    y = hall(float(e), np.array([8, 20, 40, 120, 123]) * 60.0)
    check(f"C own RHS, {e} equiv: conversion at 120 min (c1 refit)", 100 * y[8][3] / 0.4, pred["pred_conv"][e]["120"], 3e-3)
    check(f"C own RHS, {e} equiv: [3] at 8 min (c1 refit)", 1e3 * y[2][0], pred["pred_hydride"][e]["8"], 3e-3)

# ------------------------------------------------------------------ 7. Case E initial rate
k = dict(k1=1.0e2, k2=1.3, k3=0.20, k4=57.0)
Pd, A0, B0, N0 = 0.35 * 0.009, 0.35, 0.37, 0.42
# pseudo-steady cycle at t -> 0 (no poison yet): fractions from the forward cycle I -> II -> III -> IV -> I
w = np.array([1 / (k["k1"] * A0), 1 / (k["k2"] * B0), 1 / (k["k3"] * N0), 1 / k["k4"]])
rate = Pd / w.sum() * 60 * 1e3                        # mM/min
# measured: ~7.5 mM/min at 0.43 M 2a (Fig. 2B), ~6 mM/min mean over the first 10 min of Fig. 2A
check("E per-s reading within 2x of the measured initial rate (ratio printed)", rate / 7.5, 1.0, 1.0,
      note=f"M2 per s {rate:.1f} mM/min = {rate / 7.5:.1f}x measured; per min {rate / 60:.2f} mM/min = {7.5 / (rate / 60):.0f}x too slow")

json.dump(dict(checks=res, s13_printed_both_readings=s13, depth_ratio_per_set=ratios), open(os.path.join(os.path.dirname(__file__), "2026-10-13_P3_audit_check.json"), "w"), indent=1, default=float)
print(f"\n{sum(r['ok'] for r in res)}/{len(res)} audit checks agree")
