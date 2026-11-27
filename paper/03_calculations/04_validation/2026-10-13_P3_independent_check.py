"""Independent re-check of the P3 headline numbers with separately written code.

No tonkit, no case modules: hand-written right-hand sides (scipy solve_ivp, Radau), constants typed from the
SI tables, raw data read straight from the docx CSV exports. Each check prints the value found here next to
the value reported by the case scripts, and whether they agree within the stated tolerance.
"""
import csv, json, os, sys
import numpy as np
from scipy.integrate import solve_ivp
from scipy.optimize import brentq, fsolve

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
DOCX = os.path.join(ROOT, "03_calculations", "00_literature_data", "ryan2026", "docx_tables")
CASES = os.path.join(ROOT, "03_calculations", "03_literature_cases")
results = []


def check(name, mine, reported, tol, rel=True):
    dev = abs(mine / reported - 1) if rel else abs(mine - reported)
    ok = dev <= tol
    results.append(dict(check=name, independent=mine, reported=reported, deviation=dev, tolerance=tol, ok=bool(ok)))
    print(f"{'OK ' if ok else 'BAD'} {name:62s} here {mine:12.6g}  reported {reported:12.6g}  dev {dev:.2e}")


def rows(n):
    with open(os.path.join(DOCX, f"table_S{n}.csv"), encoding="utf8") as f:
        r = list(csv.reader(f))
    out = []
    for x in r[1:]:
        try:
            out.append([float(v.replace("–", "-")) if v.strip() not in ("–", "") else np.nan for v in x])
        except ValueError:
            pass
    return np.array(out)


# ---------------------------------------------------------------- 1. factor 2 (S38 dataset 1): 1/[LCuH] vs t
with open(os.path.join(DOCX, "table_S38.csv"), encoding="utf8") as f:
    r = list(csv.reader(f))[2:]
t = np.array([float(x[0]) for x in r if x[0].strip()]); c = np.array([float(x[1]) for x in r if x[0].strip()])
slope = np.polyfit(t, 1 / c, 1)[0]
# unweighted 1/c regression (late, noisy points weigh more than in the authors' fit): test the factor, not the 3rd digit
check("B factor 2: slope(1/[LCuH] vs t) / kdim(S17); 2 = event, 1 = consumption", slope / 0.125, 2.0, 0.05)

# ---------------------------------------------------------------- 2. Case B DS1 with Table S7 (typed by hand)
k = dict(kins=2.04, kBHE=2.55e-3, ktm=7.83e3, k1=6.33e5, km1=3.05e2, kdim=17.5, kd1=2.78e-5, kd2=3.99e-5)
# y = [LCuH, R, A(alkyl), CP, HB, P]
def rhs_b(t, y, k=k):
    X, R, A, CP, HB, P = y
    ins = k["kins"] * X * CP; bhe = k["kBHE"] * A; tm = k["ktm"] * A * HB
    ads = k["k1"] * X * HB; des = k["km1"] * R; dim = k["kdim"] * X * X
    d1 = k["kd1"] * R; d2 = k["kd2"] * A
    return [-ins + bhe + tm - ads + des - 2 * dim,
            ads - des - d1,
            ins - bhe - tm - d2,
            -ins + bhe + d2,
            -tm - ads + des + d1,
            tm]
d = rows(25)
y0 = [0.0, 5.16e-3, 7.15e-6, 0.118, 8.68e-2, 6.26e-3]
sol = solve_ivp(rhs_b, (0, d[-1, 0]), y0, t_eval=d[:, 0], method="Radau", rtol=1e-10, atol=1e-14)
def r2(o, s):
    m = np.isfinite(o); o, s = o[m], s[m]
    return 1 - np.sum((s - o) ** 2) / np.sum((o - o.mean()) ** 2)
b2 = {(x["data_table"], x["species"]): float(x["r2"]) for x in csv.DictReader(open(os.path.join(CASES, "caseB_cuh/out/b2_reproduce.csv")))}
for col, idx, sp in [(1, 3, "cyclopentene"), (2, 5, "(cyclopentyl)Bpin"), (3, 2, "LCu(cyclopentyl)"), (4, 1, "LCu(H2Bpin)")]:
    check(f"B DS1 R^2 {sp}", r2(d[:, col], sol.y[idx]), b2[("S25", sp)], 2e-3)

# ---------------------------------------------------------------- 3. Case B TON_inf vs depth (fixed CP, HB), S7
CP0, HB0, C0 = 0.118, 8.68e-2, 5.16e-3 + 7.15e-6
def ton_inf_b(Kscale, c0=C0):
    kk = dict(k, k1=k["k1"] * Kscale)
    def f(t, y):
        X, R, A, P = y
        ins = kk["kins"] * X * CP0; bhe = kk["kBHE"] * A; tm = kk["ktm"] * A * HB0
        ads = kk["k1"] * X * HB0; des = kk["km1"] * R; dim = kk["kdim"] * X * X
        return [-ins + bhe + tm - ads + des - 2 * dim, ads - des - kk["kd1"] * R, ins - bhe - tm - kk["kd2"] * A, tm]
    y0 = [0.0, c0, 0.0, 0.0] if Kscale > 0 else [c0, 0.0, 0.0, 0.0]
    ev = lambda t, y: (y[0] + y[1] + y[2]) - 1e-9 * c0
    ev.terminal = True
    s = solve_ivp(f, (0, 1e13), y0, method="Radau", rtol=1e-9, atol=[1e-16] * 3 + [1e-14], events=ev)
    return s.y[3, -1] / c0
t0 = ton_inf_b(0.0); t1 = ton_inf_b(1.0)
b5 = {x["set"]: x for x in csv.DictReader(open(os.path.join(CASES, "caseB_cuh/out/b5b_operating_point.csv")))}
check("B S7 TON_inf, no reservoir", t0, float(b5["S7"]["TON_noRes"]), 5e-3)
check("B S7 TON_inf, published reservoir (D = 181)", t1, float(b5["S7"]["TON_operating"]), 5e-3)
# brute-force optimum over the K scale
grid = np.geomspace(0.03, 1.0, 25)
tons = [ton_inf_b(g) for g in grid]
i = int(np.argmax(tons))
# refine with a parabola in log K
lg = np.log(grid[max(i - 1, 0):i + 2]); tt = np.array(tons[max(i - 1, 0):i + 2])
a, b_, c_ = np.polyfit(lg, tt, 2); lopt = -b_ / (2 * a); Topt = ton_inf_b(np.exp(lopt))
K = k["k1"] / k["km1"]; fX = 1 / (1 + k["kins"] * CP0 / (k["ktm"] * HB0 + k["kBHE"]))
Dopt = 1 + K * np.exp(lopt) * HB0 * fX
check("B S7 optimum depth D*", Dopt, float(b5["S7"]["D_star"]), 0.03)
check("B S7 gain at D* (max gain)", Topt / t0, float(b5["S7"]["gain_max"]), 5e-3)
# crossover loading where the published reservoir stops helping
g = lambda lc: np.log(ton_inf_b(1.0, np.exp(lc)) / ton_inf_b(0.0, np.exp(lc)))
cx = np.exp(brentq(g, np.log(3e-4), np.log(2e-2), xtol=1e-4))
b5f = {x["set"]: x for x in csv.DictReader(open(os.path.join(CASES, "caseB_cuh/out/b5f_crossover_death_timing.csv")))}
check("B S7 crossover loading (mM)", 1e3 * cx, float(b5f["S7"]["c_cross_mM"]), 0.01)

# ---------------------------------------------------------------- 4. Case C: k2/k-2 swap and the no-go
def hall(k2, km2, k5=1e-4, k4=1.0, km4=0.1, k3=1.0, km3=0.168, Ru=0.002, KOH=0.02, AP=0.4, tpre=600.0, T=2e5, adduct=True):
    # y = [C1, C2, C3, C4, C5, KOH, IPA, Ac, AP, PE]
    def f(t, y, ap):
        C1, C2, C3, C4, C5, OH, IPA, Ac, A, PE = y
        a1 = 1000 * C1 * OH; r2 = k2 * C2 * IPA - km2 * C3 * Ac; r3 = k3 * C3 * A - km3 * C2 * PE
        r4 = (k4 * C2 * OH - km4 * C4) if adduct else 0.0; d5 = k5 * C3
        return [-a1, a1 - r2 + r3 - r4, r2 - r3 - d5, r4, d5, -a1 - r4, -r2, r2, -r3, r3]
    y = [Ru, 0, 0, 0, 0, KOH, 12.64, 0, 0, 0]
    s1 = solve_ivp(f, (0, tpre), y, args=(0,), method="Radau", rtol=1e-10, atol=1e-15)
    y = s1.y[:, -1].copy(); y[8] = AP
    s2 = solve_ivp(f, (0, T), y, args=(1,), method="Radau", rtol=1e-10, atol=1e-15, dense_output=True)
    return s2
s = hall(1.0, 0.032); check("C printed k2,k-2: final conversion (rebuild said 0.9998)", s.y[9, -1] / 0.4, 0.99982, 1e-3)
s = hall(0.032, 1.0); check("C swapped k2,k-2: final conversion (Fig. 11b ~0.86-0.87)", s.y[9, -1] / 0.4, 0.8699, 2e-3)
y60 = s.sol(60.0); check("C swapped: [2] 1 min after AP, mM (Fig. 11a 0.85)", 1e3 * y60[1], 0.8566, 5e-3)
check("C swapped: [3] 1 min after AP, mM (Fig. 11a 0.88)", 1e3 * y60[2], 0.8699, 5e-3)
yy = s.sol(9000.0); check("C swapped: [5] 150 min after AP, mM (Fig. 11a 0.80)", 1e3 * yy[4], 0.7825, 5e-3)
# no-go at a catalyst-limited loading: 40 equiv-type excess vs no adduct, Ru 20 uM
sa = hall(0.032, 1.0, Ru=2e-5, KOH=2e-5 + 0.078, T=3e7, adduct=True)
sb = hall(0.032, 1.0, Ru=2e-5, KOH=2e-5 + 0.078, T=3e7, adduct=False)
check("C no-go: TON with adduct / without (Ru 20 uM, 78 mM KOH)", sa.y[9, -1] / sb.y[9, -1], 1.0, 1e-3)

# ---------------------------------------------------------------- 5. Case F inversion (different solver)
f1 = json.load(open(os.path.join(CASES, "caseF_metathesis/out/f1_loading.json")))
T1 = -1e6 * np.log(1 - 27.8e3 / 1e6); T50 = -2e4 * np.log(1 - 6.5e3 / 2e4)
def eqs(p):
    lt, lc = p; tau, cs = np.exp(lt), np.exp(lc)
    u1, u50 = 0.2e-6 / cs, 10e-6 / cs
    return [tau * np.log1p(u1) / u1 - T1, tau * np.log1p(u50) / u50 - T50]
lt, lc = fsolve(eqs, [np.log(3e4), np.log(1e-6)], xtol=1e-12)
check("F tau1 = kP/kd1", np.exp(lt), f1["fit"]["tau1"], 1e-4)
check("F c* (M)", np.exp(lc), f1["fit"]["c_star_M"], 1e-4)

# ---------------------------------------------------------------- 6. Case A 16.4 %
rho = 4.1e3 * 1e-7 / (2.7e-4 + 0.73e-3)
check("A integrated bimolecular share, 100 nM, 1 mM H2O2 (Ma: 16.4 %)", 1 - np.log1p(rho) / rho, 0.164, 0.02, rel=False)

out = os.path.join(os.path.dirname(__file__), "2026-10-13_P3_independent_check.json")
json.dump(results, open(out, "w"), indent=1)
print(f"\n{sum(r['ok'] for r in results)}/{len(results)} checks agree")
