"""S3 - horizon sweeps: optimal depth, exchange speed and start state, reservoir vs dilution vs slow addition.

All with the pool model of T4 through the full engine (X -> X + P at kP = 1/s, reservoir X <-> R,
2X -> D2 with kd2 in the consumption convention, optional X -> D with kd1), T = 1e4 s.
  a  beta scan   beta = kd2 c0 T from 0.1 to 1e8 (c0 = 1e-3): ODE-optimal depth vs 0.505 sqrt(beta), efficiency vs
                 the dosing bound (fast reservoir: g* = 0.805)
  b  gamma scan  gamma = kd1 T in 0..100 at beta = 1e4: optimum for mixed-order death, efficiency vs the bound
  c  exchange    k_off T from 0.01 to 1e4, start pre-equilibrated / all active / all dormant: best TON over K_R
                 and its efficiency; k_on = 0 (slow release) against the Bessel closed form
  d  Pareto      metal needed to reach TON(T)/(kP T) = theta, for batch, fast reservoir, slow release, constant feed
                 (reproduces the T5 table through the engine)
Output: outputs/s3_*.csv, outputs/s3_horizon.txt
"""
import sys
from scipy.optimize import minimize_scalar, brentq
from sweeplib import *

KP, C0, T = 1.0, 1e-3, 1e4
KOFF_FAST = 1e4


def pool_ton(D, kd1, kd2, c0=C0, T=T, koff=KOFF_FAST, start="eq", kon=None):
    K = D - 1.0
    ko = min(koff, KON_MAX / max(K, 1.0))
    net = nw.pool(kP=KP, c0=c0, K_R=K, koff=ko, kd1=kd1, kd2=kd2, start=start)
    return ton_T_r(net, T)


def argmax_depth(fun, hi):
    r = minimize_scalar(lambda lD: -fun(np.exp(lD)), bounds=(0.0, np.log(hi)), method="bounded", options={"xatol": 1e-4})
    # include the D = 1 endpoint explicitly (bounded search can miss a boundary optimum)
    f1 = fun(1.0)
    return (1.0, f1) if f1 >= -r.fun else (float(np.exp(r.x)), float(-r.fun))


# ----------------------------------------------------------------------------- a
def job_a(beta):
    kd2 = beta / (C0 * T)
    Dc = cf.D_opt_second_order(kd2, C0, T)
    D, ton = argmax_depth(lambda D: pool_ton(D, 0.0, kd2), 30.0 * max(1.0, np.sqrt(beta)))
    bound = cf.dosing_bound_P(KP, 0.0, kd2, C0, T) / C0
    return dict(beta=beta, D_ode=D, D_closed=Dc, TON_ode=ton, TON_closed=cf.ton_T_mixed(KP, 0.0, kd2, C0, T, D=max(Dc, 1.0)),
                TON_batch=pool_ton(1.0, 0.0, kd2), bound=bound, eff=ton / bound)


# ----------------------------------------------------------------------------- b
def job_b(gamma):
    beta = 1e4
    kd2, kd1 = beta / (C0 * T), gamma / T
    rc = minimize_scalar(lambda lD: -cf.ton_T_mixed(KP, kd1, kd2, C0, T, D=np.exp(lD)), bounds=(0, np.log(1e4)), method="bounded", options={"xatol": 1e-8})
    D, ton = argmax_depth(lambda D: pool_ton(D, kd1, kd2), 1e4)
    bound = cf.dosing_bound_P(KP, kd1, kd2, C0, T) / C0
    return dict(gamma=gamma, D_ode=D, D_closed=float(np.exp(rc.x)), TON_ode=ton, TON_closed=-rc.fun, TON_batch=pool_ton(1.0, kd1, kd2), bound=bound, eff=ton / bound)


# ----------------------------------------------------------------------------- c
def job_c(job):
    beta, start, koffT = job
    kd2 = beta / (C0 * T)
    koff = koffT / T
    bound = cf.dosing_bound_P(KP, 0.0, kd2, C0, T) / C0

    def f(D):
        K = D - 1.0
        net = nw.pool(kP=KP, c0=C0, K_R=K, koff=koff, kd2=kd2, start=start)
        return ton_T_r(net, T)
    D, ton = argmax_depth(f, 30.0 * np.sqrt(beta))
    return dict(beta=beta, start=start, koffT=koffT, D_best=D, TON_best=ton, eff=ton / bound)


def job_c_release(job):
    beta, koffT = job
    kd2 = beta / (C0 * T)
    koff = koffT / T
    net = nw.pool(kP=KP, c0=C0, K_R=0.0, koff=koff, kd2=kd2, start="R")
    net.add_reaction("R -> X", k=koff, id="release")
    bound = cf.dosing_bound_P(KP, 0.0, kd2, C0, T) / C0
    ton = ton_T_r(net, T)
    cfv = cf.slow_release_P(KP, kd2, C0, koff, T) / C0
    return dict(beta=beta, koffT=koffT, TON_ode=ton, TON_closed=cfv, eff=ton / bound)


# ----------------------------------------------------------------------------- d
KD2_D = 1e3   # M^-1 s^-1; metal m gives beta = kd2 m T = 1e7 m


def ton_strategy(strategy, m):
    """TON(T)/(kP T) at metal m for one strategy (pure second order, kd2 = KD2_D)."""
    if strategy == "batch":
        return pool_ton(1.0, 0.0, KD2_D, c0=m) / (KP * T)
    if strategy == "fast":
        _, ton = argmax_depth(lambda D: pool_ton(D, 0.0, KD2_D, c0=m), 30.0 * max(1.0, np.sqrt(KD2_D * m * T)))
        return ton / (KP * T)
    if strategy == "slow":
        def g(lk):
            koff = 10 ** lk / T
            net = nw.pool(kP=KP, c0=m, K_R=0.0, koff=koff, kd2=KD2_D, start="R")
            net.add_reaction("R -> X", k=koff, id="release")
            return -ton_T_r(net, T)
        r = minimize_scalar(g, bounds=(-1.0, 2.0), method="bounded", options={"xatol": 1e-3})
        return -r.fun / (KP * T)
    if strategy == "feed":
        net = nw.pool(kP=KP, c0=m, kd2=KD2_D, feed=lambda t: m / T)
        return ton_T_r(net, T, max_step=T / 400) / (KP * T)
    raise ValueError(strategy)


def metal_for(strategy, theta):
    lo, hi = 1e-7, 2e-1
    f = lambda lm: ton_strategy(strategy, 10 ** lm) - theta
    if f(np.log10(lo)) < 0:
        return np.nan
    if f(np.log10(hi)) > 0:
        return np.nan
    return 10 ** brentq(f, np.log10(lo), np.log10(hi), xtol=1e-4)


def job_d(job):
    strategy, theta = job
    m = metal_for(strategy, theta)
    return dict(strategy=strategy, theta=theta, metal=m, beta=KD2_D * m * T if np.isfinite(m) else np.nan,
                product_per_batch=m * theta * KP * T if np.isfinite(m) else np.nan)


# ----------------------------------------------------------------------------- main
if __name__ == "__main__":
    which = sys.argv[1:] or ["a", "b", "c", "d"]
    log = Log(os.path.join(OUT, "s3_horizon.txt"))
    log("S3  horizon sweeps: pool model, kP = 1/s, c0 = 1e-3 M (parts a-c), T = 1e4 s")

    if "a" in which:
        betas = np.logspace(-1, 8, 19)
        rows = pmap(job_a, betas, NPROC)
        write_csv(os.path.join(OUT, "s3a_beta_scan.csv"), rows)
        log("\n(a) pure second order: ODE-optimal depth vs x* sqrt(beta), x* = 0.505")
        log(f"{'beta':>9s} {'D* ODE':>9s} {'D* closed':>10s} {'D*/sqrt(b)':>11s} {'TON*':>10s} {'TON(D=1)':>10s} {'gain':>7s} {'TON*/closed':>12s} {'eff = TON*/bound':>17s}")
        for r in rows:
            log(f"{r['beta']:9.3g} {r['D_ode']:9.4g} {r['D_closed']:10.4g} {r['D_ode']/np.sqrt(r['beta']):11.4f} {r['TON_ode']:10.4g} {r['TON_batch']:10.4g} "
                f"{r['TON_ode']/r['TON_batch']:7.3f} {r['TON_ode']/r['TON_closed']:12.6f} {r['eff']:17.4f}")
        big = [r for r in rows if r["beta"] >= 1e2]
        log(f"  large beta (>= 1e2): D*/sqrt(beta) = {np.mean([r['D_ode']/np.sqrt(r['beta']) for r in big]):.4f} +- {np.std([r['D_ode']/np.sqrt(r['beta']) for r in big]):.4f} (closed form 0.5050);"
            f" efficiency = {np.mean([r['eff'] for r in big]):.4f} (g* = {cf.gstar():.4f}); worst |TON*/closed - 1| = {max(abs(r['TON_ode']/r['TON_closed']-1) for r in rows):.1e}")
        log(f"  threshold: D* = 1 for beta < y* = {cf.xstar()[1]:.3f}; ODE optimum leaves D = 1 between beta = "
            f"{max([r['beta'] for r in rows if r['D_ode'] <= 1.0001]):.2g} and {min([r['beta'] for r in rows if r['D_ode'] > 1.0001]):.2g}")

    if "b" in which:
        rows = pmap(job_b, [0.0, 0.1, 0.3, 1.0, 3.0, 10.0, 30.0, 100.0], NPROC)
        write_csv(os.path.join(OUT, "s3b_gamma_scan.csv"), rows)
        log("\n(b) mixed order at beta = 1e4: optimum depth and efficiency against the dosing bound as the first-order share gamma = kd1 T grows")
        log(f"{'gamma':>7s} {'D* ODE':>9s} {'D* closed':>10s} {'TON* ODE':>10s} {'TON* closed':>12s} {'dev':>9s} {'TON(D=1)':>10s} {'gain':>7s} {'bound':>10s} {'eff':>7s}")
        for r in rows:
            log(f"{r['gamma']:7.3g} {r['D_ode']:9.4g} {r['D_closed']:10.4g} {r['TON_ode']:10.5g} {r['TON_closed']:12.5g} {r['TON_ode']/r['TON_closed']-1:+9.1e} "
                f"{r['TON_batch']:10.4g} {r['TON_ode']/r['TON_batch']:7.3f} {r['bound']:10.4g} {r['eff']:7.4f}")

    if "c" in which:
        jobs = [(beta, st, kT) for beta in (1e2, 1e4) for st in ("eq", "X", "R") for kT in np.logspace(-2, 4, 13)]
        rows = pmap(job_c, jobs, NPROC)
        write_csv(os.path.join(OUT, "s3c_exchange_start.csv"), rows)
        rel = pmap(job_c_release, [(beta, kT) for beta in (1e2, 1e4) for kT in (0.3, 1.0, 2.5, 10.0, 100.0)], NPROC)
        write_csv(os.path.join(OUT, "s3c_slow_release.csv"), rel)
        log("\n(c) finite exchange: best efficiency over reservoir depth, by start state (eq = pre-equilibrated, X = all active, R = all dormant)")
        for beta in (1e2, 1e4):
            log(f"  beta = {beta:g}  (fast-reservoir limit g* = {cf.gstar():.3f}; bound = dosing bound)")
            log(f"  {'k_off T':>9s} | " + " | ".join(f"{st:^20s}" for st in ("eq", "X", "R")))
            for kT in np.logspace(-2, 4, 13):
                cells = []
                for st in ("eq", "X", "R"):
                    r = [x for x in rows if x["beta"] == beta and x["start"] == st and abs(x["koffT"] / kT - 1) < 1e-9][0]
                    cells.append(f"eff {r['eff']:.3f} D {r['D_best']:8.3g}")
                log(f"  {kT:9.3g} | " + " | ".join(f"{c:^20s}" for c in cells))
            for st in ("eq", "X", "R"):
                sub = [x for x in rows if x["beta"] == beta and x["start"] == st]
                b = max(sub, key=lambda x: x["eff"])
                log(f"    best over k_off T, start {st}: eff {b['eff']:.4f} at k_off T = {b['koffT']:.3g}, D = {b['D_best']:.3g}")
        log("  k_on = 0 (slow release, all catalyst in R at t = 0) vs the Bessel closed form")
        for r in rel:
            log(f"    beta {r['beta']:g}, k_off T = {r['koffT']:g}: TON ODE {r['TON_ode']:.5g}, closed {r['TON_closed']:.5g} (dev {r['TON_ode']/r['TON_closed']-1:+.1e}), eff {r['eff']:.4f}")

    if "d" in which:
        thetas = (0.5, 0.3, 0.1, 0.03, 0.01)
        jobs = [(s, th) for th in thetas for s in ("batch", "fast", "slow", "feed")]
        rows = pmap(job_d, jobs, NPROC)
        write_csv(os.path.join(OUT, "s3d_pareto.csv"), rows)
        # T5 table (outputs/t5_strategy_map.txt, P1): metal used beta = kd2 m T for target theta
        t5 = {0.5: dict(batch=2.51, fast=np.nan, slow=2.53, feed=np.nan), 0.3: dict(batch=6.88, fast=7.2, slow=8.26, feed=5.62),
              0.1: dict(batch=36.1, fast=64.8, slow=80.0, feed=85.6), 0.03: dict(batch=172, fast=720, slow=901, feed=1060),
              0.01: dict(batch=647, fast=6480, slow=8130, feed=9860)}
        log("\n(d) metal needed (beta = kd2 m T) to reach TON(T)/(kP T) = theta, engine vs the P1 T5 table (pure second order)")
        log(f"{'theta':>6s} | " + " | ".join(f"{s:^27s}" for s in ("batch/dilution", "fast reservoir", "slow release", "constant feed")))
        for th in thetas:
            cells = []
            for s in ("batch", "fast", "slow", "feed"):
                r = [x for x in rows if x["strategy"] == s and x["theta"] == th][0]
                ref = t5[th][s]
                cells.append(f"{r['beta']:9.4g} (T5 {ref:9.4g})" if np.isfinite(ref) else f"{r['beta']:9.4g} (T5 {'nan':>9s})")
            log(f"{th:6.3g} | " + " | ".join(f"{c:^27s}" for c in cells))
        log("  (a nan means the target is unreachable: the ceiling of that strategy at this T is below theta)")
    log.close()
