"""S2 - loading dependence: the diagnostic slope s = d ln TON / d ln c0 and what a reservoir does to it.

Explicit two-state cycle (A + S -> B at k1S = 100/s, B -> A + P at k2 = 1/s; deactivation from B:
kd1 = 1e-5 /s and 2B -> D2 with kd2 = 1e3 /M/s, consumption convention), pendant reservoir on B with
K_R = 0, 10, 100, 1000 (k_off = 1e4/s, k_on <= 1e7/s).  c0 from 1e-9 to 1e-1 M, 0.125 decade steps.

Three observables per (c0, K_R):
  TON_inf   catalyst-limited (S held at 1 M)                 closed form: cf.ton_inf_mixed
  TON(T)    fixed horizon T = 1e4 s (S held at 1 M)          closed form: cf.ton_T_mixed (kd1 included)
  TON_cap   finite substrate S0 = 0.1 M (A + S -> B consumes S); S0/c0 is the cap  -> s_app, usable flag
The slope is the central difference of ln TON over neighbouring grid points (same stencil for the closed form).
Output: outputs/s2_loading.csv, outputs/s2_loading.txt
"""
from sweeplib import *

KD1, KD2, T_H, S0 = 1e-5, 1e3, 1e4, 0.1
KS = [0.0, 10.0, 100.0, 1000.0]
LOGC = np.arange(-9.0, -0.99, 0.125)
KOFF = 1e4


def run(job):
    K, lc = job
    c0 = 10.0 ** lc
    net = nw.cycle(K_R=K, kd1=KD1, kd2=KD2, c0=c0, koff=koff_for(K, KOFF))
    m = net.meta
    D, kP, fX = m["D"], m["kP"], m["fX"]
    ti = ton_inf_r(net, half_time=False).TON
    ci = cf.ton_inf_mixed(kP, KD1, KD2, c0, D=D, fX=fX)
    tT = ton_T_r(net, T_H)
    cT = cf.ton_T_mixed(kP, KD1 * fX, KD2 * fX**2, c0, T_H, D=D)
    capnet = nw.cycle(K_R=K, kd1=KD1, kd2=KD2, c0=c0, koff=koff_for(K, KOFF))
    capnet.sp("S").fixed = False
    capnet.sp("S").conc0 = S0
    tc = ton_inf_r(capnet, half_time=False).TON
    return dict(K_R=K, D=D, log_c0=lc, c0=c0, u_over_D=KD2 * fX * c0 / (KD1 * D),
                TON_inf=ti, TON_inf_cf=ci, TON_T=tT, TON_T_cf=cT, TON_cap=tc, cap=S0 / c0)


if __name__ == "__main__":
    log = Log(os.path.join(OUT, "s2_loading.txt"))
    rows = pmap(run, [(K, lc) for K in KS for lc in LOGC], NPROC)
    for K in KS:
        sub = [r for r in rows if r["K_R"] == K]
        sub.sort(key=lambda r: r["log_c0"])
        lc = np.array([r["log_c0"] for r in sub]) * np.log(10)
        for key, ck in (("TON_inf", "TON_inf_cf"), ("TON_T", "TON_T_cf"), ("TON_cap", None)):
            y = np.log([r[key] for r in sub])
            s = np.gradient(y, lc)
            for r, v in zip(sub, s):
                r["s_" + key] = v
            if ck:
                yc = np.log([r[ck] for r in sub])
                for r, v in zip(sub, np.gradient(yc, lc)):
                    r["s_" + ck] = v
        for r in sub:
            r["usable"] = int(r["TON_cap"] < 0.5 * r["cap"])
    rows.sort(key=lambda r: (r["K_R"], r["log_c0"]))
    write_csv(os.path.join(OUT, "s2_loading.csv"), rows)

    log("S2  loading dependence; cycle (k1S=100, k2=1), deactivation from B: kd1 = 1e-5 /s, kd2 = 1e3 /M/s, S0 = 0.1 M, T = 1e4 s")
    dev_i = max(abs(r["TON_inf"] / r["TON_inf_cf"] - 1) for r in rows)
    dev_T = max(abs(r["TON_T"] / r["TON_T_cf"] - 1) for r in rows)
    ds_i = max(abs(r["s_TON_inf"] - r["s_TON_inf_cf"]) for r in rows[1:-1])
    log(f"worst |TON_inf/closed - 1| = {dev_i:.2e};  worst |TON(T)/closed - 1| = {dev_T:.2e};  worst |s_ODE - s_closed| (TON_inf) = {ds_i:.2e}")
    log("\nslope s(TON_inf) at selected loadings (closed-form crossover c* = kd1/(kd2 fB) = 1.0e-8 M at D = 1, D c* with a reservoir)")
    log(f"{'K_R':>6s} {'c0 (M)':>10s} {'u/D':>9s} {'s ODE':>9s} {'s closed':>9s} {'TON_inf':>10s} {'TON(T)':>10s} {'s(T)':>8s} {'TON_cap':>10s} {'cap':>10s} {'s_app':>8s} usable")
    for K in KS:
        for lc in (-9.0, -8.0, -7.0, -6.0, -5.0, -4.0, -3.0, -2.0, -1.0):
            r = [x for x in rows if x["K_R"] == K and abs(x["log_c0"] - lc) < 1e-6][0]
            log(f"{K:6.0f} {r['c0']:10.2e} {r['u_over_D']:9.3g} {r['s_TON_inf']:+9.4f} {r['s_TON_inf_cf']:+9.4f} {r['TON_inf']:10.4g} "
                f"{r['TON_T']:10.4g} {r['s_TON_T']:+8.4f} {r['TON_cap']:10.4g} {r['cap']:10.3g} {r['s_TON_cap']:+8.4f} {r['usable']}")
    # data collapse: for the closed form TON = (kP/(kap nu)) ln(1 + kap nu/a), nu = c0/D, so
    # s = x/((1+x) ln(1+x)) - 1 with x = u/D = kd2 fX c0/(kd1 D): one curve for every depth
    log("\ndata collapse: ODE slope s(TON_inf) against the universal curve s*(x) = x/((1+x) ln(1+x)) - 1, x = u/D")
    for K in KS:
        sub = sorted([r for r in rows if r["K_R"] == K], key=lambda r: r["log_c0"])[2:-2]    # interior stencil only
        dev = max(abs(r["s_TON_inf"] - (r["u_over_D"] / ((1 + r["u_over_D"]) * np.log1p(r["u_over_D"])) - 1)) for r in sub)
        log(f"  K_R = {K:6.0f}: max |s_ODE - s*(u/D)| = {dev:.2e}  over {len(sub)} loadings (x from {sub[0]['u_over_D']:.2g} to {sub[-1]['u_over_D']:.2g})")
    log("  => a depth-D reservoir rescales the loading axis: the crossover from slope 0 to slope -1 moves from c* to D c*")
    log("\nconversion cap: fraction of grid points with TON_cap > 50 % of S0/c0 (not usable for fitting, notation.md §4)")
    for K in KS:
        sub = [r for r in rows if r["K_R"] == K]
        log(f"  K_R = {K:6.0f}: {100*np.mean([1-r['usable'] for r in sub]):5.1f} % of loadings are cap-dominated")
    log.close()
