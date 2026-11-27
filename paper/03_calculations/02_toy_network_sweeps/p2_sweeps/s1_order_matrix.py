"""S1 - reservoir depth x (n_p, n_d): the order rule through the full engine.

Models (all through tonkit, exchange: k_off = 1e4 /s, k_on capped at 1e7 /s, start at the reservoir equilibrium):
  n_p = 1: pool  X -> X + P (kP = 1)         n_p = 2: 2X -> 2X + P (kP2 = 1e3, so kP2 c0 = kP)
  death:   n_d = 1: X -> D (kd1)             n_d = 2: 2X -> D2 (kd2, consumption convention)
Cases (c0 = 1e-3 M)
  C11   n_p=1, n_d=1               TON_inf   gain 1 (no-go)
  C12m  n_p=1, n_d=1+2 (rho=1e3)   TON_inf   gain up to rho/ln(1+rho) (first-order ceiling)
  C12p  n_p=1, n_d=2 pure          TON(T), beta = kd2 c0 T = 1e4 (T = 1e4 s)   gain ~ D until D ~ sqrt(beta)
  C21   n_p=2, n_d=1               TON_inf   gain 1/D (loss)
  C22   n_p=2, n_d=2 pure          TON(T->large)  gain 1 (no-go)
  C22m  n_p=2, n_d=1+2 (rho=1e3)   TON_inf   loss at small rho, gain 1 at large rho
Output: outputs/s1_order_matrix.csv, outputs/s1_order_matrix.txt
"""
from sweeplib import *

c0 = 1e-3
KR = np.concatenate([[0.0], np.logspace(0, 5, 11)])
KOFF = 1e4
KD1 = 1e-5
RHO = 1e3
BETA, T_H = 1e4, 1e4
KP2 = 1e3


def run(job):
    case, K = job
    D = 1.0 + K
    if case == "C11":
        net = nw.pool(kP=1.0, c0=c0, K_R=K, koff=koff_for(K, KOFF), kd1=KD1)
        r = ton_inf_r(net); ton, th = r.TON, r.t_half
        ref = 1.0 / KD1
        rule = 1.0
    elif case == "C12m":
        kd2 = RHO * KD1 / c0
        net = nw.pool(kP=1.0, c0=c0, K_R=K, koff=koff_for(K, KOFF), kd1=KD1, kd2=kd2)
        r = ton_inf_r(net); ton, th = r.TON, r.t_half
        ref = cf.ton_inf_mixed(1.0, KD1, kd2, c0, D=D)
        rule = D
    elif case == "C12p":
        kd2 = BETA / (c0 * T_H)
        net = nw.pool(kP=1.0, c0=c0, K_R=K, koff=koff_for(K, KOFF), kd2=kd2)
        ton, th = ton_T_r(net, T_H), np.nan
        ref = cf.ton_T_mixed(1.0, 0.0, kd2, c0, T_H, D=D)
        rule = D
    elif case == "C21":
        net = nw.bimetallic(kP2=KP2, kd1=KD1, K_R=K, koff=koff_for(K, KOFF), c0=c0)
        r = ton_inf_r(net); ton, th = r.TON, r.t_half
        ref = cf.ton_bimetallic(KP2, KD1, c0, D=D)
        rule = 1.0 / D
    elif case == "C22":
        kd2 = 40.0
        Tl = 100.0 * D * D / (kd2 * c0)                        # a T = 100 with a = kd2 c0 / D^2
        net = nw.bimetallic(kP2=KP2, kd1=0.0, kd2=kd2, K_R=K, koff=koff_for(K, KOFF), c0=c0)
        ton, th = ton_T_r(net, Tl), np.nan
        ref = cf.ton_T_bimetallic_mixed(KP2, 0.0, kd2, c0, Tl, D=D)
        rule = 1.0
    elif case == "C22m":
        kd2 = RHO * KD1 / c0
        net = nw.bimetallic(kP2=KP2, kd1=KD1, kd2=kd2, K_R=K, koff=koff_for(K, KOFF), c0=c0)
        r = ton_inf_r(net); ton, th = r.TON, r.t_half
        ref = cf.ton_inf_bimetallic_mixed(KP2, KD1, kd2, c0, D=D)
        rule = np.nan
    else:
        raise ValueError(case)
    return dict(case=case, K_R=K, D=D, TON_ode=ton, TON_closed=ref, dev=ton / ref - 1.0, t_half=th, rule=rule)


if __name__ == "__main__":
    log = Log(os.path.join(OUT, "s1_order_matrix.txt"))
    cases = ["C11", "C12m", "C12p", "C21", "C22", "C22m"]
    rows = pmap(run, [(c, K) for c in cases for K in KR if not (c == "C22" and K > 1e4)], NPROC)
    base = {r["case"]: r for r in rows if r["K_R"] == 0.0}
    for r in rows:
        b = base[r["case"]]
        r["gain_ode"] = r["TON_ode"] / b["TON_ode"]
        r["gain_closed"] = r["TON_closed"] / b["TON_closed"]
        r["t_half_ratio"] = r["t_half"] / b["t_half"] if np.isfinite(r["t_half"]) and np.isfinite(b["t_half"]) else np.nan
    write_csv(os.path.join(OUT, "s1_order_matrix.csv"), rows)
    log("S1  reservoir depth x (n_p, n_d); c0 = 1e-3 M, k_off = 1e4 /s (k_on <= 1e7 /s), kd1 = 1e-5 /s, rho = 1e3, beta = 1e4")
    log(f"{'case':5s} {'K_R':>8s} {'D':>9s} {'TON ODE':>12s} {'TON closed':>12s} {'dev':>9s} {'gain ODE':>10s} {'D^(nd-np)':>10s} {'t½ ratio':>10s}")
    for r in rows:
        log(f"{r['case']:5s} {r['K_R']:8.3g} {r['D']:9.4g} {r['TON_ode']:12.5g} {r['TON_closed']:12.5g} {r['dev']:+9.1e} "
            f"{r['gain_ode']:10.4g} {r['rule']:10.4g} {r['t_half_ratio']:10.4g}")
    worst = max(abs(r["dev"]) for r in rows)
    log(f"\nworst |ODE/closed form - 1| over {len(rows)} points: {worst:.2e}")
    for c in cases:
        w = max(abs(r["dev"]) for r in rows if r["case"] == c)
        log(f"  {c:5s} worst deviation {w:.2e}")
    log.close()
