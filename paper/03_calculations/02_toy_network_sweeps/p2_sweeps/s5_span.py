"""S5 - energetic-span profiles with a reservoir and deactivation branches (run-mkm route: species G, TS G_ts, Eyring).

Profile (kcal/mol, relative to I0 + S, 298.15 K, S = 1 M held; overall S -> P is -15):
    I0 0.0 | TS01 8.0 | I1 -4.0 | TS12 6.0 | I2 -6.0 (resting state, TDI) | TS23 12.0 (TDTS) | I3 -2.0 | TS30 4.0 | I0 + P
    energetic span  dE = 12 - (-6) = 18 kcal/mol, TOF0 = 0.384 /s (Kozuch-Shaik closed form agrees with the engine to 1e-8)
    deactivation:  I1 -> D (barrier 24 from I1, k = 1.6e-5 /s)   and   2 I2 -> D2 (barrier 20 from 2 I2, event k = 1.4e-2 /M/s)
    reservoir:     I2 <-> R, k_on = 1.6e6 /s (barrier 9 from I2), k_off = k_on / K_R,  K_R = exp(+dG_R / RT), dG_R = G(I2) - G(R)
Sweeps
  a  depth     dG_R = 0..5.5: TOF, TON_inf (first-order death only / mixed), TON(T) (second-order only), t_half vs T1/T3 closed forms
  b  attachment state   R on I0, I1, I2 or I3 at fixed K_R: D = 1 + K_R theta_att, not the free energy of R, sets the effect
  c  map       dG_dim barrier x dG_R: TON(T) gain; ODE-optimal G_R vs the T4 prediction D* = 0.505 sqrt(kd2_eff c0 T)
  d  control   degree of TON control X_TON,i by finite differences of the full network (linear vs nonlinear death)
Output: outputs/s5_*.csv, outputs/s5_span.txt
"""
import sys
from scipy.optimize import minimize_scalar
from sweeplib import *
from tonkit.profile import Profile, span_network, stationary, energetic_span_tof, ton_control

C0 = 1e-3
T_H = 4e7                       # s; horizon for the second-order-only runs (beta ~ 1e3 at the baseline)
G_I2 = -6.0


def baseline_constants(p0=None):
    """TOF0, populations and per-pool deactivation constants of the reservoir-free profile (all via the engine)."""
    p0 = p0 or Profile()
    n0 = span_network(p0, reservoir=False)
    pi0, tof0 = stationary(n0)
    m = n0.meta
    return dict(p0=p0, pi0=pi0, tof0=tof0, kd1=m["kd1"] * pi0[p0.src1], kd2=m["kd2_consumption"] * pi0[p0.src2] ** 2)


def theta(base, att):
    return base["pi0"][att]


def observables(p, base, att="I2", c0=C0, T=T_H, modes=("first", "mixed", "second")):
    out = {}
    D = 1.0 + p.K_R * theta(base, att)
    out["K_R"], out["D"] = p.K_R, D
    net = span_network(p, c0=c0)
    pi, tof = stationary(net)
    out["TOF"] = tof
    out["TOF_x_D_over_TOF0"] = tof * D / base["tof0"]
    if "first" in modes:
        r = ton_inf(span_network(p, c0=c0, second_order=False), half_time=True, live_tol=LIVE_TOL_SPAN, **SPAN)
        out["TON_first"], out["thalf_first"] = r.TON, r.t_half
    if "mixed" in modes:
        r = ton_inf(net, half_time=True, live_tol=LIVE_TOL_SPAN, **SPAN)
        out["TON_mixed"], out["thalf_mixed"] = r.TON, r.t_half
        out["TON_mixed_cf"] = cf.ton_inf_mixed(base["tof0"], base["kd1"], base["kd2"], c0, D=D)
    if "second" in modes:
        net2 = span_network(p, c0=c0, first_order=False)
        out["TON_second_T"] = ton_T(net2, T, **SPAN)
        out["TON_second_T_cf"] = cf.ton_T_mixed(base["tof0"], 0.0, base["kd2"], c0, T, D=D)
    return out


# ----------------------------------------------------------------------------- a
def job_a(dG):
    base = baseline_constants()
    p = Profile() if dG is None else Profile(G_R=G_I2 - dG)          # None: no reservoir (D = 1)
    o = observables(p, base)
    o["dG_R"] = -1.0 if dG is None else dG
    return o


# ----------------------------------------------------------------------------- b
def job_b(job):
    att, K = job
    base = baseline_constants()
    p0 = Profile(att=att)
    G_R = p0.G[att] - Profile().RT * np.log(K)
    p = Profile(att=att, G_R=G_R)
    o = observables(p, base, att=att, modes=("first", "mixed"))
    o.update(att=att, K_target=K, G_R=G_R, below_TDI=int(G_R < G_I2), theta_att=theta(base, att))
    return o


# ----------------------------------------------------------------------------- c
def tonT_for(dGdim, dG, T, base_cache={}):
    p0 = Profile().with_barriers(dGdim=dGdim)
    key = round(dGdim, 6)
    if key not in base_cache:
        base_cache[key] = baseline_constants(p0)
    base = base_cache[key]
    p = p0.copy(G_R=G_I2 - dG)
    p.TS = dict(p0.TS)
    net = span_network(p, first_order=False)
    return ton_T(net, T, **SPAN), base, p


def job_c(dGdim):
    T = 3e7
    base = baseline_constants(Profile().with_barriers(dGdim=dGdim))
    beta = base["kd2"] * C0 * T
    th = theta(base, "I2")
    Dpred = cf.D_opt_second_order(base["kd2"], C0, T)
    tonpred = cf.ton_T_mixed(base["tof0"], 0.0, base["kd2"], C0, T, D=max(Dpred, 1.0))
    grid_dG = np.arange(0.0, 5.51, 0.5)
    batch = ton_T(span_network(Profile().with_barriers(dGdim=dGdim), reservoir=False, first_order=False), T, **SPAN)
    vals = []
    for dG in grid_dG:
        p0 = Profile().with_barriers(dGdim=dGdim)
        p = p0.copy(G_R=G_I2 - max(dG, 1e-9))
        vals.append(ton_T(span_network(p, first_order=False), T, **SPAN))
    f = lambda dG: -ton_T(span_network(Profile().with_barriers(dGdim=dGdim).copy(G_R=G_I2 - dG), first_order=False), T, **SPAN)
    i = int(np.argmax(vals))
    lo, hi = max(grid_dG[max(i - 1, 0)], 1e-6), grid_dG[min(i + 1, len(grid_dG) - 1)]
    r = minimize_scalar(f, bounds=(lo, hi), method="bounded", options={"xatol": 1e-3})
    best_dG, best = (r.x, -r.fun) if -r.fun > batch * (1 + 1e-6) else (0.0, batch)
    Kb = np.exp(best_dG / Profile().RT) if best_dG > 0 else 0.0
    return dict(dGdim=dGdim, kd2_eff=base["kd2"], beta=beta, TON_batch=batch, TON_best_ode=best, dG_R_best_ode=best_dG, D_best_ode=1 + Kb * th,
                D_pred=max(Dpred, 1.0), dG_R_pred=(max(Profile().RT * np.log(max(Dpred - 1.0, 1e-300) / th), 0.0) if Dpred > 1 + 1e-9 else 0.0),
                TON_pred=tonpred, gain_ode=best / batch, map=";".join(f"{v:.6g}" for v in vals))


# ----------------------------------------------------------------------------- d
def job_d(job):
    label, kw = job
    if "reservoir" in label:
        p = Profile(G_R=G_I2 - 3.0)
    else:
        p = Profile()
    X = ton_control(p, step=0.25, rtol=1e-6, **kw)
    return dict(label=label, **{k: v for k, v in X.items()})


def slope_c0(p, **kw):
    ts = []
    for c in (C0 * 0.9, C0 * 1.1):
        ts.append(ton_inf(span_network(p, c0=c, **kw), half_time=False, live_tol=LIVE_TOL_SPAN, **SPAN).TON)
    return (np.log(ts[1]) - np.log(ts[0])) / (np.log(1.1) - np.log(0.9))


if __name__ == "__main__":
    which = sys.argv[1:] or ["a", "b", "c", "d"]
    log = Log(os.path.join(OUT, "s5_span.txt"))
    base = baseline_constants()
    p0 = Profile()
    log("S5  energetic-span profiles, run-mkm route (G, G_ts -> Eyring), 298.15 K, c0 = 1e-3 M")
    log(f"baseline (no reservoir): energetic span dE = {p0.TS['TS23'] - p0.G['I2']:.1f} kcal/mol (TDI I2, TDTS TS23); TOF0 engine {base['tof0']:.6g} /s, "
        f"Kozuch-Shaik {energetic_span_tof(p0):.6g} /s (dev {base['tof0']/energetic_span_tof(p0)-1:+.1e})")
    log(f"populations: " + ", ".join(f"{k} {v:.4g}" for k, v in base["pi0"].items()) +
        f";  per-pool constants kd1 fX = {base['kd1']:.3e} /s (first-order, from I1), kd2 fX^2 = {base['kd2']:.3e} /M/s (second-order, from I2, consumption convention)")
    rho = base["kd2"] * C0 / base["kd1"]
    log(f"rho = kd2 c0/kd1 = {rho:.1f}  -> first-order ceiling kP/kd1 = {base['tof0']/base['kd1']:.4g}, maximum reservoir gain rho/ln(1+rho) = {cf.gain_mixed_ceiling(rho):.2f}")

    if "a" in which:
        dGs = [None] + list(np.arange(0.0, 5.51, 0.5))
        rows = pmap(job_a, dGs, NPROC)
        write_csv(os.path.join(OUT, "s5a_depth.csv"), rows)
        r0 = rows[0]          # reference: no reservoir
        rows = rows[1:]
        log("\n(a) reservoir depth dG_R = G(I2) - G(R) (dG_R = 0 is K_R = 1, D = 1.97); gains and t_half ratios are relative to the reservoir-free profile; fast exchange (k_off >= 160 /s against TOF 0.38 /s)")
        log(f"{'dG_R':>5s} {'K_R':>9s} {'D':>9s} {'TOF D/TOF0':>11s} | {'TON first':>10s} {'t½ ratio':>9s} | {'TON mixed':>10s} {'closed':>10s} {'dev':>9s} {'gain':>6s} {'t½ ratio':>9s} | {'TON(T) 2nd':>11s} {'closed':>11s} {'dev':>9s} {'gain':>6s}")
        for r in rows:
            log(f"{r['dG_R']:5.1f} {r['K_R']:9.3g} {r['D']:9.4g} {r['TOF_x_D_over_TOF0']:11.6f} | {r['TON_first']:10.5g} {r['thalf_first']/r0['thalf_first']:9.4g} | "
                f"{r['TON_mixed']:10.5g} {r['TON_mixed_cf']:10.5g} {r['TON_mixed']/r['TON_mixed_cf']-1:+9.1e} {r['TON_mixed']/r0['TON_mixed']:6.3f} {r['thalf_mixed']/r0['thalf_mixed']:9.4g} | "
                f"{r['TON_second_T']:11.5g} {r['TON_second_T_cf']:11.5g} {r['TON_second_T']/r['TON_second_T_cf']-1:+9.1e} {r['TON_second_T']/r0['TON_second_T']:6.3f}")
        log(f"  first-order death only: TON_inf spread across all depths = {np.ptp([r['TON_first'] for r in rows])/np.mean([r['TON_first'] for r in rows]):.1e} (relative); "
            f"t_half(D)/t_half(1) / D: {min(r['thalf_first']/r0['thalf_first']/r['D'] for r in rows):.4f} - {max(r['thalf_first']/r0['thalf_first']/r['D'] for r in rows):.4f}")
        log(f"  worst |TON/closed - 1|: mixed {max(abs(r['TON_mixed']/r['TON_mixed_cf']-1) for r in rows):.1e}, horizon {max(abs(r['TON_second_T']/r['TON_second_T_cf']-1) for r in rows):.1e}")

    if "b" in which:
        rows = pmap(job_b, [(a, K) for a in ("I0", "I1", "I2", "I3") for K in (10.0, 100.0, 1e3, 1e4)], NPROC)
        write_csv(os.path.join(OUT, "s5b_attachment.csv"), rows)
        ton0 = ton_inf(span_network(Profile(), reservoir=False), half_time=False, live_tol=LIVE_TOL_SPAN, **SPAN).TON
        first0 = ton_inf(span_network(Profile(), reservoir=False, second_order=False), half_time=False, live_tol=LIVE_TOL_SPAN, **SPAN).TON
        log("\n(b) attachment state: reservoir of fixed K_R = [R]/[att] on I0, I1, I2 or I3 (mixed-order death; TON0 = %.5g without reservoir)" % ton0)
        log(f"{'att':>4s} {'theta_att':>10s} {'K_R':>7s} {'G_R':>7s} {'below TDI':>10s} {'D':>10s} {'TOF D/TOF0':>11s} {'TON first / TON0':>17s} {'gain mixed':>11s} {'closed':>9s} {'dev':>9s}")
        for r in rows:
                log(f"{r['att']:>4s} {r['theta_att']:10.3g} {r['K_target']:7.0f} {r['G_R']:7.2f} {('yes' if r['below_TDI'] else 'no'):>10s} {r['D']:10.4g} {r['TOF_x_D_over_TOF0']:11.6f} "
                f"{r['TON_first']/first0:17.6f} {r['TON_mixed']/ton0:11.4g} {r['TON_mixed_cf']/ton0:9.4g} {r['TON_mixed']/r['TON_mixed_cf']-1:+9.1e}")
        log("  => the free energy of R (even below the TDI) does not decide the effect; D = 1 + K_R theta_att does")

    if "c" in which:
        dgs = np.arange(16.0, 24.1, 1.0)
        rows = pmap(job_c, dgs, NPROC)
        write_csv(os.path.join(OUT, "s5c_map.csv"), rows)
        log("\n(c) second-order barrier x reservoir depth, horizon T = 3e7 s (pure second-order death): optimum dG_R from the ODE vs D* = 0.505 sqrt(beta)")
        log(f"{'dG_dim':>7s} {'kd2_eff':>10s} {'beta':>9s} {'TON batch':>10s} {'TON* ODE':>10s} {'TON* pred':>10s} {'gain':>7s} {'D* ODE':>9s} {'D* pred':>9s} {'dG_R* ODE':>10s} {'dG_R* pred':>11s}")
        for r in rows:
            log(f"{r['dGdim']:7.1f} {r['kd2_eff']:10.3e} {r['beta']:9.3g} {r['TON_batch']:10.4g} {r['TON_best_ode']:10.4g} {r['TON_pred']:10.4g} {r['gain_ode']:7.3f} "
                f"{r['D_best_ode']:9.4g} {r['D_pred']:9.4g} {r['dG_R_best_ode']:10.3f} {r['dG_R_pred']:11.3f}")
        log("  (beta < 3.92: no reservoir helps, optimum at dG_R = 0 (no reservoir; a gain of a few 10^-4 at beta = 4.8 is below the ODE resolution); D* ODE comes from a bounded 1-D search, resolution ~1 %)")

    if "d" in which:
        jobs = [("linear: first-order death only", dict(second_order=False)),
                ("nonlinear: mixed order", dict()),
                ("linear + reservoir (dG_R = 3)", dict(second_order=False)),
                ("nonlinear + reservoir (dG_R = 3)", dict())]
        rows = pmap(job_d, jobs, NPROC)
        write_csv(os.path.join(OUT, "s5d_ton_control.csv"), rows)
        log("\n(d) degree of TON control X_TON,i = -RT d ln TON_inf / d G_i (central difference, step 0.25 kcal/mol, all other G and G_ts fixed)")
        keys = []
        for r in rows:
            for k in r:
                if k != "label" and k not in keys:
                    keys.append(k)
        keys = [k for k in keys if k.startswith("G:")] + [k for k in keys if k.startswith("TS:")]
        log(f"{'':36s} " + " ".join(f"{k:>8s}" for k in keys))
        for r in rows:
            log(f"{r['label']:36s} " + " ".join((f"{r[k]:+8.4f}" if k in r and r[k] == r[k] else f"{'-':>8s}") for k in keys))
        # sum rule: shift every catalyst species by d and each TS by (catalyst units) d leaves all rate constants unchanged
        for r in rows:
            tot = sum(r.get(k, 0.0) for k in keys if k.startswith("G:")) + sum(r.get(k, 0.0) for k in keys if k.startswith("TS:") and k != "TS:TSdim") + 2 * r.get("TS:TSdim", 0.0)
            log(f"  sum rule (intermediates + R + unimolecular TS + 2 x dimerisation TS) [{r['label'][:30]}] = {tot:+.2e}")
        pl = Profile(); pr = Profile(G_R=G_I2 - 3.0)
        s_nl = slope_c0(pl); s_nlr = slope_c0(pr)
        log(f"  loading slope s = d ln TON_inf / d ln c0 (nonlinear): without reservoir {s_nl:+.4f}, with reservoir (dG_R = 3) {s_nlr:+.4f}")
        for r in rows[1::2]:
            sI = sum(r[k] for k in keys if k.startswith("G:") and k in r)
            log(f"  [{r['label'][:30]}] sum of X over all intermediates (incl. R) = {sI:+.4f}")
    log.close()
