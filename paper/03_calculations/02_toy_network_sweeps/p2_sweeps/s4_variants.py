"""S4 - reservoir variants through the explicit A/B cycle (k1S = 100/s, k2 = 1/s, c0 = 1e-3 M, k_off <= 1e4/s):
  a  attachment x source: reservoir on A or B, deactivation from A or B; K_R 0..1e4, rho = kd2 fX c0/kd1 in {0.1, 10, 1e3}
  b  decaying reservoir R -> D (k_dR): TON(K_R) curves, dip-then-rise, ODE-optimal depth vs the closed form
  c  cross-deactivation X + R -> 2D: sign of the gain at depth against k_x / (k_d2 fX / 2) (threshold 1)
  d  selective reservoir: ligand L (fixed) on a three-state ligation ladder B0 <-> B1 <-> B2; turnover from B_a,
     deactivation from B_b; slopes d ln TON / d ln[L] against the composition rule (a - b) and the parking term
Output: outputs/s4_*.csv, outputs/s4_variants.txt
"""
from scipy.optimize import minimize_scalar
from sweeplib import *
from tonkit import Network

C0, KD1, KOFF = 1e-3, 1e-5, 1e4
KS = np.concatenate([[0.0], np.logspace(0, 4, 9)])


def fX_of(src):
    m = nw.cycle(src=src).meta
    return m["fX"]


# ----------------------------------------------------------------------------- a
def job_a(job):
    src, att, rho, K = job
    fX = fX_of(src)
    kd1 = KD1 / fX
    kd2 = rho * kd1 / (fX * C0)
    net = nw.cycle(src=src, att=att, K_R=K, kd1=kd1, kd2=kd2, c0=C0, koff=koff_for(K, KOFF))
    m = net.meta
    ton = ton_inf_r(net, half_time=False).TON
    ref = cf.ton_inf_mixed(m["kP"], kd1, kd2, C0, D=m["D"], fX=m["fX"])
    return dict(src=src, att=att, rho=rho, K_R=K, D=m["D"], TON_ode=ton, TON_closed=ref, dev=ton / ref - 1.0)


# ----------------------------------------------------------------------------- b
def job_b(job):
    rho, ratio, K = job                      # ratio = k_dR / (kd1 fX)
    fB = fX_of("B")
    kd1 = KD1 / fB
    kd2 = rho * kd1 / (fB * C0)
    kdR = ratio * kd1 * fB
    net = nw.cycle(src="B", att="B", K_R=K, kd1=kd1, kd2=kd2, kdR=kdR, c0=C0, koff=koff_for(K, KOFF))
    m = net.meta
    ton = ton_inf_r(net, half_time=False).TON
    ref = cf.ton_inf_mixed(m["kP"], kd1, kd2, C0, D=m["D"], kdR=kdR, fX=m["fX"])
    return dict(rho=rho, ratio=ratio, K_R=K, D=m["D"], TON_ode=ton, TON_closed=ref, dev=ton / ref - 1.0)


# ----------------------------------------------------------------------------- c
def job_c(job):
    rho, xr, K = job                          # xr = kx / (kd2 fX / 2)
    fB = fX_of("B")
    kd1 = KD1 / fB
    kd2 = rho * kd1 / (fB * C0)
    kx = xr * cf.cross_threshold(kd2, fB)
    net = nw.cycle(src="B", att="B", K_R=K, kd1=kd1, kd2=kd2, kx=kx, c0=C0, koff=koff_for(K, KOFF)) if kx > 0 else \
        nw.cycle(src="B", att="B", K_R=K, kd1=kd1, kd2=kd2, c0=C0, koff=koff_for(K, KOFF))
    m = net.meta
    ton = ton_inf_r(net, half_time=False).TON
    ref = cf.ton_inf_mixed(m["kP"], kd1, kd2, C0, D=m["D"], kx=kx, fX=m["fX"])
    return dict(rho=rho, xr=xr, K_R=K, D=m["D"], TON_ode=ton, TON_closed=ref, dev=ton / ref - 1.0)


# ----------------------------------------------------------------------------- d
def ladder(L, a, b, K1=1.0, kP=1.0, kd1=1e-4, kd2=0.0, c0=C0, kex=1e4):
    """B0 + L <-> B1 (K1 [L] ... in pseudo-first order: k_on = K1 L kex, k_off = kex), B1 + L <-> B2 likewise.
    Turnover B_a -> B_a + P (kP); deactivation B_b -> D (kd1), 2 B_b -> D2 (kd2, consumption)."""
    net = Network("ladder")
    for j in range(3):
        net.add_species(f"B{j}", catalyst=True)
    net.add_species("P").add_species("D", dead=True)
    net.add_reaction("B0 <-> B1", k=K1 * L * kex, k_rev=kex, id="l1")
    net.add_reaction("B1 <-> B2", k=K1 * L * kex, k_rev=kex, id="l2")
    net.add_reaction(f"B{a} -> B{a} + P", k=kP, id="turn")
    if kd1 > 0:
        net.add_reaction(f"B{b} -> D", k=kd1, id="d1")
    if kd2 > 0:
        net.add_species("D2", dead=True, metal=2)
        net.add_reaction(f"2 B{b} -> D2", k=kd2, convention="consumption", id="d2")
    w = np.array([1.0, K1 * L, (K1 * L) ** 2]); x = w / w.sum()
    for j in range(3):
        net.sp(f"B{j}").conc0 = c0 * x[j]
    net.meta = dict(x=x)
    return net


def ladder_closed(L, a, b, K1=1.0, kP=1.0, kd1=1e-4, kd2=0.0, c0=C0):
    w = np.array([1.0, K1 * L, (K1 * L) ** 2]); x = w / w.sum()
    xa, xb = x[a], x[b]
    if kd2 == 0:
        return kP * xa / (kd1 * xb)
    return kP * xa / (kd2 * xb**2 * c0) * np.log1p(kd2 * xb * c0 / kd1)


def job_d(job):
    a, b, mode, lL = job
    L = 10.0 ** lL
    kd2 = 0.0 if mode == "first" else 1e4
    net = ladder(L, a, b, kd2=kd2)
    ton = ton_inf(net, half_time=False, scale="auto", atol_scaled=1e-12, live_tol=1e-9).TON
    ref = ladder_closed(L, a, b, kd2=kd2)
    return dict(a=a, b=b, mode=mode, log_L=lL, TON_ode=ton, TON_closed=ref, dev=ton / ref - 1.0)


if __name__ == "__main__":
    log = Log(os.path.join(OUT, "s4_variants.txt"))
    log("S4  reservoir variants; cycle k1S = 100/s, k2 = 1/s, c0 = 1e-3 M, kd1 fX = 1e-5 /s")

    # ---- a
    jobs = [(s, a, r, K) for s in "AB" for a in "AB" for r in (0.1, 10.0, 1e3) for K in KS]
    rows = pmap(job_a, jobs, NPROC)
    write_csv(os.path.join(OUT, "s4a_attachment_source.csv"), rows)
    log("\n(a) attachment x source: gain TON(K_R)/TON(0) at K_R = 1e4, ODE (closed form) -- D = 1 + K_R theta_att")
    log(f"{'source':>7s} {'attach':>7s} {'rho':>7s} {'D(1e4)':>9s} {'gain ODE':>10s} {'gain closed':>12s}   worst dev over the K_R scan")
    for s in "AB":
        for a in "AB":
            for r in (0.1, 10.0, 1e3):
                sub = [x for x in rows if x["src"] == s and x["att"] == a and x["rho"] == r]
                t0 = [x for x in sub if x["K_R"] == 0][0]; tK = [x for x in sub if x["K_R"] == 1e4][0]
                log(f"{s:>7s} {a:>7s} {r:7.3g} {tK['D']:9.4g} {tK['TON_ode']/t0['TON_ode']:10.4g} {tK['TON_closed']/t0['TON_closed']:12.4g}   {max(abs(x['dev']) for x in sub):.2e}")
    log(f"  worst deviation over {len(rows)} points: {max(abs(x['dev']) for x in rows):.2e}")

    # ---- b
    rhos, ratios = (10.0, 1e3), (0.0, 0.3, 1.0, 3.0, 10.0, 100.0)
    Kb = np.concatenate([[0.0], np.logspace(-1, 4, 21)])
    rows = pmap(job_b, [(r, q, K) for r in rhos for q in ratios for K in Kb], NPROC)
    write_csv(os.path.join(OUT, "s4b_decaying_reservoir.csv"), rows)
    log("\n(b) decaying reservoir: k_dR / (kd1 fX) = ratio; optimum depth from the ODE grid vs closed form; 'dip' = TON below TON(0) at some K_R before the optimum")
    log(f"{'rho':>6s} {'ratio':>7s} {'sign test':>10s} {'D* ODE grid':>12s} {'D* closed':>10s} {'TON* ODE':>10s} {'TON* closed':>12s} {'gain*':>8s} {'dip?':>5s} {'worst dev':>10s}")
    fB = fX_of("B")
    for rho in rhos:
        for q in ratios:
            sub = sorted([x for x in rows if x["rho"] == rho and x["ratio"] == q], key=lambda x: x["K_R"])
            t0 = sub[0]["TON_ode"]
            i = int(np.argmax([x["TON_ode"] for x in sub]))
            kd1 = KD1 / fB; kd2 = rho * kd1 / (fB * C0); kdR = q * kd1 * fB
            Dc = cf.D_opt_decaying(fB, kd1, kd2, C0, kdR, fX=fB) if q > 0 else np.inf
            tc = cf.ton_inf_mixed(fB, kd1, kd2, C0, D=Dc, kdR=kdR, fX=fB) if q > 0 else np.nan
            dip = any(x["TON_ode"] < t0 * (1 - 1e-4) for x in sub[:i + 1])
            sign = cf.decaying_reservoir_helps(kdR, kd1 * fB, rho * 1.0) if q > 0 else True
            log(f"{rho:6.3g} {q:7.3g} {str(bool(sign)):>10s} {sub[i]['D']:12.4g} {Dc:10.4g} {sub[i]['TON_ode']:10.5g} {tc:12.5g} {sub[i]['TON_ode']/t0:8.3f} {str(dip):>5s} {max(abs(x['dev']) for x in sub):10.2e}")
    log("  (D* from a 22-point log grid, so it is only good to the grid spacing, 0.25 decade; the closed-form optimum is the refined value)")
    log(f"  worst deviation over {len(rows)} points: {max(abs(x['dev']) for x in rows):.2e}")

    # ---- c
    xrs = (0.0, 0.25, 0.5, 0.9, 1.0, 1.1, 2.0, 4.0)
    rows = pmap(job_c, [(r, x, K) for r in (10.0, 1e3) for x in xrs for K in (0.0, 10.0, 100.0, 1e3, 1e4)], NPROC)
    write_csv(os.path.join(OUT, "s4c_cross_deactivation.csv"), rows)
    log("\n(c) cross-deactivation X + R -> 2D: gain TON(K_R)/TON(0) vs k_x / (k_d2 fX/2); the closed-form threshold is 1")
    log(f"{'rho':>6s} {'kx/thr':>7s} | " + " ".join(f"K={K:<8g}" for K in (10.0, 100.0, 1e3, 1e4)) + " | closed form at K=1e3 | worst dev")
    for rho in (10.0, 1e3):
        for x in xrs:
            sub = [r for r in rows if r["rho"] == rho and r["xr"] == x]
            t0 = [r for r in sub if r["K_R"] == 0][0]["TON_ode"]
            g = [[r for r in sub if r["K_R"] == K][0]["TON_ode"] / t0 for K in (10.0, 100.0, 1e3, 1e4)]
            gc = [r for r in sub if r["K_R"] == 1e3][0]["TON_closed"] / [r for r in sub if r["K_R"] == 0][0]["TON_closed"]
            log(f"{rho:6.3g} {x:7.3g} | " + " ".join(f"{v:<10.4g}" for v in g) + f" | {gc:19.4g} | {max(abs(r['dev']) for r in sub):.1e}")
    log(f"  worst deviation over {len(rows)} points: {max(abs(r['dev']) for r in rows):.2e}")

    # ---- d
    lLs = np.arange(-2.5, 2.51, 0.5)
    rows = pmap(job_d, [(a, b, m, lL) for a in (0, 1) for b in (0, 1) for m in ("first", "mixed") for lL in lLs], NPROC)
    for a in (0, 1):
        for b in (0, 1):
            for m in ("first", "mixed"):
                sub = sorted([r for r in rows if r["a"] == a and r["b"] == b and r["mode"] == m], key=lambda r: r["log_L"])
                s = np.gradient(np.log([r["TON_ode"] for r in sub]), np.array([r["log_L"] for r in sub]) * np.log(10))
                for r, v in zip(sub, s):
                    r["slope"] = v
    write_csv(os.path.join(OUT, "s4d_ligand_ladder.csv"), rows)
    log("\n(d) selective reservoir: ligand ladder B0 <-> B1 <-> B2 (K1 [L]), turnover from B_a, first-order (and mixed) deactivation from B_b")
    log("    first-order death: d ln TON / d ln[L] = a - b exactly (composition rule, no parking term); mixed order adds the parking term")
    log(f"{'a':>2s} {'b':>2s} {'mode':>6s} | slope at log10[L] = -2, -1, 0, +1, +2 (ODE) | worst dev vs closed form")
    for a in (0, 1):
        for b in (0, 1):
            for m in ("first", "mixed"):
                sub = sorted([r for r in rows if r["a"] == a and r["b"] == b and r["mode"] == m], key=lambda r: r["log_L"])
                sl = [[r for r in sub if abs(r["log_L"] - v) < 1e-9][0]["slope"] for v in (-2, -1, 0, 1, 2)]
                log(f"{a:2d} {b:2d} {m:>6s} | " + " ".join(f"{v:+8.4f}" for v in sl) + f" | {max(abs(r['dev']) for r in sub):.1e}   (a - b = {a-b:+d})")
    dev1 = max(abs(r["slope"] - (r["a"] - r["b"])) for r in rows if r["mode"] == "first" and abs(r["log_L"]) <= 2.0)
    log(f"  first-order: max |slope - (a - b)| over the interior grid = {dev1:.2e} (finite-difference error)")
    log(f"  worst TON deviation over {len(rows)} points: {max(abs(r['dev']) for r in rows):.2e}")
    log.close()
