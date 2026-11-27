"""P2 - Gillespie runs: the TON distribution is unchanged by a reservoir when deactivation is first
order (T1), and shifted when it is second order (contrast). Project 22, 2026-10-12.

Part A  independent molecules (tonkit.gillespie.ssa_linear), linear networks, first-order death.
        A1  T1 network (pendant reservoir R1 on C; chain R2-R3 on B) vs none, 5e5 molecules each;
            plus a time-dependent entry rate k_on(t) = 3 (1 + sin(t/3)) (thinning).
        A2  explicit cycle A + S -> B -> A + P, reservoir on att, death from src, K_R = 0 ... 1000,
            three (src, att) topologies, 2e5 molecules each. Exchange is SLOW (k_on = 1 s^-1, dwell
            in R = K_R s), to show that the theorem needs no fast pre-equilibrium.
        Tests: chi-square goodness of fit against the exact law (tonkit.markov), two-sample KS against
        K_R = 0, mean / sd / quantiles, mean lifetime vs exact and stretch factor.
Part B  interacting molecules (tonkit.gillespie.ssa_agents), second-order death 2B -> D2 (+ small
        first-order), K_R = 0 ... 100, 10 runs x 2000 molecules each; ODE TON_inf and the fast-reservoir
        closed form for comparison. Control: same engine, first-order death only.

Outputs (this folder): outputs/p2_gillespie.txt (log), p2_gillespie_summary.csv,
p2_gillespie_samples.npz, figs/p2_gillespie_distributions.{pdf,png}.
Rerun: python3 p2_gillespie_runs.py   (about 5-10 min; needs numpy, scipy, numba, matplotlib)
"""
import csv
import os
import sys
import time

import numpy as np
from scipy import stats

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "..", "..", "06_scripts", "tonkit"))
from tonkit import markov, ton_inf                      # noqa: E402
from tonkit import gillespie as g                       # noqa: E402
from tonkit import networks as nw                       # noqa: E402
from tonkit import closed_forms as cf                   # noqa: E402

OUT = os.path.join(HERE, "outputs"); FIG = os.path.join(HERE, "figs")
os.makedirs(OUT, exist_ok=True); os.makedirs(FIG, exist_ok=True)
LOG = open(os.path.join(OUT, "p2_gillespie.txt"), "w")
ROWS = []
SAMPLES = {}


def log(*a):
    s = " ".join(str(x) for x in a)
    print(s, flush=True); LOG.write(s + "\n"); LOG.flush()


def gof(N, p_exact, min_expected=20):
    """Chi-square goodness of fit of integer samples against an exact law (right tail pooled)."""
    m = len(p_exact)
    h = np.bincount(np.minimum(N, m - 1), minlength=m).astype(float)
    e = p_exact.copy(); e[-1] += max(0.0, 1 - e.sum()); e *= len(N)
    obs, exp_, ao, ae = [], [], 0.0, 0.0
    for o, x in zip(h[::-1], e[::-1]):
        ao += o; ae += x
        if ae >= min_expected:
            obs.append(ao); exp_.append(ae); ao = ae = 0.0
    if ae > 0:
        obs[-1] += ao; exp_[-1] += ae
    obs, exp_ = np.array(obs), np.array(exp_)
    chi2 = ((obs - exp_) ** 2 / exp_).sum()
    return chi2, len(obs) - 1, stats.chi2.sf(chi2, len(obs) - 1)


def describe(N):
    q = np.percentile(N, [10, 50, 90, 99])
    return N.mean(), N.std(), q


def row(part, case, K, nmol, N, t, exact_mean=None, ode=None, cform=None, chi2p=None, ksp=None,
        tau_exact=None, note=""):
    m, s, q = describe(N)
    ROWS.append(dict(part=part, case=case, K_R=K, n_molecules=nmol, mean_N=f"{m:.4f}",
                     se_N=f"{s/np.sqrt(len(N)):.4f}", sd_N=f"{s:.4f}", cv_N=f"{s/m:.4f}",
                     q10=f"{q[0]:.0f}", q50=f"{q[1]:.0f}", q90=f"{q[2]:.0f}", q99=f"{q[3]:.0f}",
                     exact_mean_N="" if exact_mean is None else f"{exact_mean:.4f}",
                     ode_TON_inf="" if ode is None else f"{ode:.4f}",
                     closed_form_TON="" if cform is None else f"{cform:.4f}",
                     gof_p_vs_exact="" if chi2p is None else f"{chi2p:.3f}",
                     ks_p_vs_K0="" if ksp is None else f"{ksp:.3f}",
                     mean_lifetime=f"{np.mean(t):.5g}",
                     exact_mean_lifetime="" if tau_exact is None else f"{tau_exact:.5g}", note=note))


t_start = time.time()
log("P2 Gillespie runs - project 22 - tonkit", "numba" if g.numba is not None else "(no numba)")
log("=" * 100)

# ============================================================================= Part A1
log("\nA1. T1 network: pendant reservoirs R1 on C (K1 = 6) and R2-R3 chain on B (K_B = 6); 5e5 molecules each")
ch0 = markov.linear_chain(nw.t1_network(False))
ch1 = markov.linear_chain(nw.t1_network(True))
p_exact = markov.N_distribution(ch0)
mu, tau0, tau1 = markov.mean_N(ch0), markov.mean_lifetime(ch0), markov.mean_lifetime(ch1)
NM = 500_000
o0 = g.ssa_linear(ch0, NM, seed=101)
o1 = g.ssa_linear(ch1, NM, seed=102)
o2 = g.ssa_linear(ch1, NM, seed=103, tdep={("C", "R1"): (lambda t: 3.0 * (1 + np.sin(t / 3.0)), 6.0)})
for lab, o, tau in (("no reservoir", o0, tau0), ("reservoirs", o1, tau1), ("reservoirs, k_on(t)", o2, None)):
    c2, dof, p = gof(o["N"], p_exact)
    ksp = None if o is o0 else stats.ks_2samp(o0["N"], o["N"]).pvalue
    m, s, q = describe(o["N"])
    log(f"  {lab:22s} <N> = {m:8.4f} +/- {s/np.sqrt(NM):.4f} (exact {mu:.4f}); sd {s:.3f}; "
        f"q10/50/90/99 = {q[0]:.0f}/{q[1]:.0f}/{q[2]:.0f}/{q[3]:.0f}; chi2 vs exact p = {p:.3f} (dof {dof})"
        + ("" if ksp is None else f"; KS vs no reservoir p = {ksp:.3f}"))
    log(f"  {'':22s} mean lifetime {o['t'].mean():.3f}" + ("" if tau is None else f" (exact {tau:.3f})"))
    row("A1", "t1_network " + lab, 6 if o is not o0 else 0, NM, o["N"], o["t"], exact_mean=mu, chi2p=p, ksp=ksp,
        tau_exact=tau)
ds = markov.dead_split(ch0)
log(f"  dead-end split D1/D2: exact {ds['D1']:.4f}/{ds['D2']:.4f}; SSA no res {np.mean(o0['dead']==ch0.idx('D1')):.4f}, "
    f"res {np.mean(o1['dead']==ch1.idx('D1')):.4f}, k_on(t) {np.mean(o2['dead']==ch1.idx('D1')):.4f}")
SAMPLES.update(A1_N0=o0["N"], A1_NR=o1["N"], A1_Nt=o2["N"], A1_t0=o0["t"], A1_tR=o1["t"], A1_p_exact=p_exact)

# ============================================================================= Part A2
log("\nA2. explicit cycle (k1 S = 100, k2 = 1), first-order death from src, reservoir on att, slow exchange "
    "(k_on = 1 s^-1); all molecules start in A; 2e5 molecules per point")
NM2 = 200_000
for src, att in (("B", "B"), ("A", "B"), ("B", "A")):
    fX = nw.cycle(src=src).meta["fX"]
    kd1 = 1e-2 / fX                     # exact <N> = kP/(kd1 fX) - 1/... ~ 99: geometric-like, broad
    base_N = None
    for K in (0.0, 10.0, 100.0, 1000.0):
        koff = 1.0 / K if K > 0 else 1.0
        # every molecule starts in A (same on-cycle state for every K_R, as in Theorem 1; an
        # equilibrium start would put part of the catalyst in R, i.e. in att, an O(1/TON) start effect)
        net = nw.cycle(src=src, att=att, K_R=K, koff=koff, kd1=kd1, start="A")
        ch = markov.linear_chain(net)
        pN = markov.N_distribution(ch)
        o = g.ssa_linear(ch, NM2, seed=int(1000 + K) + ord(src) + 7 * ord(att))
        c2, dof, p = gof(o["N"], pN)
        if K == 0:
            base_N, base_t, base_exact = o["N"], o["t"], pN
            ksp = None
            # check that the exact law itself is K-independent (theorem) for this topology
        else:
            ksp = stats.ks_2samp(base_N, o["N"]).pvalue
            dmax = np.abs(pN[:len(base_exact)] - base_exact[:len(pN)]).max()
        m, s, q = describe(o["N"])
        tau = markov.mean_lifetime(ch)
        log(f"  src {src} att {att} K_R {K:6g} (D = {net.meta['D']:7.2f}): <N> = {m:8.3f} +/- {s/np.sqrt(NM2):.3f} "
            f"(exact {markov.mean_N(ch):.3f}); sd {s:7.3f}; q50/q90/q99 = {q[1]:.0f}/{q[2]:.0f}/{q[3]:.0f}; "
            f"chi2 vs exact p = {p:.3f}" + ("" if ksp is None else f"; KS vs K_R=0 p = {ksp:.3f}; "
            f"max|P_K - P_0| exact = {dmax:.1e}") +
            f"; lifetime {o['t'].mean():.4g} (exact {tau:.4g}, x{o['t'].mean()/base_t.mean():.2f})")
        row("A2", f"cycle src {src} att {att}", K, NM2, o["N"], o["t"], exact_mean=markov.mean_N(ch), chi2p=p, ksp=ksp,
            tau_exact=tau, note=f"D = {net.meta['D']:.3f}, k_on = 1 s-1")
        if src == "B" and att == "B":
            SAMPLES[f"A2_BB_N_K{int(K)}"] = o["N"]; SAMPLES[f"A2_BB_t_K{int(K)}"] = o["t"]
            SAMPLES[f"A2_BB_D_K{int(K)}"] = np.array(net.meta["D"])

# ============================================================================= Part B
log("\nB. interacting molecules, death 2B -> D2 (consumption convention) + B -> D; reservoir on B; "
    "k_on = 1 s^-1; 10 runs x 2000 molecules per point")
fB = nw.cycle().meta["fB"]; kP = nw.cycle().meta["kP"]
c0, kd1B, rho = 1e-3, 1e-4, 30.0
kd2B = rho * kd1B / (fB * c0)          # rho = kd2 fB c0 / kd1 = 30: second order dominates at D = 1
NRUN, N0 = 10, 2000
tgrid = np.geomspace(1e0, 1e9, 91)
for order_lab, kd2 in (("second order (rho = 30)", kd2B), ("first-order control", 0.0)):
    log(f"  -- {order_lab}")
    for K in ((0.0, 3.0, 10.0, 30.0, 100.0) if kd2 > 0 else (0.0, 10.0, 100.0)):
        koff = 1.0 / K if K > 0 else 1.0
        net = nw.cycle(K_R=K, koff=koff, kd1=kd1B, kd2=kd2, c0=c0)
        t0 = time.time()
        runs = [g.ssa_agents(net, N0, seed=5000 + 31 * i + int(K), t_grid=tgrid) for i in range(NRUN)]
        N = np.concatenate([r["N"] for r in runs]); tt = np.concatenate([r["t"] for r in runs])
        run_means = np.array([r["N"].mean() for r in runs])
        se_run = run_means.std(ddof=1) / np.sqrt(NRUN)
        ode = ton_inf(net).TON
        cform = cf.ton_inf_mixed(kP, kd1B, kd2, c0, D=net.meta["D"], fX=fB) if kd2 > 0 else kP / (kd1B * fB)
        m, s, q = describe(N)
        extra = ""
        chi2p = None
        if kd2 == 0:
            ch = markov.linear_chain(net)
            _, _, chi2p = gof(np.rint(N).astype(int), markov.N_distribution(ch))
            extra = f"; chi2 vs exact p = {chi2p:.3f}"
        log(f"     K_R {K:5g} (D = {net.meta['D']:6.2f}): SSA TON = {m:9.2f} +/- {se_run:.2f} (run-to-run SE); "
            f"ODE {ode:9.2f} ({m/ode-1:+.2%}); fast-reservoir closed form {cform:9.2f}; sd(N) {s:8.1f}, CV {s/m:.3f}; "
            f"q10/50/90 = {q[0]:.0f}/{q[1]:.0f}/{q[2]:.0f}{extra}  [{sum(r['events'] for r in runs):.2e} events, "
            f"{time.time()-t0:.0f} s]")
        row("B", f"agents {order_lab}", K, NRUN * N0, N, tt, ode=ode, cform=cform, chi2p=chi2p,
            exact_mean=(markov.mean_N(markov.linear_chain(net)) if kd2 == 0 else None),
            note=f"run-to-run SE {se_run:.3f}; D = {net.meta['D']:.3f}")
        key = "B2" if kd2 > 0 else "B1"
        SAMPLES[f"{key}_N_K{int(K)}"] = N
        SAMPLES[f"{key}_D_K{int(K)}"] = np.array(net.meta["D"])
        SAMPLES[f"{key}_ode_K{int(K)}"] = np.array(ode)
        SAMPLES[f"{key}_cf_K{int(K)}"] = np.array(cform)
        SAMPLES[f"{key}_TONt_K{int(K)}"] = np.mean([r["TON"] for r in runs], axis=0)
SAMPLES["B_tgrid"] = tgrid

with open(os.path.join(HERE, "p2_gillespie_summary.csv"), "w", newline="") as fh:
    w = csv.DictWriter(fh, fieldnames=list(ROWS[0].keys()))
    w.writeheader(); w.writerows(ROWS)
np.savez_compressed(os.path.join(HERE, "p2_gillespie_samples.npz"), **SAMPLES)
log(f"\ndone in {time.time() - t_start:.0f} s")
