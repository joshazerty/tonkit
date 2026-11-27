"""T2 - size the corrections to the no-go result when branching changes in time.

Model (all first order in catalyst):
  A + S -> B (k1),  B -> A + P (k2)       B = resting state at high S
  A -> D (kdA)      [branching at A depends on S: substrate protects the catalyst]
  B -> D (kdB)      [branching at B independent of S]
  att <-> R (kon, koff), att = A or B      [pendant reservoir]
  B + P <-> BP (kpon, kpoff)               [product inhibition = pendant adduct whose depth grows with P]
  S -> waste (ks)                          [external clock: uncatalysed substrate loss]

Part 1  closed batch, finite S0, ks = 0 : P_inf for K_R in 0..100, fast/slow exchange, empty/full
        reservoir, with and without product inhibition. Prediction (QSS): c(P) = c0 - (kdA/k1) ln(S0/(S0-P))
        - (kdB/k2) P, i.e. P_inf independent of every reservoir and adduct.
Part 2  external clock (ks > 0, catalyst-limited): exact QSS quadrature, first-order formula
        dTON/TON = -lambda * tau_life, and ODE.
Part 3  poison generated on an external clock: TON(D) = TON(1) / sqrt(D) (closed form).
"""
import numpy as np
from scipy.integrate import quad
from scipy.optimize import brentq
import mpmath
from p1lib import integrate

# species: A B R BP S P D Wst
iA, iB, iR, iBP, iS, iP, iD = range(7)


def make_rhs(k1, k2, kdA, kdB, kon, koff, att, kpon=0.0, kpoff=1.0, ks=0.0):
    def rhs(t, y):
        A, B, R, BP, S, P, D = y
        r1 = k1 * A * S; r2 = k2 * B
        x = A if att == 'A' else B
        rr = kon * x - koff * R
        rp = kpon * B * P - kpoff * BP
        dA = -r1 + r2 - kdA * A - (rr if att == 'A' else 0.0)
        dB = r1 - r2 - kdB * B - (rr if att == 'B' else 0.0) - rp
        return [dA, dB, rr, rp, -r1 - ks * S, r2 - rp, kdA * A + kdB * B]
    return rhs


def P_inf_pred(S0, c0, k1, k2, kdA, kdB):
    f = lambda P: c0 - (kdA / k1) * np.log(S0 / (S0 - P)) - (kdB / k2) * P
    if f(S0 * (1 - 1e-15)) > 0:
        return S0
    return brentq(f, 0.0, S0 * (1 - 1e-15), xtol=1e-18, rtol=1e-14)


def run_P_inf(S0, c0, pars, K, kex, att, full=False, kp=(0.0, 1.0), ks=0.0):
    k1, k2, kdA, kdB = pars
    kon, koff = K * kex, kex
    rhs = make_rhs(k1, k2, kdA, kdB, kon, koff, att, kpon=kp[0], kpoff=kp[1], ks=ks)
    y0 = [0.0, 0.0, c0, 0.0, S0, 0.0, 0.0] if full else [c0, 0.0, 0.0, 0.0, S0, 0.0, 0.0]
    sol = integrate(rhs, y0, 1e14, live_idx=[iA, iB, iR, iBP], live_tol=1e-12)
    return sol.y[iP, -1] + sol.y[iBP, -1], sol   # product bound in BP counts as product


if __name__ == '__main__':
    # ---------------- Part 1: closed batch ----------------
    k1, k2, kdA, kdB = 1e3, 1.0, 0.1, 2e-4      # M-1 s-1, s-1
    S0 = 0.1
    pars = (k1, k2, kdA, kdB)
    print('Part 1 - closed batch, finite substrate (TON_inf at S0 alone would be '
          f'{1/(kdA/(k1*S0) + kdB/k2):.0f})')
    rows = []
    for c0 in (2e-5, 7e-5, 3e-4):
        Ppred = P_inf_pred(S0, c0, k1, k2, kdA, kdB)
        print(f'  c0 = {c0:.0e} M: predicted P_inf = {Ppred:.6e} (conversion {Ppred/S0:.3f})')
        base = None
        for att in ('B', 'A'):
            for kex in (1e3, 1.0, 1e-3):
                for full in (False, True):
                    for K in (0.0, 1.0, 10.0, 100.0):
                        if K == 0 and (kex != 1e3 or full or att == 'A'):
                            continue
                        P, _ = run_P_inf(S0, c0, pars, K, kex, att, full=(full and K > 0))
                        if K == 0:
                            base = P
                        dev = (P - Ppred) / Ppred
                        rows.append((c0, att, kex, full, K, P, dev))
        devs = [abs(r[-1]) for r in rows if r[0] == c0]
        dref = [abs(r[5] / base - 1) for r in rows if r[0] == c0]
        print(f'     ODE P_inf(K_R=0) = {base:.6e} (QSS prediction error {base/Ppred-1:+.1e}, c0/S0 = {c0/S0:.0e})')
        print(f'     37 reservoir variants: max |P_inf/P_inf(K_R=0) - 1| = {max(dref):.2e};  max |P_inf/P_pred - 1| = {max(devs):.2e}')
    # product inhibition (pendant BP adduct, K_P [P] up to ~ 1e2 at the end)
    print('  product inhibition (B + P <-> BP, K_P = 1e4 M-1):')
    for c0 in (2e-5, 7e-5, 3e-4):
        Ppred = P_inf_pred(S0, c0, k1, k2, kdA, kdB)
        for K in (0.0, 10.0):
            P, sol = run_P_inf(S0, c0, pars, K, 1e3, 'B', kp=(1e4 * 1.0, 1.0))
            t50 = sol.t[np.argmax(sol.y[iP] + sol.y[iBP] >= 0.5 * P)]
            print(f'     c0 {c0:.0e}, K_R {K:5.1f}: P_inf/P_pred - 1 = {(P - Ppred)/Ppred:+.2e}, t50 = {t50:.3g} s')

    # ---------------- Part 2: external clock (substrate decays uncatalysed) ----------------
    print('\nPart 2 - external clock: S decays with ks (catalyst-limited: c0 tiny)')
    k1, k2, kdA, kdB = 1e3, 1.0, 0.1, 0.0
    S0, c0 = 0.1, 1e-12
    def ton_quad(K, ks):
        # QSS per-live-catalyst rates with a fast reservoir on B: D(t) = 1 + K * fB(S(t))
        S = lambda t: S0 * np.exp(-ks * t)
        fB = lambda t: k1 * S(t) / (k1 * S(t) + k2)
        fA = lambda t: k2 / (k1 * S(t) + k2)
        D = lambda t: 1 + K * fB(t)
        r = lambda t: k2 * fB(t) / D(t)
        h = lambda t: kdA * fA(t) / D(t)
        H = lambda t: quad(h, 0, t, limit=400)[0]
        # integrate on a log-spaced grid to keep quad accurate
        tg = np.concatenate([[0], np.logspace(-3, 8, 4000)])
        hv = np.array([h(t) for t in tg]); rv = np.array([r(t) for t in tg])
        Hc = np.concatenate([[0], np.cumsum(0.5 * (hv[1:] + hv[:-1]) * np.diff(tg))])
        integrand = rv * np.exp(-Hc)
        return np.trapezoid(integrand, tg)
    for ks in (1e-6, 1e-5, 1e-4):
        out = []
        for K in (0.0, 10.0, 100.0):
            rhs = make_rhs(k1, k2, kdA, kdB, K * 1e3, 1e3, 'B', ks=ks)
            sol = integrate(rhs, [c0, 0, 0, 0, S0, 0, 0], 1e12, live_idx=[iA, iB, iR, iBP], live_tol=1e-12)
            ton_ode = sol.y[iP, -1] / c0
            ton_q = ton_quad(K, ks)
            ton0 = k1 * S0 / kdA                       # ks = 0 value (and K-independent)
            D0 = 1 + K * (k1 * S0 / (k1 * S0 + k2))
            tau = ton0 / (k2 * (k1 * S0 / (k1 * S0 + k2)) / D0)   # catalyst lifetime at t=0
            z = ks * tau                               # lambda * tau_life, lambda = d ln eps/dt = ks
            psi = (1 / z) * float(mpmath.exp(1 / z) * mpmath.e1(1 / z)) if z > 0 else 1.0
            out.append((K, ton_ode, ton_q, ton0 * psi, ton0 * (1 - z)))
        s = '; '.join(f'K_R={K:g}: ODE {a:.1f}, quad {b:.1f}, Psi {c:.1f}, 1st-order {d:.1f}' for K, a, b, c, d in out)
        print(f'  ks = {ks:.0e} s-1 (TON at ks=0: {k1*S0/kdA:.0f}) -> {s}')

    # ---------------- Part 3: poison generated on an external clock ----------------
    print('\nPart 3 - poison made at constant rate g, kills free catalyst: TON(D) = TON(1)/sqrt(D)')
    kP, kp, g = 1.0, 1e3, 1e-6        # s-1, M-1 s-1, M s-1
    def rhs_p(t, y, K, kex=1e3):
        X, R, Pz, P = y
        rr = K * kex * X - kex * R
        return [-rr - kp * Pz * X, rr, g, kP * X]
    ton1 = kP * np.sqrt(np.pi / (2 * kp * g))
    for K in (0.0, 3.0, 15.0, 99.0):
        sol = integrate(lambda t, y: rhs_p(t, y, K), [1e-12, 0, 0, 0], 1e9, live_idx=[0, 1], live_tol=1e-13)
        ton = sol.y[3, -1] / 1e-12
        print(f'  K_R = {K:4.0f}: ODE TON = {ton:.4f}; closed form TON(1)/sqrt(1+K_R) = {ton1/np.sqrt(1+K):.4f} '
              f'({ton/(ton1/np.sqrt(1+K))-1:+.1e})')
