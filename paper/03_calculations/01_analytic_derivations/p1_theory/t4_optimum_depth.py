"""T4 - optimal reservoir depth over a horizon T; finite k_off (slow release); link to slow addition.

Reduced model (free pool X, first-order turnover kP X; deactivation kd1 X + kd2 X^2, d[X]/dt = -kd2 X^2 convention):
  dX/dt = -kon X + koff R - kd1 X - kd2 X^2,   dR/dt = kon X - koff R,   dP/dt = kP X
Dimensionless groups: beta = kd2 c0 T,  gamma = kd1 T.

Results checked here
 1. fast reservoir, pure 2nd order: TON(T; D) = kP D/(kd2 c0) ln(1 + beta/D^2);
    D* = x* sqrt(beta), x* = 0.50498 (root of (1+y) ln(1+y) = 2y, y = 1/x^2); needs beta > y* = 3.92;
    TON* = g* kP sqrt(T/(kd2 c0)), g* = 2x*/(1+x*^2) = 0.8047.  Checked with the explicit cycle model too.
 2. mixed order: D*(beta, gamma) from the closed form (stationarity), checked with ODE.
 3. slow release (kon = 0, all catalyst starts in R): exact Bessel closed form; optimum koff T.
 4. identity: slow release == slow addition with feed koff c0 exp(-koff t); constant feed P = (kP/kd2) ln cosh sqrt(beta).
 5. universal bound P(T) <= kP Xi*, Xi* = T/(2 kd2) (-kd1 + sqrt(kd1^2 + 4 kd2 c0/T)); efficiencies.
 6. map of TON(T) over (K_R, koff T) for a reversible reservoir with finite exchange, both start states.
"""
import numpy as np
from scipy.optimize import minimize_scalar, brentq
from p1lib import integrate, ton_T_mixed, xstar, slow_release_P, const_feed_P, dosing_bound_P

kP = 1.0
x_, y_ = xstar(); g_ = 2 * x_ / (1 + x_**2)


def res_rhs(kon, koff, kd1, kd2, feed=None):
    def rhs(t, y):
        X, R, P = y
        F = feed(t) if feed is not None else 0.0
        rr = kon * X - koff * R
        return [F - rr - kd1 * X - kd2 * X * X, rr, kP * X]
    return rhs


def P_T(kon, koff, kd1, kd2, c0, T, start='eq', feed=None):
    if feed is not None:
        y0 = [0.0, 0.0, 0.0]
    elif start == 'R':
        y0 = [0.0, c0, 0.0]
    elif start == 'X':
        y0 = [c0, 0.0, 0.0]
    else:                                   # reservoir at equilibrium
        K = kon / koff if koff > 0 else 0.0
        y0 = [c0 / (1 + K), c0 * K / (1 + K), 0.0]
    sol = integrate(res_rhs(kon, koff, kd1, kd2, feed), y0, T, method='LSODA')
    return sol.y[2, -1]


if __name__ == '__main__':
    worst = 0.0
    print(f'x* = {x_:.6f}, y* = 1/x*^2 = {y_:.5f}, g* = {g_:.5f}')
    # event-rate convention: d[X]/dt = -2 k_ev X^2  =>  kd2 = 2 k_ev
    print(f'event-rate convention (d[X]/dt = -2 k_ev X^2): D* = {x_*np.sqrt(2):.4f} sqrt(k_ev c0 T)')

    # ---------- 1. fast reservoir, pure second order ----------
    print('\n1. fast reservoir, pure 2nd order, c0 = 1e-3 M, kd2 = 10 M-1 s-1, T = 1e4 s (beta = 100)')
    c0, kd2, T = 1e-3, 10.0, 1e4
    beta = kd2 * c0 * T
    Dstar = x_ * np.sqrt(beta)
    Ds = np.array([1.0, 2.0, 0.8 * Dstar, Dstar, 1.25 * Dstar, 10.0, 20.0])
    for D in Ds:
        K = D - 1
        P = P_T(K * 1e4 / T * 1e2, 1e4 / T * 1e2, 0.0, kd2, c0, T)       # koff T = 1e6: fast exchange
        cf = ton_T_mixed(kP, 0.0, kd2, c0, T, D=D)
        worst = max(worst, abs(P / c0 / cf - 1))
        print(f'   D = {D:7.3f}: ODE TON(T) = {P/c0:9.3f}, closed form {cf:9.3f} ({P/c0/cf-1:+.1e})')
    # numerical optimum from the ODE itself
    f = lambda D: -P_T((D - 1) * 1e6 / T, 1e6 / T, 0.0, kd2, c0, T) / c0
    r = minimize_scalar(f, bounds=(1.0, 30.0), method='bounded', options={'xatol': 1e-5})
    print(f'   ODE optimum D = {r.x:.4f} vs x* sqrt(beta) = {Dstar:.4f}  ({r.x/Dstar-1:+.1e});'
          f' TON* ODE {-r.fun:.3f} vs g* kP sqrt(T/(kd2 c0)) = {g_*kP*np.sqrt(T/(kd2*c0)):.3f}')
    worst = max(worst, abs(r.x / Dstar - 1))

    # explicit-cycle check (A + S -> B, B -> A + P, 2B -> D2, reservoir on B)
    print('   explicit cycle (k1 S = 100, k2 = 1, src = att = B):')
    k1S, k2 = 100.0, 1.0; fB = k1S / (k1S + k2)
    def cyc(K, koff=1e3):
        def rhs(t, y):
            A, B, R, P = y
            rr = K * koff * B - koff * R
            return [-k1S * A + k2 * B, k1S * A - k2 * B - rr - kd2 * B * B, rr, k2 * B]
        return rhs
    for D in (1.0, Dstar / fB if False else None):
        pass
    for Dtarget in (1.0, Dstar, 3 * Dstar):
        K = (Dtarget - 1) / fB
        F = c0 / Dtarget
        sol = integrate(cyc(K), [F * (1 - fB), F * fB, F * K * fB, 0.0], T)
        cf = ton_T_mixed(k2 * fB, 0.0, kd2 * fB**2, c0, T, D=Dtarget)
        worst = max(worst, abs(sol.y[3, -1] / c0 / cf - 1))
        print(f'     D = {Dtarget:6.3f}: ODE {sol.y[3,-1]/c0:9.3f}, closed form {cf:9.3f} ({sol.y[3,-1]/c0/cf-1:+.1e})')

    # ---------- 2. mixed order, horizon ----------
    print('\n2. mixed order with horizon: D* from the closed form, checked by ODE optimisation (beta = 1e4)')
    T = 1e4; kd2 = 1e3; c0 = 1e-3          # beta = 1e4
    for gamma in (0.0, 0.3, 3.0, 30.0):
        kd1 = gamma / T
        fcf = lambda D: -ton_T_mixed(kP, kd1, kd2, c0, T, D=D)
        rc = minimize_scalar(fcf, bounds=(1.0, 500.0), method='bounded', options={'xatol': 1e-6})
        fo = lambda D: -P_T((D - 1) * 1e6 / T, 1e6 / T, kd1, kd2, c0, T) / c0
        ro = minimize_scalar(fo, bounds=(1.0, 500.0), method='bounded', options={'xatol': 1e-4})
        worst = max(worst, abs(ro.x / rc.x - 1))
        print(f'   gamma = kd1 T = {gamma:5.1f}: D* closed form {rc.x:8.3f}, ODE {ro.x:8.3f}; '
              f'TON* {-rc.fun:9.2f} (pure-2nd formula D* = {x_*np.sqrt(kd2*c0*T):.2f})')

    # ---------- 3. slow release (kon = 0) ----------
    print('\n3. slow release from a reservoir (kon = 0, start in R), pure 2nd order, beta = 100')
    c0, kd2, T = 1e-3, 10.0, 1e4
    for koffT in (0.3, 1.0, 2.5, 10.0, 100.0):
        koff = koffT / T
        Pode = P_T(0.0, koff, 0.0, kd2, c0, T, start='R')
        Pcf = slow_release_P(kP, kd2, c0, koff, T)
        worst = max(worst, abs(Pode / Pcf - 1))
        print(f'   koff T = {koffT:6.1f}: ODE TON(T) = {Pode/c0:9.4f}, Bessel closed form {Pcf/c0:9.4f} ({Pode/Pcf-1:+.1e})')
    zs = brentq(lambda z: np.expm1(z) - 2 * z, 0.5, 3.0)
    print(f'   QSS optimum: koff T = 2 z*, z* = {zs:.5f} (root of e^z - 1 = 2z) -> koff T = {2*zs:.4f}; '
          f'efficiency sqrt(2)(1-e^-z*)/sqrt(z*) = {np.sqrt(2)*(1-np.exp(-zs))/np.sqrt(zs):.4f}')
    for beta in (1e2, 1e4, 1e6):
        kd2b = beta / (c0 * T)
        r = minimize_scalar(lambda lk: -slow_release_P(kP, kd2b, c0, 10**lk / T, T), bounds=(-1, 2), method='bounded',
                            options={'xatol': 1e-8})
        eff = -r.fun / (kP * np.sqrt(c0 * T / kd2b))
        print(f'   beta = {beta:.0e}: exact optimum koff T = {10**r.x:.4f}, efficiency vs bound kP sqrt(c0 T/kd2) = {eff:.4f}')

    # ---------- 4. slow addition ----------
    print('\n4. slow addition: constant feed of c0 over [0, T]; identity with slow release')
    for beta in (1e2, 1e4):
        kd2b = beta / (c0 * T)
        Pode = P_T(0, 1, 0.0, kd2b, c0, T, feed=lambda t: c0 / T)
        Pcf = const_feed_P(kP, kd2b, c0, T)
        worst = max(worst, abs(Pode / Pcf - 1))
        bound = dosing_bound_P(kP, 0.0, kd2b, c0, T)
        print(f'   beta = {beta:.0e}: ODE {Pode/c0:9.3f}, closed form ln cosh {Pcf/c0:9.3f} ({Pode/Pcf-1:+.1e}); '
              f'efficiency {Pcf/bound:.4f}')
        koff = 2.5 / T
        Pfeed = P_T(0, 1, 0.0, kd2b, c0, T, feed=lambda t: koff * c0 * np.exp(-koff * t))
        Prel = P_T(0.0, koff, 0.0, kd2b, c0, T, start='R')
        print(f'      exponential feed vs slow-release reservoir (koff T = 2.5): {Pfeed/c0:.6f} vs {Prel/c0:.6f}')

    # ---------- 5. bound and efficiencies ----------
    print('\n5. efficiency = P(T) / bound,  bound = kP Xi*  (any dosing, dilution or reservoir; same metal)')
    c0, T = 1e-3, 1e4
    print('   beta     batch   fast-res(D*)   slow-release(opt)   const-feed')
    for beta in (10.0, 1e2, 1e3, 1e4, 1e6):
        kd2b = beta / (c0 * T)
        bound = dosing_bound_P(kP, 0.0, kd2b, c0, T)
        batch = ton_T_mixed(kP, 0.0, kd2b, c0, T, D=1.0) * c0
        Dst = max(1.0, x_ * np.sqrt(beta))
        fres = ton_T_mixed(kP, 0.0, kd2b, c0, T, D=Dst) * c0
        r = minimize_scalar(lambda lk: -slow_release_P(kP, kd2b, c0, 10**lk / T, T), bounds=(-2, 3), method='bounded')
        sr = -r.fun
        cf = const_feed_P(kP, kd2b, c0, T)
        print(f'   {beta:7.0e}  {batch/bound:6.3f}   {fres/bound:6.3f}         {sr/bound:6.3f}            {cf/bound:6.3f}')

    # ---------- 6. finite exchange map ----------
    print('\n6. reversible reservoir with finite exchange: best TON(T) over K_R for each koff T (beta = 1e4)')
    c0, T = 1e-3, 1e4; kd2b = 1e4 / (c0 * T)
    bound = dosing_bound_P(kP, 0.0, kd2b, c0, T)
    Ks = np.logspace(-1, 4, 41)
    rows = []
    for start in ('R', 'eq'):
        for koffT in (0.1, 1.0, 3.0, 10.0, 100.0, 1e3, 1e5):
            vals = [P_T(K * koffT / T, koffT / T, 0.0, kd2b, c0, T, start=start) / bound for K in Ks]
            i = int(np.argmax(vals))
            rows.append((start, koffT, Ks[i], vals[i], vals[0]))
            print(f'   start {start:2s}, koff T = {koffT:7.1f}: best K_R = {Ks[i]:9.2f}, efficiency {vals[i]:.3f}'
                  f'  (K_R = 0.1: {vals[0]:.3f})')
    print(f'\nWorst relative deviation in T4 checks: {worst:.1e}')
