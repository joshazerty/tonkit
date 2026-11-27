"""T3 - order rule: general form and closed forms, checked against full mechanistic ODEs.

Full model (catalyst-limited: S held constant, so TON_inf is set by catalyst death alone):
  A + S -> B (k1 S),  B -> A + P (k2)               free pool = A + B, QSS fractions fA, fB
  source X in {A, B}: X -> D (kd1),  2X -> D2 (d[X]/dt = -kd2 X^2)
  reservoir on att in {A, B}: att <-> R (kon, koff), K_R = kon/koff, depth D = 1 + K_R f_att
  reservoir decay R -> D (kdR);  cross X + R -> 2D (event rate kx X R)

(a) correspondence  P_res(t; c0, D) = D * P(t/D; c0/D, 1)      (exact for a fast reservoir)
(b) mixed order     TON_inf = kP D/(kap c0) ln(1 + kap c0/(D a)), kap = kd2 fX^2 + 2 kx fX (D-1),
                    a = kd1 fX + kdR (D-1), kP = k2 fB
(c) decaying reservoir: optimum D* ~ 0.505 sqrt(kd2 c0/kdR) (kd1 -> 0)
(d) cross-deactivation: reservoir helps iff kx < kd2/2 (fX = 1)
(e) dimeric reservoir 2X <-> X2: closed form, slope d ln TON/d ln c0 -> -1/2
(f) dimeric reservoir + first-order deactivation: TON_inf = kP/kd1 for every K_dim (no-go holds)
(g) bimetallic turnover (n_p = 2, n_d = 1): TON_inf = (kP/kd1) c0/(2D)  -> a reservoir costs TON
"""
import numpy as np
from scipy.optimize import minimize_scalar, brentq
from p1lib import integrate, ton_inf_mixed, xstar

k1S, k2 = 100.0, 1.0
fA, fB = k2 / (k1S + k2), k1S / (k1S + k2)


def full_rhs(kd1, kd2, src, att, K, koff, kdR=0.0, kx=0.0):
    kon = K * koff
    def rhs(t, y):
        A, B, R, P, D = y
        X = A if src == 'A' else B
        a_ = A if att == 'A' else B
        rr = kon * a_ - koff * R
        dead1 = kd1 * X; dead2 = kd2 * X * X; cross = kx * X * R; decR = kdR * R
        dA = -k1S * A + k2 * B - (rr if att == 'A' else 0) - ((dead1 + dead2 + cross) if src == 'A' else 0)
        dB = k1S * A - k2 * B - (rr if att == 'B' else 0) - ((dead1 + dead2 + cross) if src == 'B' else 0)
        dR = rr - decR - cross
        return [dA, dB, dR, k2 * B, dead1 + dead2 + 2 * cross + decR]
    return rhs


def y0_eq(c0, K, att):
    """start with the free pool at QSS and the reservoir at equilibrium"""
    fatt = fA if att == 'A' else fB
    D = 1 + K * fatt
    F = c0 / D
    return [F * fA, F * fB, F * K * fatt, 0.0, 0.0], D


def ton_ode(kd1, kd2, src, att, K, c0, koff=1e3, kdR=0.0, kx=0.0, t_end=1e13):
    y0, D = y0_eq(c0, K, att)
    sol = integrate(full_rhs(kd1, kd2, src, att, K, koff, kdR, kx), y0, t_end, live_idx=[0, 1, 2], live_tol=1e-13)
    return sol.y[3, -1] / c0, D


def pf(x):
    return f'{x:.4g}'


if __name__ == '__main__':
    kd1 = 1e-5          # first-order death; TON ceiling kP/kd1 ~ 1e5 keeps every grid point at TON >> 1
    worst = 0.0
    # ---------------- (b) mixed order, grid ----------------
    print('(b) mixed order k_d1 + k_d2, TON_inf: closed form vs full ODE')
    for src, att in (('B', 'B'), ('A', 'B'), ('B', 'A')):
        fX = fA if src == 'A' else fB
        for rho in (0.1, 10.0, 1e3):
            c0 = 1e-3
            kd2 = rho * kd1 / (fX * c0)          # rho = kd2 fX c0 / kd1 (second-order share at D = 1)
            line = []
            for K in (0.0, 1.0, 10.0, 100.0, 1000.0):
                ton, D = ton_ode(kd1, kd2, src, att, K, c0)
                cf = ton_inf_mixed(k2 * fB, kd1, kd2, c0, D=D, fX=fX)
                err = ton / cf - 1; worst = max(worst, abs(err))
                line.append(f'K={K:g}: {ton:.4g} ({err:+.1e})')
            G = ton_ode(kd1, kd2, src, att, 1000.0, c0)[0] / ton_ode(kd1, kd2, src, att, 0.0, c0)[0]
            print(f'  src {src}, att {att}, rho {rho:g}: ' + '; '.join(line) + f'  | gain(K=1000) = {G:.3g}')
    print(f'  ceiling check: TON -> kP/(kd1 fX) as D -> inf; kP/kd1 = {k2*fB/kd1:.4g}')
    print('  low-TON regime (kd1 = 1e-3, rho = 1e3, src B, att A): closed-form error is O(1/TON):')
    for K in (100.0, 1000.0):
        c0 = 1e-3; kd2l = 1e3 * 1e-3 / (fB * c0)
        ton, D = ton_ode(1e-3, kd2l, 'B', 'A', K, c0)
        cf = ton_inf_mixed(k2 * fB, 1e-3, kd2l, c0, D=D, fX=fB)
        print(f'     K_R = {K:g}: TON = {ton:.4g}, error {ton/cf-1:+.1e}  (not counted in the 1 % gate)')

    # ---------------- (a) correspondence ----------------
    print('\n(a) correspondence P_res(t; c0, D) = D P(t/D; c0/D): full ODE, src = att = B, rho = 100')
    c0 = 1e-3; kd2 = 100 * kd1 / (fB * c0)
    for K in (3.0, 30.0):
        y0, D = y0_eq(c0, K, 'B')
        ts = np.array([1e1, 1e2, 1e3, 1e4, 1e5, 1e6])
        s_res = integrate(full_rhs(kd1, kd2, 'B', 'B', K, 1e3), y0, ts[-1] * 1.0001, t_eval=ts)
        y0d, _ = y0_eq(c0 / D, 0.0, 'B')
        s_dil = integrate(full_rhs(kd1, kd2, 'B', 'B', 0.0, 1e3), y0d, ts[-1] / D * 1.0001, t_eval=ts / D)
        rel = s_res.y[3] / (D * s_dil.y[3]) - 1
        worst = max(worst, np.abs(rel).max())
        print(f'  K_R = {K:g} (D = {D:.3f}): max |P_res(t)/(D P_dil(t/D)) - 1| over t = 1e1..1e6 s: {np.abs(rel).max():.1e}')

    # ---------------- (c) decaying reservoir ----------------
    print('\n(c) reservoir that decomposes (R -> D, kdR); src = att = B')
    c0 = 1e-3; kd1c = 1e-6; kd2 = 10.0; kdR = 1e-4          # kd2 c0 / kdR = 100
    f = lambda D: -ton_inf_mixed(k2 * fB, kd1c, kd2, c0, D=D, kdR=kdR, fX=fB)
    res = minimize_scalar(f, bounds=(1.0001, 1e3), method='bounded', options={'xatol': 1e-8})
    Dopt = res.x; x_, _ = xstar()
    print(f'  interior optimum D* = {Dopt:.3f}; approximation 0.505 sqrt(kd2 fB^2 c0/kdR) - 1/2 = '
          f'{x_*np.sqrt(kd2*fB**2*c0/kdR)-0.5:.3f}')
    for D in (1.0, 0.5 * Dopt, Dopt, 2 * Dopt):
        K = (D - 1) / fB
        ton, _ = ton_ode(kd1c, kd2, 'B', 'B', K, c0, kdR=kdR)
        cf = ton_inf_mixed(k2 * fB, kd1c, kd2, c0, D=D, kdR=kdR, fX=fB)
        worst = max(worst, abs(ton / cf - 1))
        print(f'   D = {D:7.3f}: ODE {ton:.5g}, closed form {cf:.5g} ({ton/cf-1:+.1e})')
    print(f'   -> here TON(D*) < TON(1): the reservoir decays too fast to pay (test 0.805 sqrt(kd2 c0/kdR) = '
          f'{0.8047*np.sqrt(kd2*fB**2*c0/kdR):.2f} vs ln(1 + kd2 c0/kd1) = {np.log1p(kd2*fB*c0/kd1c):.2f})')
    kdR2 = 1e-7
    res2 = minimize_scalar(lambda D: -ton_inf_mixed(k2 * fB, kd1c, kd2, c0, D=D, kdR=kdR2, fX=fB),
                           bounds=(1.0001, 1e4), method='bounded', options={'xatol': 1e-8})
    D2 = res2.x
    t1_ = ton_inf_mixed(k2 * fB, kd1c, kd2, c0, D=1.0, kdR=kdR2, fX=fB)
    print(f'   kdR = {kdR2:g}: D* = {D2:.2f} (approx 0.505 sqrt(beta_R) - 1/2 = {x_*np.sqrt(kd2*fB**2*c0/kdR2)-0.5:.2f}); '
          f'TON(D*)/TON(1) = {-res2.fun/t1_:.2f} (approx 0.805 sqrt(beta_R)/ln(1+rho) = '
          f'{0.8047*np.sqrt(kd2*fB**2*c0/kdR2)/np.log1p(kd2*fB*c0/kd1c):.2f})')
    for D in (1.0, D2):
        K = (D - 1) / fB
        ton, _ = ton_ode(kd1c, kd2, 'B', 'B', K, c0, kdR=kdR2)
        cf = ton_inf_mixed(k2 * fB, kd1c, kd2, c0, D=D, kdR=kdR2, fX=fB)
        worst = max(worst, abs(ton / cf - 1))
        print(f'   D = {D:7.2f}: ODE {ton:.5g}, closed form {cf:.5g} ({ton/cf-1:+.1e})')
    # initial-benefit condition kdR/kd1 < (1+rho) ln(1+rho)/rho - 1
    for rho in (1.0, 100.0):
        thr = (1 + rho) * np.log1p(rho) / rho - 1
        print(f'   rho = {rho:g}: a decaying reservoir helps at small depth iff kdR/(kd1 fX) < {thr:.3f}')

    # ---------------- (d) cross-deactivation ----------------
    print('\n(d) cross-deactivation X + R -> 2D (event constant kx); src = att = B')
    c0 = 1e-3; kd2 = 1e2 * kd1 / (fB * c0)
    for ratio in (0.0, 0.25, 0.5, 0.75):
        kx = ratio * kd2 * fB      # threshold in these units: kx = kd2 fB / 2 (fX = fB)
        out = []
        for K in (0.0, 10.0, 100.0, 1000.0):
            ton, D = ton_ode(kd1, kd2, 'B', 'B', K, c0, kx=kx)
            cf = ton_inf_mixed(k2 * fB, kd1, kd2, c0, D=D, kx=kx, fX=fB)
            worst = max(worst, abs(ton / cf - 1))
            out.append(f'{ton:.4g} ({ton/cf-1:+.0e})')
        print(f'  kx/(kd2 fX) = {ratio:4.2f}: TON at K_R = 0, 10, 100, 1000 -> ' + ', '.join(out))

    # ---------------- (e,f) dimeric reservoir ----------------
    print('\n(e) dimeric reservoir 2X <-> X2 (K_dim, M-1), turnover kP X, deactivation kd1 X + kd2 X^2')
    kP = 1.0
    def dimer_rhs(kd1_, kd2_, Kd, kr=1e3):
        kf = Kd * kr                              # X2 formation event rate kf X^2, dissociation kr X2
        def rhs(t, y):
            X, X2, P, D = y
            rd = kf * X * X - kr * X2
            return [-2 * rd - kd1_ * X - kd2_ * X * X, rd, kP * X, kd1_ * X + kd2_ * X * X]
        return rhs
    def dimer_cf(kd1_, kd2_, Kd, c0):
        X0 = (-1 + np.sqrt(1 + 8 * Kd * c0)) / (4 * Kd) if Kd > 0 else c0
        return kP / c0 * (4 * Kd / kd2_ * X0 + (1 / kd2_) * (1 - 4 * Kd * kd1_ / kd2_) * np.log1p(kd2_ * X0 / kd1_))
    def dimer_ode(kd1_, kd2_, Kd, c0):
        X0 = (-1 + np.sqrt(1 + 8 * Kd * c0)) / (4 * Kd) if Kd > 0 else c0
        sol = integrate(dimer_rhs(kd1_, kd2_, Kd), [X0, Kd * X0**2, 0, 0], 1e14, live_idx=[0, 1], live_tol=1e-13)
        return sol.y[2, -1] / c0
    kd2e = 10.0; Kd = 1e5
    cs = np.array([1e-4, 1e-3, 1e-2])
    tons = []
    for c0 in cs:
        t_o = dimer_ode(kd1, kd2e, Kd, c0); t_c = dimer_cf(kd1, kd2e, Kd, c0); tons.append(t_c)
        worst = max(worst, abs(t_o / t_c - 1))
        print(f'  c0 = {c0:.0e}: ODE {t_o:.5g}, closed form {t_c:.5g} ({t_o/t_c-1:+.1e})')
    sl = np.diff(np.log([dimer_cf(1e-12, kd2e, Kd, c) for c in (1e-1, 1e0)]))[0] / np.log(10)
    print(f'  local slope d ln TON/d ln c0 at c0 = 0.1-1 M with kd1 -> 0: {sl:.3f} (limit -1/2)')
    print('(f) dimeric reservoir with first-order deactivation only (no-go must hold):')
    for Kd in (0.0, 1e3, 1e6):
        def rhs1(t, y, Kd=Kd, kr=1e3):
            X, X2, P, D = y
            rd = Kd * kr * X * X - kr * X2
            return [-2 * rd - kd1 * X, rd, kP * X, kd1 * X]
        c0 = 1e-3
        X0 = (-1 + np.sqrt(1 + 8 * Kd * c0)) / (4 * Kd) if Kd > 0 else c0
        sol = integrate(rhs1, [X0, Kd * X0**2, 0, 0], 1e14, live_idx=[0, 1], live_tol=1e-13)
        ton = sol.y[2, -1] / c0; worst = max(worst, abs(ton / (kP / kd1) - 1))
        print(f'  K_dim = {Kd:g} M-1 (dimer fraction at t=0: {2*Kd*X0**2/c0:.3f}): TON = {ton:.6g} (kP/kd1 = {kP/kd1:g})')

    # ---------------- (g) n_p = 2, n_d = 1 ----------------
    print('\n(g) bimetallic turnover 2X -> 2X + P (rate kP2 X^2), first-order death: gain = 1/D')
    kP2 = 1e3
    for K in (0.0, 9.0):
        def rhs_g(t, y, K=K, koff=1e3):
            X, R, P, D = y
            rr = K * koff * X - koff * R
            return [-rr - kd1 * X, rr, kP2 * X * X, kd1 * X]
        c0 = 1e-3; D = 1 + K
        sol = integrate(rhs_g, [c0 / D, c0 * K / D, 0, 0], 1e14, live_idx=[0, 1], live_tol=1e-13)
        ton = sol.y[2, -1] / c0; cf = kP2 / kd1 * c0 / (2 * D)
        worst = max(worst, abs(ton / cf - 1))
        print(f'  K_R = {K:g}: ODE {ton:.5g}, closed form (kP2/kd1) c0/(2D) = {cf:.5g}')
    print(f'\nWorst relative deviation, closed form vs full ODE, all T3 checks: {worst:.1e}')
