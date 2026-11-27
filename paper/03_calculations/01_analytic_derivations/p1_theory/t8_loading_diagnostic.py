"""T8 - loading diagnostic: s = d ln TON_inf / d ln c0 = -(n_d - n_p), its exactness conditions and biases.

1. slope by model class (catalyst-limited, fast pre-equilibria): ODE vs closed forms
     first order 0 | mixed s(u) = -1 + u/((1+u) ln(1+u)), u = kd2 fX c0/(kd1 D) | dimeric resting state -> -1/2 |
     bimetallic turnover +1
2. dilution test: reservoir gain G(D) = TON_inf(c0/D)/TON_inf(c0) (from the correspondence), checked with a reservoir ODE
3. conversion (substrate-cap) bias with first-order deactivation: s_app = eps_mean/eps_end - 1;
     deactivation competing with substrate binding: s_app = -1 - (1-X) ln(1-X)/X  (X = final conversion)
4. fixed-horizon TON(T): first order -> s_T = 0 exactly; pure 2nd order s_T = -1 + beta/((1+beta) ln(1+beta))
5. secant inversion for two loadings (mixed order) - illustration on Nascimento & Fogg 2019 numbers
"""
import numpy as np
from scipy.optimize import brentq
from p1lib import integrate, ton_inf_mixed

kP = 1.0


def slope_num(f, c0, h=1e-3):
    return (np.log(f(c0 * (1 + h))) - np.log(f(c0 * (1 - h)))) / (np.log(1 + h) - np.log(1 - h))


def ton_res_ode(c0, kd1, kd2, K=0.0, koff=1e3):
    def rhs(t, y):
        X, R, P = y
        rr = K * koff * X - koff * R
        return [-rr - kd1 * X - kd2 * X * X, rr, kP * X]
    D = 1 + K
    sol = integrate(rhs, [c0 / D, c0 * K / D, 0.0], 1e16, live_idx=[0, 1], live_tol=1e-13)
    return sol.y[2, -1] / c0


if __name__ == '__main__':
    worst = 0.0
    kd1, kd2 = 1e-4, 1.0
    print('1. local loading slope s = d ln TON_inf/d ln c0 (mixed order, D = 1); c* = kd1/kd2 = 1e-4 M')
    for c0 in (1e-6, 1e-5, 1e-4, 1e-3, 1e-2):
        u = kd2 * c0 / kd1
        s_pred = -1 + u / ((1 + u) * np.log1p(u))
        s_ode = slope_num(lambda c: ton_res_ode(c, kd1, kd2), c0)
        worst = max(worst, abs(s_ode - s_pred))
        print(f'   c0 = {c0:.0e} (u = {u:7.3g}): s ODE {s_ode:+.4f}, closed form {s_pred:+.4f}')
    # dimeric resting state and bimetallic turnover
    def dimer_ton(c0, Kd=1e5, kd1_=1e-9, kd2_=10.0):
        kr = 1e3; kf = Kd * kr
        def rhs(t, y):
            X, X2, P = y
            rd = kf * X * X - kr * X2
            return [-2 * rd - kd1_ * X - kd2_ * X * X, rd, kP * X]
        X0 = (-1 + np.sqrt(1 + 8 * Kd * c0)) / (4 * Kd)
        sol = integrate(rhs, [X0, Kd * X0**2, 0], 1e18, live_idx=[0, 1], live_tol=1e-13)
        return sol.y[2, -1] / c0
    print(f'   dimeric resting state (K_dim 1e5 M-1, kd1 -> 0): s at c0 = 1e-1 M: {slope_num(dimer_ton, 1e-1, 1e-2):+.3f} (limit -1/2)')
    def bimet_ton(c0, kP2=1e3, kd=1e-3):
        def rhs(t, y):
            X, P = y
            return [-kd * X, kP2 * X * X]
        sol = integrate(rhs, [c0, 0], 1e16, live_idx=[0], live_tol=1e-13)
        return sol.y[1, -1] / c0
    print(f'   bimetallic turnover (n_p = 2, n_d = 1): s = {slope_num(bimet_ton, 1e-3):+.4f} (rule +1)')

    print('\n2. dilution test: G(D) from two loadings vs reservoir ODE at c0 = 1e-3 M')
    c0 = 1e-3
    for K in (1.0, 9.0, 99.0):
        D = 1 + K
        G_dil = ton_res_ode(c0 / D, kd1, kd2) / ton_res_ode(c0, kd1, kd2)
        G_res = ton_res_ode(c0, kd1, kd2, K=K) / ton_res_ode(c0, kd1, kd2)
        worst = max(worst, abs(G_dil / G_res - 1))
        print(f'   D = {D:5.0f}: TON(c0/D)/TON(c0) = {G_dil:.5f};  reservoir gain (ODE) = {G_res:.5f}')

    print('\n3. conversion bias, first-order deactivation, closed batch (A + S -> B, B -> A + P)')
    k1, k2, S0 = 1e3, 1.0, 0.1
    def batch_P(c0, kdA, kdB):
        def rhs(t, y):
            A, B, S, P = y
            r1 = k1 * A * S; r2 = k2 * B
            return [-r1 + r2 - kdA * A, r1 - r2 - kdB * B, -r1, r2]
        sol = integrate(rhs, [c0, 0, S0, 0], 1e15, live_idx=[0, 1], live_tol=1e-12)
        return sol.y[3, -1]
    print('   deactivation from A (competes with substrate binding; eps = kdA/(k1 S)):')
    kdA = 0.1
    for X_target in (0.05, 0.2, 0.5, 0.8, 0.95):
        c0 = -np.log(1 - X_target) * kdA / k1          # P_inf = S0 (1 - exp(-k1 c0/kdA))
        f = lambda c: batch_P(c, kdA, 0.0) / c
        s_ode = slope_num(f, c0)
        Xc = batch_P(c0, kdA, 0.0) / S0
        s_pred = -1 - (1 - Xc) * np.log(1 - Xc) / Xc
        worst = max(worst, abs(s_ode - s_pred))
        print(f'     final conversion {Xc:.3f}: apparent slope ODE {s_ode:+.4f}, formula {s_pred:+.4f} (true n_d - n_p = 0)')
    print('   deactivation from B (eps = kdB/k2, independent of S): no bias until the substrate cap')
    kdB = 1e-3
    for c0 in (1e-5, 5e-5, 9e-5):
        f = lambda c: batch_P(c, 0.0, kdB) / c
        Xc = batch_P(c0, 0.0, kdB) / S0
        print(f'     c0 = {c0:.0e}: conversion {Xc:.3f}, apparent slope {slope_num(f, c0):+.4f}')

    print('\n4. fixed-horizon TON(T)')
    T = 1e4
    def tonT(c0, kd1_, kd2_):
        def rhs(t, y):
            X, P = y
            return [-kd1_ * X - kd2_ * X * X, kP * X]
        return integrate(rhs, [c0, 0], T).y[1, -1] / c0
    print(f'   first order: s_T = {slope_num(lambda c: tonT(c, 1e-4, 0.0), 1e-3):+.2e} (exactly 0)')
    for beta in (1.0, 10.0, 1e3):
        c0 = beta / (1.0 * T)
        s_pred = -1 + beta / ((1 + beta) * np.log1p(beta))
        s_ode = slope_num(lambda c: tonT(c, 0.0, 1.0), c0)
        worst = max(worst, abs(s_ode - s_pred))
        print(f'   pure 2nd order, beta = {beta:g}: s_T ODE {s_ode:+.4f}, closed form {s_pred:+.4f}')

    print('\n5. secant inversion (mixed order): TON(c_hi)/TON(c_lo) with r = c_hi/c_lo gives u_lo = c_lo/c*')
    def invert(ratio, r):
        return brentq(lambda u: np.log1p(r * u) / (r * np.log1p(u)) - ratio, 1e-9, 1e9)
    ratio, r = 6500 / 27800, 50.0
    u1 = invert(ratio, r)
    rho50 = r * u1
    print(f'   Nascimento & Fogg 2019, nG(C1), 1 vs 50 ppm: secant slope {np.log(ratio)/np.log(r):+.3f}; '
          f'u(1 ppm) = {u1:.3f} -> c* ~ {1/u1:.1f} ppm; at 50 ppm rho = {rho50:.2f}, '
          f'max reservoir gain rho/ln(1+rho) = {rho50/np.log1p(rho50):.2f}')
    print('   CAUTION: valid only if both runs are catalyst-limited; TON 6500 at 50 ppm is ~33 % conversion '
          '(per styrene) and nG\'s 19 600 at 50 ppm ~98 %: check TON definition and conversions in P3.')
    print(f'\nWorst deviation (absolute in slopes, relative in gains): {worst:.1e}')
