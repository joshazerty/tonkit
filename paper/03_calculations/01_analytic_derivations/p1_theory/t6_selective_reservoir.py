"""T6 - selective reservoirs: additive orders in the productive and deactivation paths.

Ligand L in excess ([L] constant). Species: M (= ML_n, on-cycle resting state), M' (= ML_{n-1}, L-deficient),
MLp (= ML_{n+1}, the 'L2M-type' parking adduct).
  M  <-> M' + L        k_diss, k_ass [L]          K_diss = k_diss/k_ass  (M)
  M + L <-> MLp        k_add [L], k_rel           K_add  = k_add/k_rel   (M-1)
Turnover:  (i) from M (TDTS has n L)  or  (ii) from M' (TDTS has n-1 L)
Deactivation: (a) from M' (first order kd or second order kd2), (b) from M (kdB), (c) L-promoted M + L -> D (kdL)

Prediction (linear networks): d ln TON_inf / d ln[L] = n_L(TDTS) - n_L(TS_d)   (TS composition rule);
the resting-state and adduct compositions cancel.  With an n_d-th-order channel:
  d ln TON / d ln[L] = (a_p - a_d) + (n_d - n_p) * d ln D(L) / d ln[L],   D(L) = total live / deactivation-source pool.
"""
import numpy as np
from p1lib import integrate, ton_inf_mixed

kdiss, kass = 1.0e2, 1.0e6        # K_diss = 1e-4 M  (fast)
kadd, krel = 1.0e5, 1.0e3         # K_add = 1e2 M-1  (fast)
Kdiss, Kadd = kdiss / kass, kadd / krel


def ton_ode(L, turn='i', deact=('a1',), kP=1.0, kd=1e-2, kdB=1e-4, kdL=1e-2, kd2=0.0, c0=1e-3):
    def rhs(t, y):
        M, Mp, MLp, P, D = y
        r_diss = kdiss * M - kass * L * Mp
        r_add = kadd * L * M - krel * MLp
        dead_M = (kdB * M if 'b' in deact else 0.0) + (kdL * L * M if 'c' in deact else 0.0)
        dead_Mp = (kd * Mp if 'a1' in deact else 0.0) + (kd2 * Mp * Mp if 'a2' in deact else 0.0)
        prod = kP * (M if turn == 'i' else Mp)
        return [-r_diss - r_add - dead_M, r_diss - dead_Mp, r_add, prod, dead_M + dead_Mp]
    # start at ligand equilibrium
    w = np.array([1.0, Kdiss / L, Kadd * L]); w /= w.sum()
    sol = integrate(rhs, [c0 * w[0], c0 * w[1], c0 * w[2], 0.0, 0.0], 1e16, live_idx=[0, 1, 2], live_tol=1e-12)
    return sol.y[3, -1] / c0


def slope(fun, L, h=1e-3):
    return (np.log(fun(L * (1 + h))) - np.log(fun(L * (1 - h)))) / (np.log(1 + h) - np.log(1 - h))


if __name__ == '__main__':
    Ls = (1e-4, 1e-3, 1e-2, 1e-1)
    cases = [
        ('(i)+(a)  turnover from M, death from L-deficient M\'', dict(turn='i', deact=('a1',)),
         lambda L: 1.0),
        ('(i)+(b)  turnover and death both from M (adduct only costs time)', dict(turn='i', deact=('b',)),
         lambda L: 0.0),
        ('(ii)+(a) turnover and death both from M\' (M, MLp are reservoirs)', dict(turn='ii', deact=('a1',)),
         lambda L: 0.0),
        ('(i)+(c)  L-promoted death M + L -> D', dict(turn='i', deact=('c',)),
         lambda L: -1.0),
        ('(i)+(a)+(b) two channels: weighted slope', dict(turn='i', deact=('a1', 'b')),
         lambda L: (1e-2 * Kdiss / L) / (1e-2 * Kdiss / L + 1e-4)),
    ]
    worst = 0.0
    for name, kw, pred in cases:
        print(name)
        for L in Ls:
            s = slope(lambda x: ton_ode(x, **kw), L)
            worst = max(worst, abs(s - pred(L)))
            print(f'   [L] = {L:.0e} M: TON = {ton_ode(L, **kw):10.4g};  d ln TON/d ln[L] = {s:+.4f}  (rule {pred(L):+.4f})')
    # adduct depth does not matter in the linear case: vary K_add at fixed [L]
    print('Linear case (i)+(a): TON independent of the parking adduct (K_add 0 vs 1e2 M-1 at [L] = 1e-2 M):')

    t_with = ton_ode(1e-2, turn='i', deact=('a1',))
    kadd_save = kadd; kadd = 0.0
    t_without = ton_ode(1e-2, turn='i', deact=('a1',)); kadd = kadd_save
    print(f'   TON with adduct {t_with:.6g}, without {t_without:.6g}')

    # nonlinear: turnover from M', mixed 1st + 2nd order death from M' -> parking term
    print('\nNonlinear (ii)+(a1+a2): turnover and mixed-order death from M\'; M and MLp park catalyst')
    kd1n, kd2n, c0 = 1e-4, 1e3, 1e-3
    for L in Ls:
        Dl = 1 + L / Kdiss + Kadd * L**2 / Kdiss          # total live / [M']
        cf = ton_inf_mixed(1.0, kd1n, kd2n, c0, D=Dl)
        to = ton_ode(L, turn='ii', deact=('a1', 'a2'), kd=kd1n, kd2=kd2n)
        s = slope(lambda x: ton_ode(x, turn='ii', deact=('a1', 'a2'), kd=kd1n, kd2=kd2n), L)
        h = 1e-4
        sD = (np.log(1 + L*(1+h) / Kdiss + Kadd * (L*(1+h))**2 / Kdiss) - np.log(1 + L*(1-h) / Kdiss + Kadd * (L*(1-h))**2 / Kdiss)) / (np.log(1+h) - np.log(1-h))
        # local catalyst-order excess from the closed form: d ln TON/d ln D
        sG = (np.log(ton_inf_mixed(1.0, kd1n, kd2n, c0, D=Dl * (1 + h))) - np.log(ton_inf_mixed(1.0, kd1n, kd2n, c0, D=Dl * (1 - h)))) / (np.log(1+h) - np.log(1-h))
        worst = max(worst, abs(to / cf - 1))
        print(f'   [L] = {L:.0e}: D = {Dl:9.4g}; TON ODE {to:9.4g} vs closed form {cf:9.4g} ({to/cf-1:+.1e}); '
              f'slope {s:+.3f} = (n_d - n_p)_eff {sG:.3f} x d ln D/d ln[L] {sD:.3f} -> {sG*sD:+.3f}')
    print(f'\nWorst deviation (slopes: absolute; nonlinear TON: relative): {worst:.1e}')
