"""T5 - reservoir vs dilution vs slow addition, for TON per metal, product per batch and time.

Reduced model: free pool X, turnover kP X, deactivation kd1 X + kd2 X^2. Metal budget c0, horizon T.
Groups: beta = kd2 c0 T (second-order deaths possible within T at full loading), gamma = kd1 T, rho = beta/gamma.
Normalisations: theta = TON/(kP T) (TON per metal as a fraction of the horizon maximum),
                Pn = P kd2/kP (product per batch in units of kP/kd2).

Strategies (metal m <= c0):  batch at m (dilution if m < c0) | fast reservoir depth D | slow-release
reservoir (kon = 0, rate koff) | constant slow addition over [0, T] | bound (Cauchy-Schwarz).

Outputs: Pareto data, time-to-target, regime map (CSV) and draft plots (PNG) for checking.
"""
import numpy as np
from scipy.optimize import minimize_scalar, brentq
from p1lib import integrate, ton_T_mixed, xstar, slow_release_P, const_feed_P, dosing_bound_P
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

kP = 1.0
x_, y_ = xstar(); g_ = 2 * x_ / (1 + x_**2)


def P_feed_ode(kd1, kd2, m, T, profile='const', koff=None):
    def rhs(t, y):
        X, P = y
        F = m / T if profile == 'const' else koff * m * np.exp(-koff * t)
        return [F - kd1 * X - kd2 * X * X, kP * X]
    return integrate(rhs, [0.0, 0.0], T).y[1, -1]


def best_fast_res(kd1, kd2, m, T):
    f = lambda lD: -ton_T_mixed(kP, kd1, kd2, m, T, D=10**lD)
    r = minimize_scalar(f, bounds=(0.0, 6.0), method='bounded', options={'xatol': 1e-7})
    D = 10**r.x
    P1 = ton_T_mixed(kP, kd1, kd2, m, T, D=1.0) * m
    if P1 >= -r.fun * m:
        return 1.0, P1
    return D, -r.fun * m


def best_release(kd1, kd2, m, T):
    if kd1 == 0:
        f = lambda lk: -slow_release_P(kP, kd2, m, 10**lk / T, T)
    else:
        f = lambda lk: -P_feed_ode(kd1, kd2, m, T, profile='exp', koff=10**lk / T)
    r = minimize_scalar(f, bounds=(-1.5, 3.0), method='bounded', options={'xatol': 1e-5})
    return 10**r.x * T, -r.fun


if __name__ == '__main__':
    T = 1.0; kd2 = 1.0        # units: time T, concentration 1/(kd2 T)  ->  beta = c0
    # ---------------- 1. Pareto: TON per metal vs product per batch (pure 2nd order) ----------------
    print('1. Pareto (pure 2nd order): for a target TON per metal theta, product per batch Pn of each strategy')
    print('   theta    batch/dilution   fast reservoir   slow release   const feed   bound    (metal used: beta = kd2 m T)')
    rows = []
    for theta in (0.5, 0.3, 0.1, 0.03, 0.01, 0.003):
        b_b = brentq(lambda b: np.log1p(b) / b - theta, 1e-9, 1e9)          # batch: theta = ln(1+b)/b
        Pb = np.log1p(b_b)
        b_r = (g_ / theta)**2 if theta < g_ / np.sqrt(y_) else np.nan       # fast reservoir at D*: theta = g*/sqrt(b)
        Pr = g_ * np.sqrt(b_r) if np.isfinite(b_r) else np.nan
        # slow release: efficiency eta(b) -> theta = eta/sqrt(b); solve numerically
        def th_rel(b):
            return best_release(0.0, kd2, b, T)[1] / b
        b_s = brentq(lambda lb: th_rel(10**lb) - theta, -1, 9); b_s = 10**b_s
        Ps = th_rel(b_s) * b_s
        def th_feed(b):
            return const_feed_P(kP, kd2, b, T) / b
        if theta < 0.5:      # constant addition cannot exceed theta = 1/2 (late catalyst works part of T)
            b_f = 10**brentq(lambda lb: th_feed(10**lb) - theta, -3, 12); Pf = th_feed(b_f) * b_f
        else:
            b_f, Pf = np.nan, np.nan
        Pbd = 1 / theta
        rows.append((theta, b_b, Pb, b_r, Pr, b_s, Ps, b_f, Pf, Pbd))
        print(f'   {theta:6.3f}   {Pb:7.3f} (b={b_b:8.3g})  {Pr:7.3f} (b={b_r:8.3g})  {Ps:7.3f} (b={b_s:8.3g})'
              f'  {Pf:7.3f} (b={b_f:8.3g})  {Pbd:7.3f}')
    np.savetxt('t5_pareto.csv', np.array(rows), delimiter=',',
               header='theta,beta_batch,Pn_batch,beta_fastres,Pn_fastres,beta_release,Pn_release,beta_feed,Pn_feed,Pn_bound',
               comments='')

    # ---------------- 2. time to a product target with full metal ----------------
    print('\n2. time to reach a product target Y (metal c0 fixed; tau = kd2 c0 t, Yn = kd2 Y/kP)')
    print('   Yn     batch tau       fast reservoir tau (D*)     slow addition tau (bound)')
    for Yn in (0.5, 1.0, 1.594, 2.0, 3.0, 5.0, 8.0):
        tb = np.expm1(Yn)
        tr = (Yn / g_)**2 if Yn > np.log1p(y_) else tb
        ta = Yn**2
        print(f'   {Yn:5.3f}   {tb:10.4g}       {tr:10.4g}                  {ta:10.4g}')
    print(f'   crossover: batch is fastest for Yn < ln(1 + y*) = {np.log1p(y_):.4f}, i.e. beta < y* = {y_:.3f}')

    # ---------------- 3. regime map at full metal (mixed order) ----------------
    print('\n3. regime map (full metal c0): product gain over batch, as a function of beta and gamma')
    betas = np.logspace(-1, 6, 29); gammas = np.logspace(-3, 3, 25)
    G_res = np.zeros((len(gammas), len(betas))); G_feed = np.zeros_like(G_res); G_rel = np.zeros_like(G_res)
    D_opt = np.zeros_like(G_res)
    for i, gm in enumerate(gammas):
        kd1 = gm / T
        for j, b in enumerate(betas):
            c0 = b / (kd2 * T)
            Pb = ton_T_mixed(kP, kd1, kd2, c0, T, D=1.0) * c0
            D, Pr = best_fast_res(kd1, kd2, c0, T)
            Pf = P_feed_ode(kd1, kd2, c0, T, 'const')
            G_res[i, j] = Pr / Pb; G_feed[i, j] = Pf / Pb; D_opt[i, j] = D
    np.savez_compressed('t5_regime_map.npz', betas=betas, gammas=gammas, G_res=G_res, G_feed=G_feed, D_opt=D_opt)
    for gm in (1e-3, 1.0, 1e2):
        i = np.argmin(abs(gammas - gm))
        s = ', '.join(f'b={betas[j]:.0e}: {G_res[i,j]:.2f}/{G_feed[i,j]:.2f}' for j in range(0, len(betas), 4))
        print(f'   gamma = {gammas[i]:.0e}: gain fast-res/const-feed -> {s}')

    # ---------------- plots ----------------
    fig, ax = plt.subplots(1, 3, figsize=(15, 4.4))
    r = np.array(rows)
    th = np.logspace(-2.6, np.log10(0.6), 60)
    bb = [brentq(lambda b: np.log1p(b) / b - t, 1e-9, 1e9) for t in th]
    ax[0].loglog(th, np.log1p(bb), label='batch / dilution')
    thr = th[th < g_ / np.sqrt(y_)]
    ax[0].loglog(thr, g_**2 / thr, label='fast reservoir, D*')
    ax[0].loglog(r[:, 0], r[:, 6], 'o-', label='slow release (opt.)')
    ax[0].loglog(r[:, 0], r[:, 8], 's-', label='constant addition')
    ax[0].loglog(th, 1 / th, 'k--', label='bound')
    ax[0].set_xlabel('TON per metal, θ = TON/(k_P T)'); ax[0].set_ylabel('product per batch, P k_d2/k_P')
    ax[0].legend(fontsize=8); ax[0].set_title('same horizon T (pure 2nd order)')
    Yn = np.linspace(0.2, 8, 200)
    ax[1].semilogy(Yn, np.expm1(Yn), label='batch')
    ax[1].semilogy(Yn, np.where(Yn > np.log1p(y_), (Yn / g_)**2, np.expm1(Yn)), label='fast reservoir, D*')
    ax[1].semilogy(Yn, Yn**2, 'k--', label='bound (slow addition)')
    ax[1].set_xlabel('target product, Y k_d2/k_P'); ax[1].set_ylabel('time needed, k_d2 c0 t'); ax[1].legend(fontsize=8)
    cs = ax[2].contourf(np.log10(betas), np.log10(gammas), np.log10(G_res), levels=np.linspace(0, 2.5, 11), cmap='viridis')
    ax[2].contour(np.log10(betas), np.log10(gammas), G_res, levels=[1.05], colors='w', linewidths=1.5)
    ax[2].plot(np.log10(betas), np.log10(betas), 'r:', lw=1)   # rho = beta/gamma = 1
    fig.colorbar(cs, ax=ax[2], label='log10 gain (best fast reservoir / batch)')
    ax[2].set_xlabel('log10 β = k_d2 c0 T'); ax[2].set_ylabel('log10 γ = k_d1 T')
    ax[2].set_title('white: gain = 1.05; red dotted: ρ = 1')
    fig.tight_layout(); fig.savefig('t5_strategy_map_draft.png', dpi=130)
    print('\nsaved t5_pareto.csv, t5_regime_map.npz, t5_strategy_map_draft.png')
