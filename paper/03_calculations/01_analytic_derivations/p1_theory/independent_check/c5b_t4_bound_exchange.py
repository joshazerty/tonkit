"""T4 (slow part): dosing bound vs random/optimised feeds; finite-exchange optima for three start states
(R = charged dormant, eq = pre-equilibrated, X = charged fully active)."""

import numpy as np, mpmath as mp
from scipy.integrate import solve_ivp
from scipy.optimize import minimize_scalar, minimize, brentq
from scipy.special import i0e, i1e, k0e, k1e, iv, kv
opts = dict(method='LSODA', rtol=1e-9, atol=1e-30)
# dosing bound: random and optimised piecewise-constant feeds never beat sqrt(beta) (pure 2nd order)
beta = 1e4; rng = np.random.default_rng(1)
def P_feed(w):
    w = np.abs(w); w = w/w.sum()*beta; n = len(w)
    def rhs(t, y):
        j = min(int(t*n), n-1); return [w[j]*n - y[0]**2, y[0]]
    sol = solve_ivp(rhs, (0, 1), [0, 0], method='LSODA', rtol=1e-9, atol=1e-20, max_step=1/(4*n))
    return sol.y[1, -1]
best = max(P_feed(rng.random(12)) for _ in range(10))
opt = minimize(lambda w: -P_feed(w), np.ones(12), method='Nelder-Mead', options={'maxiter': 600, 'xatol': 1e-6, 'fatol': 1e-9})
print(f'dosing bound beta=1e4: bound {np.sqrt(beta):.3f}; best of 30 random 12-step feeds {best:.3f}; '
      f'optimised 12-step feed {-opt.fun:.3f}; batch {np.log(1+beta):.3f}')
# finite exchange: X (pool) <-> R with kon, koff; deaths X^2; P = int X.  (a) catalyst charged as R; (b) charged as X
def P_fx(beta, K, koff, charged_R):
    kon = K*koff
    y0 = [0, beta, 0] if charged_R else [beta, 0, 0]
    sol = solve_ivp(lambda t, y: [-kon*y[0] + koff*y[1] - y[0]**2, kon*y[0] - koff*y[1], y[0]], (0, 1), y0, **opts)
    return sol.y[2, -1]
for charged_R in (True, False):
    best = None
    for lK in np.linspace(-1, 3, 9):
        for lk in np.linspace(-0.5, 1.5, 9):
            v = P_fx(beta, 10**lK, 10**lk, charged_R)
            if best is None or v > best[0]: best = (v, lK, lk)
    r = minimize(lambda p: -P_fx(beta, 10**p[0], 10**p[1], charged_R), [best[1], best[2]], method='Nelder-Mead',
                 options={'xatol': 1e-5, 'fatol': 1e-10})
    print(f'finite exchange, charged as {"reservoir" if charged_R else "active"}: best eff {-r.fun/np.sqrt(beta):.4f} at '
          f'K_R={10**r.x[0]:.3g}, koff T={10**r.x[1]:.3g}')


# --- start-state comparison (pre-equilibrated vs fully active) ---
def P_fx3(K, koff, start):
    kon = K*koff
    y0 = {'R': [0, beta, 0], 'X': [beta, 0, 0], 'eq': [beta/(1+K), beta*K/(1+K), 0]}[start]
    sol = solve_ivp(lambda t, y: [-kon*y[0] + koff*y[1] - y[0]**2, kon*y[0] - koff*y[1], y[0]], (0, 1), y0, **opts)
    return sol.y[2, -1]
for start in ('eq', 'X'):
    best = None
    for lK in np.linspace(-1, 3, 9):
        for lk in np.linspace(-0.5, 2.5, 13):
            v = P_fx3(10**lK, 10**lk, start)
            if best is None or v > best[0]: best = (v, lK, lk)
    r = minimize(lambda p: -P_fx3(10**p[0], 10**p[1], start), [best[1], best[2]], method='Nelder-Mead', options={'xatol': 1e-5, 'fatol': 1e-10})
    print(f'start {start}: best eff {-r.fun/np.sqrt(beta):.4f} at K_R={10**r.x[0]:.3g}, koff T={10**r.x[1]:.3g}')
print('start X, K=13, koffT=3.2:', P_fx3(13, 3.2, 'X')/100, '; start eq same:', P_fx3(13, 3.2, 'eq')/100)
