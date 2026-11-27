"""Independent check of T5 numbers (units kP = kd2t = T = 1, so beta = c0; Pi = P kd2/kP)."""
import numpy as np, mpmath as mp
from scipy.optimize import brentq, minimize_scalar
gs = 0.8047423425
def Pi_dil(b): return np.log1p(b)
def Pi_res(b): return gs*np.sqrt(b) if b > 3.92155 else np.log1p(b)
def Pi_rel(b):
    def P(k):
        x0 = mp.mpf(2)*mp.sqrt(mp.mpf(b)/k); xT = x0*mp.exp(-mp.mpf(k)/2)
        return float(mp.log(x0*(mp.besseli(0, xT)*mp.besselk(1, x0) + mp.besselk(0, xT)*mp.besseli(1, x0))))
    return -minimize_scalar(lambda k: -P(k), bounds=(0.05, 30), method='bounded', options={'xatol': 1e-6}).fun
def Pi_add(b): return float(mp.log(mp.cosh(mp.sqrt(b))))
def Pi_bound(b): return np.sqrt(b)
print('(ii) product per batch at equal TON per metal theta = Pi/beta (largest beta with that theta):')
for th in (0.1, 0.01):
    row = []
    for name, f in (('dilution', Pi_dil), ('fast res', Pi_res), ('slow release', Pi_rel), ('const add', Pi_add), ('bound', Pi_bound)):
        b = brentq(lambda b: f(b)/b - th, 5.0, 1e8)
        row.append(f'{name} {f(b):.2f}')
    print(f'  theta={th}: ' + ', '.join(row))
print('(iii) time to target Pi=8 at fixed metal (beta needed): batch', np.expm1(8), ' fast res', (8/gs)**2, ' bound', 64,
      '; crossover Pi =', np.log1p(3.92155))
print('(iv) gain of the best fast reservoir over batch (mixed order):')
def P_T(D, beta, gamma):
    if gamma == 0: return D*np.log1p(beta/D**2)
    rho = beta/gamma
    return D*np.log1p((rho/D)*(-np.expm1(-gamma/D)))
def gain(beta, gamma):
    r = minimize_scalar(lambda lD: -P_T(np.exp(lD), beta, gamma), bounds=(0, np.log(50*np.sqrt(beta)+10)), method='bounded',
                        options={'xatol': 1e-10})
    return max(-r.fun, P_T(1, beta, gamma))/P_T(1, beta, gamma)
for beta in (1e2, 1e3, 1e4, 1e6):
    gl = [gain(beta, g) for g in (1e-6, 0.1, 1.0)]
    ca = [ (lambda g: None)(g) for g in ()]
    print(f'  beta={beta:.0e}: gamma=0..1 gains', ' '.join(f'{x:.2f}' for x in gl))
# constant addition with mixed order at gamma <= 1: dF/dt = beta - gamma F - F^2 -> F = steady tanh-type; integrate
from scipy.integrate import solve_ivp
def add_gain(beta, gamma):
    sol = solve_ivp(lambda t, y: [beta - gamma*y[0] - y[0]**2, y[0]], (0, 1), [0, 0], method='LSODA', rtol=1e-10, atol=1e-20)
    return sol.y[1, -1]/P_T(1, beta, gamma)
for beta in (1e2, 1e3, 1e4, 1e6):
    print(f'  constant addition beta={beta:.0e}: gains', ' '.join(f'{add_gain(beta, g):.2f}' for g in (1e-6, 0.1, 1.0)))
# where does gain exceed 1.05?
bth = brentq(lambda b: gain(b, 1e-9) - 1.05, 3.93, 100)
print(f'  pure 2nd order: gain = 1.05 at beta = {bth:.2f}')
for beta in (1e2, 1e4, 1e6):
    rth = brentq(lambda lr: gain(beta, beta/np.exp(lr)) - 1.05, np.log(1e-4), np.log(1e3))
    print(f'  beta={beta:.0e}: gain = 1.05 at rho = {np.exp(rth):.3f} (ceiling rho/ln(1+rho) = {np.exp(rth)/np.log1p(np.exp(rth)):.3f})')
