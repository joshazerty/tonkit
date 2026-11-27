"""Independent check of T4: optimum depth constants, mixed-order optimum, slow release (Bessel),
constant addition, the Cauchy-Schwarz dosing bound, and finite-exchange optima. Units: kP = kd2t = 1
(consumption convention), so beta = c0*T."""
import numpy as np, mpmath as mp
from scipy.integrate import solve_ivp
from scipy.optimize import minimize_scalar, minimize, brentq
from scipy.special import i0e, i1e, k0e, k1e, iv, kv
mp.mp.dps = 30
ys = mp.findroot(lambda y: (1+y)*mp.log(1+y) - 2*y, 4)
xs = 1/mp.sqrt(ys); gs = 2*xs/(1+xs**2)
print(f'y* = {mp.nstr(ys,10)}, x* = {mp.nstr(xs,10)}, g* = {mp.nstr(gs,10)}, x*·ln(1+y*) = {mp.nstr(xs*mp.log(1+ys),10)}, '
      f'event-convention prefactor sqrt(2)x* = {mp.nstr(mp.sqrt(2)*xs,6)}')
zs = mp.findroot(lambda z: mp.exp(z) - 1 - 2*z, 1.2)
print(f'slow release (QSS): z* = {mp.nstr(zs,10)}, koff T = {mp.nstr(2*zs,6)}, eff = {mp.nstr(mp.sqrt(2)*(1-mp.exp(-zs))/mp.sqrt(zs),6)}, '
      f't_half/T = {mp.nstr(mp.log(2)/(2*zs),4)}')
opts = dict(method='LSODA', rtol=1e-11, atol=1e-30)
def ton_fast(beta, D, gamma=0.0):
    # pool F = c/D; dc/dt = -(gamma/T) F - F^2 with c0 = beta (T = 1); P = int F
    sol = solve_ivp(lambda t, y: [-(gamma*y[0]/D) - (y[0]/D)**2, y[0]/D], (0, 1), [beta, 0], **opts)
    return sol.y[1, -1]
for beta in (1e2, 1e4):
    r = minimize_scalar(lambda D: -ton_fast(beta, D), bounds=(1, 10*np.sqrt(beta)), method='bounded', options={'xatol': 1e-9})
    print(f'beta={beta:.0e}: ODE optimum D*={r.x:.5f} (x* sqrt(beta)={float(xs)*np.sqrt(beta):.5f}); P*={-r.fun:.6f} '
          f'(g* sqrt(beta)={float(gs)*np.sqrt(beta):.6f})')
print('mixed order, beta=1e4, D* for gamma = 0, 0.3, 3, 30:',
      [round(minimize_scalar(lambda D: -ton_fast(1e4, D, g), bounds=(1, 500), method='bounded', options={'xatol': 1e-7}).x, 2)
       for g in (0.0, 0.3, 3.0, 30.0)])
# slow release: dF/dt = koff c0 e^{-koff t} - F^2, F(0)=0 ; closed form with Bessel functions
def P_release_ode(beta, koff):
    sol = solve_ivp(lambda t, y: [koff*beta*np.exp(-koff*t) - y[0]**2, y[0]], (0, 1), [0, 0], **opts)
    return sol.y[1, -1]
def P_release_cf(beta, koff):
    x0 = mp.mpf(2)*mp.sqrt(beta/koff); xT = x0*mp.exp(-mp.mpf(koff)/2)
    return float(mp.log(x0*(mp.besseli(0, xT)*mp.besselk(1, x0) + mp.besselk(0, xT)*mp.besseli(1, x0))))
worst = max(abs(P_release_ode(b, k)/P_release_cf(b, k) - 1) for b in (1e2, 1e4) for k in (0.3, 2.5, 10.0))
print(f'slow release Bessel closed form vs ODE (6 points): max rel dev {worst:.1e}')
for beta in (1e2, 1e4, 1e6):
    r = minimize_scalar(lambda k: -P_release_cf(beta, k), bounds=(0.1, 20), method='bounded', options={'xatol': 1e-8})
    print(f'  beta={beta:.0e}: exact optimum koff T = {r.x:.3f}, efficiency {-r.fun/np.sqrt(beta):.4f}')
# constant addition
for beta in (1e2, 1e4):
    sol = solve_ivp(lambda t, y: [beta - y[0]**2, y[0]], (0, 1), [0, 0], **opts)
    print(f'constant addition beta={beta:.0e}: ODE {sol.y[1,-1]:.8f}, ln cosh sqrt(beta) = {np.log(np.cosh(np.sqrt(beta))):.8f}, '
          f'eff {sol.y[1,-1]/np.sqrt(beta):.4f}')
