"""P6 revision check (M12): efficiency of the best slow-release (dormant-charged) reservoir vs beta.

Efficiency = P(T) / (kP Xi*) with the exact Bessel form (SI eq S-bessel) and the pure second-order dosing bound
Xi* = sqrt(c0 T / kdt). In units kdt = c0 = T = 1 scaled: eff = ln{xi0 [I0(xiT)K1(xi0) + K0(xiT)I1(xi0)]} / sqrt(beta),
xi0 = 2 sqrt(beta / (koff T)), xiT = xi0 exp(-koff T / 2). Optimised over koff T.
"""
import numpy as np
from scipy.special import ive, kve
from scipy.optimize import minimize_scalar

def eff(kT, beta):
    x0 = 2*np.sqrt(beta/kT); xT = x0*np.exp(-kT/2)
    # scaled Bessel: I(x)=ive*e^x, K(x)=kve*e^-x
    a = ive(0,xT)*kve(1,x0)*np.exp(xT-x0) + kve(0,xT)*ive(1,x0)*np.exp(x0-xT)
    return np.log(x0*a)/np.sqrt(beta)

for beta in [10, 30, 100, 300, 1e3, 1e4, 1e6]:
    r = minimize_scalar(lambda l: -eff(np.exp(l), beta), bounds=(np.log(0.05), np.log(50)), method="bounded")
    print(f"beta={beta:>9g}  best eff={-r.fun:.4f}  at koff*T={np.exp(r.x):.3f}")
