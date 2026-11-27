"""P6 revision check (M2): first-order death driven by an accumulating by-product gives a negative loading slope
but no reservoir gain, so s < 0 is necessary, not sufficient, for a reservoir to help.

Reduced model: live catalyst c, on-cycle pool F = c/D (fast reservoir of depth D), by-product B made 1:1 with
product P. dc/dt = -kB B F, dP/dt = kP F, B = P. Closed form without reservoir: TON_inf = sqrt(2 kP / (kB c0)).
Reservoir: dc/dP = -(kB/kP) P is independent of D, so TON_inf is unchanged; dilution c0 -> c0/D raises it by sqrt(D).
"""
import numpy as np
from scipy.integrate import solve_ivp

kP, kB, c0 = 1.0, 1e-2, 2e-3
def ton(D, c0):
    f = lambda t, y: [-kB*y[1]*y[0]/D, kP*y[0]/D]
    ev = lambda t, y: y[0] - 1e-9*c0; ev.terminal = True
    r = solve_ivp(f, [0, 1e12], [c0, 0.0], method="LSODA", rtol=1e-10, atol=1e-16, events=ev)
    # remaining catalyst at the event is negligible; finish analytically: P_inf^2 = 2 kP c0 / kB
    return r.y[1, -1]/c0
t1 = ton(1, c0)
print(f"TON_inf (ODE) {t1:.4f}  closed form {np.sqrt(2*kP/(kB*c0)):.4f}")
s = (np.log(ton(1, c0*1.01)) - np.log(ton(1, c0/1.01)))/(2*np.log(1.01))
print(f"loading slope s = {s:.4f}")
for D in (3, 10, 100):
    print(f"D = {D:3d}: reservoir gain {ton(D, c0)/t1:.4f}; dilution test predicts {ton(1, c0/D)/t1:.3f}")
