"""Minimal check (2026-10-12 lit review): does a reversible reservoir change TON?
A + S -> B (k1 S, fast); B -> A + P (k2, turnover-determining) => B is the resting state.
Reservoir R <-> attached to node `att`; deactivation from node `frm`, order 1 or 2 in that species.
Result: order 1 -> TON invariant to K_R (only time stretches ~1+K_R);
        order 2 -> TON grows ~ (1+K_R) (slightly sublinear, log factor).
"""
import numpy as np
from scipy.integrate import solve_ivp

def run(K, order, frm, att='B', c0=1e-3, S0=1e3, k1=1e3, k2=1., kd=1e-2, kd2=10., koff=1e4):
    kon = K*koff
    def f(t, y):
        A, B, R, S, P, D = y
        r1 = k1*A*S; r2 = k2*B
        n = {'A': A, 'B': B}
        X = n[frm]; rd = kd*X if order == 1 else kd2*X**2
        rr = kon*n[att] - koff*R
        dA = -r1 + r2 - (rd if frm == 'A' else 0) - (rr if att == 'A' else 0)
        dB = r1 - r2 - (rd if frm == 'B' else 0) - (rr if att == 'B' else 0)
        return [dA, dB, rr, -r1, r2, rd]
    sol = solve_ivp(f, (0, 1e12), [c0, 0, 0, S0, 0, 0], method='LSODA', rtol=1e-10, atol=1e-16)
    P = sol.y[4, -1]; i = np.argmax(sol.y[4] >= 0.5*P)
    return P/c0, sol.t[i]

if __name__ == "__main__":
    for order in (1, 2):
        print(f'order {order}, deactivation from resting state B, reservoir on B')
        for K in (0, 1, 10, 100):
            ton, t50 = run(K, order, 'B', S0=1e3 if order == 1 else 1e6)
            print(f'   K_R={K:5g}  TON={ton:12.1f}  t50={t50:10.3g}')
