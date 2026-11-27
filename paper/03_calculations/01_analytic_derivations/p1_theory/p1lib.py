"""Shared helpers for the P1 (theory) checks of project 22. Notation: 00_planning/notation.md.
Rate-constant convention for catalyst-catalyst deactivation: d[X]/dt = -k_d2 [X]^2
(constant defined on catalyst consumption). Cross-deactivation X + R -> 2 D has event
rate k_x [X][R] and removes 2 k_x [X][R] of live catalyst.
"""
import numpy as np
from scipy.integrate import solve_ivp
from scipy.optimize import brentq, minimize_scalar
from scipy.special import i0e, i1e, k0e, k1e

RTOL, ATOL = 1e-11, 1e-22


def integrate(rhs, y0, t_end, live_idx=None, live_tol=1e-13, method='LSODA', dense=False,
              t_eval=None, max_step=np.inf):
    """Integrate a stiff ODE. If live_idx is given, stop when sum(y[live_idx]) < live_tol*sum(y0[live_idx])."""
    events = None
    y0 = np.asarray(y0, dtype=float)
    if live_idx is not None:
        live_idx = np.asarray(live_idx)
        c00 = float(np.sum(np.asarray(y0)[live_idx]))
        def ev(t, y):
            return np.sum(y[live_idx]) - live_tol * c00
        ev.terminal = True; ev.direction = -1
        events = ev
    sol = solve_ivp(rhs, (0.0, t_end), y0, method=method, rtol=RTOL, atol=ATOL, events=events,
                    dense_output=dense, t_eval=t_eval, max_step=max_step)
    if not sol.success:
        raise RuntimeError(sol.message)
    return sol


# ---------------------------------------------------------------------------------------------
# Closed forms (reduced model: free pool X = c/D, turnover k_P X, deactivation k1 X + k2 X^2)
# ---------------------------------------------------------------------------------------------
def ton_inf_mixed(kP, kd1, kd2, c0, D=1.0, kdR=0.0, kx=0.0, fX=1.0):
    """Catalyst-limited TON for a fast reservoir of depth D on the free pool.
    Deactivation: kd1*Xd + kd2*Xd^2 (Xd = fX * free pool), reservoir decay kdR*R,
    cross X + R -> 2D with event constant kx (removes 2 kx Xd R)."""
    a = kd1 * fX + kdR * (D - 1.0)                  # first-order coefficient per free catalyst
    kap = kd2 * fX**2 + 2.0 * kx * fX * (D - 1.0)   # second-order coefficient on (free pool)^2
    if kap == 0:
        return kP / a
    return kP * D / (kap * c0) * np.log1p(kap * c0 / (D * a))


def ton_T_mixed(kP, kd1, kd2, c0, T, D=1.0):
    """TON at horizon T, fast reservoir depth D, deactivation kd1 X + kd2 X^2 of the free pool."""
    if kd1 == 0:
        return kP * D / (kd2 * c0) * np.log1p(kd2 * c0 * T / D**2)
    return kP * D / (kd2 * c0) * np.log1p(kd2 * c0 / (kd1 * D) * (-np.expm1(-kd1 * T / D)))


def xstar():
    """Root of (1+y) ln(1+y) = 2y, returned as x* = y^-1/2 (optimal D/sqrt(beta))."""
    y = brentq(lambda y: (1 + y) * np.log1p(y) - 2 * y, 1.0, 10.0)
    return 1.0 / np.sqrt(y), y


def slow_release_P(kP, kd2, c0, koff, T):
    """Exact product at horizon T for an irreversible first-order release (k_on = 0) of c0 from a
    reservoir into a pool that dies by second order: dX/dt = koff c0 e^{-koff t} - kd2 X^2.
    P(T) = (kP/kd2) ln[ xi0 (I0(xiT) K1(xi0) + K0(xiT) I1(xi0)) ],  xi = 2 sqrt(kd2 c0/koff) e^{-koff t/2}."""
    xi0 = 2.0 * np.sqrt(kd2 * c0 / koff)
    xiT = xi0 * np.exp(-koff * T / 2.0)
    # scaled Bessels: I(x) = Ie(x) e^{x}, K(x) = Ke(x) e^{-x}; combine in log space
    l1 = np.log(i0e(xiT)) + np.log(k1e(xi0)) + (xiT - xi0)
    l2 = np.log(k0e(xiT)) + np.log(i1e(xi0)) + (xi0 - xiT)
    return kP / kd2 * (np.log(xi0) + np.logaddexp(l1, l2))


def const_feed_P(kP, kd2, c0, T):
    """Exact product at horizon T for constant addition of c0 over [0, T] into a second-order pool."""
    b = np.sqrt(kd2 * c0 * T)
    return kP / kd2 * (b + np.log1p(np.exp(-2 * b)) - np.log(2.0))   # ln cosh b, overflow-safe


def dosing_bound_P(kP, kd1, kd2, c0, T):
    """Upper bound on P(T) over every dosing/reservoir/dilution strategy with metal budget c0
    (non-decaying reservoirs, no cross-deactivation): P <= kP * Xi*, Xi* from kd1 Xi + kd2 Xi^2/T = c0."""
    if kd2 == 0:
        return kP * c0 / kd1
    return kP * T / (2 * kd2) * (-kd1 + np.sqrt(kd1**2 + 4 * kd2 * c0 / T))
