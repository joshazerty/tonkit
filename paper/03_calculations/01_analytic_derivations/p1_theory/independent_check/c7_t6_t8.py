"""Independent check of T6 (composition rule), T7 (degree of TON control) and T8 (loading diagnostic)."""
import numpy as np
from scipy.integrate import solve_ivp
from scipy.optimize import brentq
rng = np.random.default_rng(11)
opts = dict(method='LSODA', rtol=1e-11, atol=1e-26)
# ---------------- T7, linear: random 4-state reversible cycle, 2 death channels, a reservoir ----------------
# energies in units of RT; k_xy = exp(-(G_TS(xy) - G_x)); product step I3->I0 (nu=+1), its reverse nu=-1
Gi = {'I0': 0.0, 'I1': 1.5, 'I2': -0.8, 'I3': 2.0, 'R': -2.5}
TS = {('I0','I1'): 9.0, ('I1','I2'): 10.5, ('I2','I3'): 11.0, ('I3','I0'): 12.0,
      ('I1','d1'): 15.0, ('I3','d2'): 16.0, ('I2','R'): 5.0}
steps = []                                   # (from, to, TS key, nu)
for (a, b), _ in TS.items():
    if b.startswith('d'): steps.append((a, b, (a, b), 0))
    else:
        steps.append((a, b, (a, b), 1 if (a, b) == ('I3','I0') else 0))
        steps.append((b, a, (a, b), -1 if (a, b) == ('I3','I0') else 0))
live = ['I0','I1','I2','I3','R']
def rates(G, T):
    dGr = -8.0   # reaction free energy per turnover (RT); the reverse product step starts from I0 one frame lower
    return [(a, b, np.exp(-(T[key] - G[a] - (dGr if nu == -1 else 0.0))), nu) for a, b, key, nu in steps]
def ton_exact(G, T):
    # mean net turnovers before absorption from I0: (-Q) m = b, b_x = sum_y k_xy nu_xy
    n = len(live); Q = np.zeros((n, n)); bvec = np.zeros(n)
    for a, b, k, nu in rates(G, T):
        i = live.index(a); Q[i, i] -= k; bvec[i] += k*nu
        if b in live: Q[i, live.index(b)] += k
    m = np.linalg.solve(-Q, bvec); return m[0], Q
def qsd_fluxes(G, T):
    _, Q = ton_exact(G, T)
    w, V = np.linalg.eig(Q.T); v = np.real(V[:, np.argmax(np.real(w))]); v = v/v.sum()
    JP = sum(v[live.index(a)]*k*nu for a, b, k, nu in rates(G, T) if nu != 0)
    JD = sum(v[live.index(a)]*k for a, b, k, nu in rates(G, T) if b.startswith('d'))
    return JP, JD
h = 1e-5
ton0 = ton_exact(Gi, TS)[0]
print(f'T7 linear: TON = {ton0:.2f}')
for s in Gi:
    Gp = dict(Gi); Gp[s] -= h; Gm = dict(Gi); Gm[s] += h
    print(f'   X_TON({s}) = {(np.log(ton_exact(Gp, TS)[0]) - np.log(ton_exact(Gm, TS)[0]))/(2*h):+.2e}')
Xts = {}
for key in TS:
    Tp = dict(TS); Tp[key] -= h; Tm = dict(TS); Tm[key] += h
    Xts[key] = (np.log(ton_exact(Gi, Tp)[0]) - np.log(ton_exact(Gi, Tm)[0]))/(2*h)
    JPp, JDp = qsd_fluxes(Gi, Tp); JPm, JDm = qsd_fluxes(Gi, Tm)
    xrc = (np.log(JPp/JDp) - np.log(JPm/JDm))/(2*h)
    print(f'   X_TON(TS {key}) = {Xts[key]:+.5f};  X_RC(P) - X_RC(D) = {xrc:+.5f}')
print(f'   sum over TS = {sum(Xts.values()):+.1e};  QSD ratio J_P/J_D = {np.divide(*qsd_fluxes(Gi, TS)):.2f} vs TON {ton0:.2f}')
# ---------------- T7, nonlinear: explicit fast-equilibrating I0 <-> X <-> R, turnover from I0, deaths from X ----------------
def ton_nl(G, c0=1e-3, kex=1e5):
    # pseudo-first-order turnover from I0 (rate kP, product); X dies kd1 X + kd2 X^2; I0<->X, X<->R fast (Arrhenius in G)
    kP, kd1, kd2 = 1.0, 1e-4, 1e1*np.exp(-0.0)
    kIX = kex*np.exp(-(0 - G['I0'])); kXI = kex*np.exp(-(0 - G['X']))   # common TS at 0 -> equilibrium ratio e^{-(G_X-G_I0)}
    kXR = kex*np.exp(-(0 - G['X'])); kRX = kex*np.exp(-(0 - G['R']))
    # turnover TS and death TSs fixed: k = exp(-(G_TS - G_state)) -> state energy enters
    kP_ = kP*np.exp(G['I0']); kd1_ = kd1*np.exp(G['X']); kd2_ = kd2*np.exp(2*G['X'])
    def rhs(t, y):
        I0, X, R, P = y
        a = kIX*I0 - kXI*X; b = kXR*X - kRX*R
        return [-a, a - b - kd1_*X - kd2_*X*X, b, kP_*I0]
    Z = sum(np.exp(-G[s]) for s in ('I0','X','R'))
    y0 = [c0*np.exp(-G[s])/Z for s in ('I0','X','R')] + [0]
    sol = solve_ivp(rhs, (0, 1e13), y0, **opts)
    return sol.y[3, -1]/c0
Gn = {'I0': 0.0, 'X': 2.0, 'R': 0.5}
Z = sum(np.exp(-v) for v in Gn.values()); x = {s: np.exp(-Gn[s])/Z for s in Gn}
h = 1e-4; Xn = {}
for s in Gn:
    Gp = dict(Gn); Gp[s] -= h; Gm = dict(Gn); Gm[s] += h
    Xn[s] = (np.log(ton_nl(Gp)) - np.log(ton_nl(Gm)))/(2*h)
slope = (np.log(ton_nl(Gn, c0=1e-3*np.exp(h))) - np.log(ton_nl(Gn, c0=1e-3*np.exp(-h))))/(2*h)
neff = -slope
print(f'T7 nonlinear: (n_d-n_p)_eff = -dlnTON/dlnc0 = {neff:.5f}')
for s in Gn: print(f'   X_TON({s}) = {Xn[s]:+.5f}   (n_d-n_p)_eff x_i = {neff*x[s]:+.5f}')
# ---------------- T6: composition rule with explicit additive L ----------------
def ton_L(L, case, c0=1e-4):
    # on-cycle: ML (resting) + S -> ML' -> ML + P lumped as ML -> ML + P (kP); ML <-> M + L (K1 = 1e-2 M);
    # case a: death from M (needs L loss)   -> slope +1
    # case b: death from ML                  -> slope 0
    # case c: death ML + L -> dead           -> slope -1
    # case d: case b + parking ML + L <-> ML2 (K = 1e3/M), linear  -> slope 0
    # case e: second-order death 2 ML -> dead + parking ML2 (nonlinear) -> slope (n_d-n_p)_eff dlnD/dlnL
    kP, Kd, kex = 1.0, 1e-2, 1e6
    def rhs(t, y):
        ML, M, ML2, P = y
        r = kex*(ML - M*L/Kd)                      # ML -> M + L
        q = kex*(1e3*ML*L - ML2) if case in 'de' else 0.0
        death = {'a': 1e-4*M*1e2, 'b': 1e-4*ML, 'c': 1e-2*ML*L, 'd': 1e-4*ML, 'e': 1e1*ML*ML + 1e-6*ML}[case]
        dML = -r - q - (death if case != 'a' else 0)
        dM = r - (death if case == 'a' else 0)
        return [dML, dM, q, kP*ML]
    K2 = 1e3*L if case in 'de' else 0.0
    w = np.array([1.0, Kd/L, K2]); w = w/w.sum()
    sol = solve_ivp(rhs, (0, 1e14), list(c0*w) + [0], **opts)
    return sol.y[3, -1]/c0, 1 + Kd/L + K2
for case in 'abcde':
    L = 1e-2; h = 1e-4
    s = (np.log(ton_L(L*np.exp(h), case)[0]) - np.log(ton_L(L*np.exp(-h), case)[0]))/(2*h)
    extra = ''
    if case == 'e':
        # predicted: (n_d - n_p)_eff * dlnD/dlnL, D relative to the death source ML: D = c/[ML] = 1 + Kd/L + 1e3 L
        D = 1 + 1e-2/L + 1e3*L; dlnD = (-1e-2/L + 1e3*L)/D
        c0 = 1e-4; hh = 1e-4
        sc = (np.log(ton_L(L, case, c0*np.exp(hh))[0]) - np.log(ton_L(L, case, c0*np.exp(-hh))[0]))/(2*hh)
        extra = f'; predicted (-s_c0)*dlnD/dlnL = {-sc:.4f}*{dlnD:.4f} = {-sc*dlnD:.4f}'
    print(f'T6 case {case}: dlnTON/dlnL = {s:+.4f}{extra}')
# ---------------- T8 ----------------
# (1) conversion capping, first-order death competing with S binding
k1, k2, kd = 1e3, 1.0, 0.05
S0 = 0.01
def ton_cap(c0):
    def rhs(t, y):
        A, B, S, P = y
        return [-k1*A*S + k2*B - kd*A, k1*A*S - k2*B, -k1*A*S, k2*B]
    sol = solve_ivp(rhs, (0, 1e12), [c0, 0, S0, 0], **opts)
    return sol.y[3, -1]/c0, sol.y[3, -1]/S0
print('T8 conversion cap (first-order death):')
for c0 in (2e-7, 1e-6, 3e-6, 6e-6, 1e-5):
    t, X = ton_cap(c0); h = 1e-3
    s = (np.log(ton_cap(c0*np.exp(h))[0]) - np.log(ton_cap(c0*np.exp(-h))[0]))/(2*h)
    print(f'   c0={c0:.0e}: conversion {X:.3f}, ODE slope {s:+.4f}, formula -1-(1-X)ln(1-X)/X = {-1-(1-X)*np.log(1-X)/X:+.4f}')
# (2) fixed horizon, pure second order: s_T = -1 + beta/((1+beta) ln(1+beta))
for beta in (1.0, 10.0, 1e3):
    f = lambda c: np.log1p(c)/c
    s = (np.log(f(beta*1.0001)) - np.log(f(beta/1.0001)))/(2*np.log(1.0001))
    print(f'T8 fixed horizon beta={beta:g}: slope {s:+.5f} vs {-1+beta/((1+beta)*np.log1p(beta)):+.5f}')
# (3) secant inversion, Nascimento & Fogg 2019 numbers
r = 50; ratio = 6500/27800
u = brentq(lambda u: np.log1p(r*u)/(r*np.log1p(u)) - ratio, 1e-6, 1e3)
rho50 = 50*u
print(f'T8 secant: slope {np.log(ratio)/np.log(r):.4f}; u(1 ppm) = {u:.4f} -> c* = {1/u:.2f} ppm; rho(50 ppm) = {rho50:.2f}; '
      f'max gain {rho50/np.log1p(rho50):.2f}; ceiling {6500*rho50/np.log1p(rho50):.0f}; check from 1 ppm: {27800*u/np.log1p(u):.0f}')
