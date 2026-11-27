"""T7 - degree of TON control, X_TON,i = d ln TON_inf / d(-G_i/RT), all other free energies fixed.

Part 1 (linear network, exact absorbing-chain TON): a 4-intermediate reversible cycle with a substrate step,
  a product-release step, two deactivation channels (from I1 and I3), and a pendant reservoir R on I2.
  Rate constants from TST, k = exp(-(G_TS - G_from)) (G in RT units, prefactor 1).
  Claims: (a) X_TON = 0 for every intermediate (on-cycle, resting state, reservoir) - exactly;
          (b) sum over TSs = 0;  (c) TON depends on TS energies only;
          (d) high-TON limit: X_TON,TS = X_RC(turnover) - X_RC(deactivation) in the quasi-stationary state.
Part 2 (nonlinear, mixed 1st + 2nd order from X): X_TON,i = (n_d - n_p)_eff * x_i for intermediates,
  x_i = population fraction; sum over intermediates = -d ln TON/d ln c0.
"""
import numpy as np
from p1lib import integrate

# ---------------- Part 1: linear network ----------------
# intermediates: I0 I1 I2 I3 R ; dead: D1 D3
INT = ['I0', 'I1', 'I2', 'I3', 'R']
G0 = {'I0': 0.0, 'I1': 4.0, 'I2': 2.0, 'I3': 6.0, 'R': -1.5,       # R below I0: reservoir holds ~80 %
      'TS01': 14.0,   # I0 + S -> I1   (S folded into G: pseudo-first-order)
      'TS12': 12.0,   # I1 -> I2
      'TS23': 16.0,   # I2 -> I3      (turnover-determining TS)
      'TS30': 11.0,   # I3 -> I0 + P  (product release; reverse I0 + P -> I3 also through TS30)
      'GrP': -8.0,    # free energy of I0 + P relative to I0 (sets the reverse of product release)
      'TSR': 8.0,     # I2 <-> R
      'TSd1': 20.0,   # I1 -> D1
      'TSd3': 21.0}   # I3 -> D3
TS = ['TS01', 'TS12', 'TS23', 'TS30', 'TSR', 'TSd1', 'TSd3']


def rates(G):
    k = lambda ts, frm: np.exp(-(G[ts] - G[frm]))
    # product re-uptake (reverse of release) leaves the next-cycle I0, which sits at G_I0 + dG_r
    K = {}
    K[('I0', 'I1')] = k('TS01', 'I0'); K[('I1', 'I0')] = k('TS01', 'I1')
    K[('I1', 'I2')] = k('TS12', 'I1'); K[('I2', 'I1')] = k('TS12', 'I2')
    K[('I2', 'I3')] = k('TS23', 'I2'); K[('I3', 'I2')] = k('TS23', 'I3')
    K[('I3', 'I0')] = k('TS30', 'I3')                                   # product-forming (nu = +1)
    K[('I0', 'I3')] = np.exp(-(G['TS30'] - (G['I0'] + G['GrP'])))      # re-uptake of product (nu = -1): next-cycle I0 sits at G_I0 + dG_r
    K[('I2', 'R')] = k('TSR', 'I2'); K[('R', 'I2')] = k('TSR', 'R')
    K[('I1', 'D1')] = k('TSd1', 'I1'); K[('I3', 'D3')] = k('TSd3', 'I3')
    return K


def ton_linear(G, start='I0'):
    K = rates(G)
    idx = {s: i for i, s in enumerate(INT)}
    n = len(INT)
    Q = np.zeros((n, n)); nu_rate = np.zeros(n)
    for (a, b), r in K.items():
        if a in idx:
            Q[idx[a], idx[a]] -= r
            if b in idx:
                Q[idx[a], idx[b]] += r
    nu_rate[idx['I3']] += K[('I3', 'I0')]
    nu_rate[idx['I0']] -= K[('I0', 'I3')]
    v = np.zeros(n); v[idx[start]] = 1.0
    T = v @ np.linalg.inv(-Q)            # expected time in each live state
    return float(T @ nu_rate), Q, nu_rate, K


def xton(fun, G, keys, h=1e-4):
    out = {}
    for s in keys:
        Gp = dict(G); Gm = dict(G)
        Gp[s] -= h; Gm[s] += h          # -G/RT increases by h in Gp
        out[s] = (np.log(fun(Gp)) - np.log(fun(Gm))) / (2 * h)
    return out


def qsd_fluxes(G):
    """quasi-stationary distribution of the live states and the turnover / deactivation fluxes in it."""
    ton, Q, nu_rate, K = ton_linear(G)
    w, V = np.linalg.eig(Q.T)
    i = np.argmax(w.real)                # slowest decay mode
    p = np.abs(V[:, i].real); p /= p.sum()
    idx = {s: j for j, s in enumerate(INT)}
    JP = p @ nu_rate
    JD = p[idx['I1']] * K[('I1', 'D1')] + p[idx['I3']] * K[('I3', 'D3')]
    return JP, JD


if __name__ == '__main__':
    ton, *_ = ton_linear(G0)
    JP, JD = qsd_fluxes(G0)
    print(f'Part 1: TON_inf = {ton:.6g};  quasi-stationary J_P/J_D = {JP/JD:.6g}')
    X = xton(lambda G: ton_linear(G)[0], G0, INT + TS)
    print('  degree of TON control, intermediates (should be 0):')
    print('   ' + ', '.join(f'{s}: {X[s]:+.1e}' for s in INT))
    print('  degree of TON control, transition states:')
    XP = xton(lambda G: qsd_fluxes(G)[0], G0, TS)
    XD = xton(lambda G: qsd_fluxes(G)[1], G0, TS)
    for s in TS:
        print(f'   {s:5s}: X_TON = {X[s]:+.5f};  X_RC(turnover) - X_RC(deactivation) = {XP[s] - XD[s]:+.5f}')
    print(f'  sum over TSs = {sum(X[s] for s in TS):+.2e}')
    # start state does not matter either (TON from I0 vs from R):
    print(f'  TON starting in R: {ton_linear(G0, start="R")[0]:.8g}; starting at its attachment state I2: '
          f'{ton_linear(G0, start="I2")[0]:.8g}  (entry point matters only through the partial first cycle; from I0: {ton:.6g})')

    # ---------------- Part 2: nonlinear ----------------
    print('\nPart 2: nonlinear - I0 (rest) <-> X (fast), R <-> I0 (fast), X -> I0 + P (TS_P),'
          ' X -> D (TS_d1), 2X -> D2 (TS_d2)')
    c0 = 1e-3
    Gn = {'I0': 0.0, 'X': 3.0, 'R': -1.0, 'TSP': 8.0, 'TSd1': 17.0, 'TSd2': 3.5}
    # bimolecular TS energy is defined so that kd2 = exp(-(G_TSd2 - 2 G_X)) [M-1 s-1 units, standard state 1 M]
    def ton_nl(G):
        z = {s: np.exp(-G[s]) for s in ('I0', 'X', 'R')}
        Z = sum(z.values()); xX = z['X'] / Z
        kP = np.exp(-(G['TSP'] - G['X'])); kd1 = np.exp(-(G['TSd1'] - G['X'])); kd2 = np.exp(-(G['TSd2'] - 2 * G['X']))
        # fast equilibria: X = xX c ; dc/dt = -(kd1 xX c + kd2 xX^2 c^2), dP/dt = kP xX c
        a, b = kd1 * xX, kd2 * xX**2
        return kP * xX / (b * c0) * np.log1p(b * c0 / a)
    def ton_nl_ode(G):
        kP = np.exp(-(G['TSP'] - G['X'])); kd1 = np.exp(-(G['TSd1'] - G['X'])); kd2 = np.exp(-(G['TSd2'] - 2 * G['X']))
        kex = 1e3 * max(kP, 1.0)
        def rhs(t, y):
            I0, Xs, R, P, D = y
            r1 = kex * (I0 * np.exp(-(G['X'] - G['I0'])) - Xs)        # I0 <-> X, K = exp(-(G_X - G_I0))
            r2 = kex * (I0 * np.exp(-(G['R'] - G['I0'])) - R)
            return [-r1 - r2, r1 - kd1 * Xs - kd2 * Xs * Xs, r2, kP * Xs, kd1 * Xs + kd2 * Xs * Xs]
        z = np.array([np.exp(-G[s]) for s in ('I0', 'X', 'R')]); z /= z.sum()
        sol = integrate(rhs, [c0 * z[0], c0 * z[1], c0 * z[2], 0, 0], 1e16, live_idx=[0, 1, 2], live_tol=1e-12)
        return sol.y[3, -1] / c0
    print(f'  TON closed form {ton_nl(Gn):.6g}; ODE {ton_nl_ode(Gn):.6g}')
    Xn = xton(ton_nl, Gn, ['I0', 'X', 'R', 'TSP', 'TSd1', 'TSd2'])
    z = {s: np.exp(-Gn[s]) for s in ('I0', 'X', 'R')}; Z = sum(z.values())
    h = 1e-4
    # effective order excess from the loading dependence: s = d ln TON/d ln c0
    def ton_c(c):
        global c0
        old = c0; c0 = c; v = ton_nl(Gn); c0 = old; return v
    s = (np.log(ton_c(c0 * (1 + h))) - np.log(ton_c(c0 * (1 - h)))) / (np.log(1 + h) - np.log(1 - h))
    for k_ in ('I0', 'X', 'R'):
        print(f'   {k_:3s}: X_TON = {Xn[k_]:+.5f};  (n_d - n_p)_eff * x_i = {-s * z[k_] / Z:+.5f}   (x_i = {z[k_]/Z:.4f})')
    for k_ in ('TSP', 'TSd1', 'TSd2'):
        print(f'   {k_:4s}: X_TON = {Xn[k_]:+.5f}')
    print(f'  sum over intermediates = {sum(Xn[k_] for k_ in ("I0", "X", "R")):+.5f};  -d ln TON/d ln c0 = {-s:+.5f}')
    tot = sum(Xn[k_] for k_ in ('I0', 'X', 'R', 'TSP', 'TSd1')) + 2 * Xn['TSd2']
    print(f'  sum rule with catalyst-unit weights (bimolecular TS counted twice): {tot:+.1e}')
    # ODE check of one intermediate sensitivity
    hh = 1e-3
    Gp = dict(Gn); Gm = dict(Gn); Gp['R'] -= hh; Gm['R'] += hh
    xr = (np.log(ton_nl_ode(Gp)) - np.log(ton_nl_ode(Gm))) / (2 * hh)
    print(f'  ODE check X_TON(R) = {xr:+.5f}')
