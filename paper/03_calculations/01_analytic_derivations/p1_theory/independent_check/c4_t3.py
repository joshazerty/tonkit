"""Independent check of T3: correspondence theorem, order rule, mixed order, decaying reservoir
(incl. the non-monotone case), cross-deactivation, dimeric reservoir, bimetallic turnover.
Explicit-cycle ODEs written from scratch; closed forms re-derived by hand (see report)."""
import numpy as np
from scipy.integrate import solve_ivp
from scipy.optimize import minimize_scalar
from scipy.integrate import quad
opts = dict(method='LSODA', rtol=1e-11, atol=1e-24)
# explicit cycle: A -> B (ka, substrate in excess), B -> A + P (kb); deaths from A: kd1 A + kd2 A^2 (consumption)
ka, kb = 50.0, 20.0
fA = kb/(ka+kb)               # fraction of pool in A
def cycle(c0, K=0.0, kd1=0.0, kd2=0.0, kdR=0.0, kx=0.0, kex=1e4, T=None, att='B'):
    # note: cross-deactivation X+R -> 2D removes one A and one R per event; event rate kx*A*R
    def rhs2(t, y):
        A, B, R, P = y
        x = B if att == 'B' else A
        rr = kex*(K*x - R)
        ev = kx*A*R
        dA = -ka*A + kb*B - kd1*A - kd2*A*A - ev - (rr if att == 'A' else 0)
        dB = ka*A - kb*B - (rr if att == 'B' else 0)
        return [dA, dB, rr - kdR*R - ev, kb*B]
    th = fA if att == 'A' else 1-fA
    F0 = c0/(1+K*th)
    y0 = [F0*fA, F0*(1-fA), c0-F0, 0.0]
    if T is None:
        sol = solve_ivp(rhs2, (0, 1e14), y0, **opts)
        return sol.y[3, -1]/c0, 1+K*th
    sol = solve_ivp(rhs2, (0, T), y0, dense_output=True, **opts)
    return sol, 1+K*th
# 1. correspondence P(t; c0, D) = D P(t/D; c0/D)
kd1, kd2, c0, K = 1e-3, 2e2, 1e-3, 30.0
solR, D = cycle(c0, K=K, kd1=kd1, kd2=kd2, T=1e7)
solD, _ = cycle(c0/D, K=0, kd1=kd1, kd2=kd2, T=1e7/D)
ts = np.logspace(1, 7, 25)
dev = max(abs(solR.sol(t)[3]/(D*solD.sol(t/D)[3]) - 1) for t in ts)
print(f'1. correspondence (D={D:.2f}): max |P_res(t)/(D P_dil(t/D)) - 1| over t=10..1e7 = {dev:.1e}')
# 2. mixed order closed form TON = kP D/(kd2t c0) ln(1 + rho/D);  kP = kb(1-fA), kd1t = kd1 fA, kd2t = kd2 fA^2
kP, k1t, k2t = kb*(1-fA), kd1*fA, kd2*fA**2
worst = 0
for c0 in (1e-5, 1e-4, 1e-3, 1e-2):
    for K in (0, 3, 30, 300):
        ton, D = cycle(c0, K=K, kd1=kd1, kd2=kd2)
        rho = k2t*c0/k1t
        pred = kP*D/(k2t*c0)*np.log(1+rho/D)
        worst = max(worst, abs(ton/pred-1))
print(f'2. mixed-order TON_inf closed form, 16 points (rho {k2t*1e-5/k1t:.2g}..{k2t*1e-2/k1t:.2g}): max rel dev {worst:.1e}; '
      f'ceiling kP/kd1t = {kP/k1t:.4g}')
# 3. decaying reservoir: TON = kP D/(k2t c0) ln(1 + k2t c0/(D a)), a = k1t + kdR (D-1)
c0 = 1e-3; worst = 0
for kdR in (1e-6, 1e-5, 1e-4):
    for K in (1, 10, 100):
        ton, D = cycle(c0, K=K, kd1=kd1, kd2=kd2, kdR=kdR)
        a = k1t + kdR*(D-1); pred = kP*D/(k2t*c0)*np.log(1 + k2t*c0/(D*a))
        worst = max(worst, abs(ton/pred-1))
print(f'3. decaying reservoir closed form, 9 points: max rel dev {worst:.1e}')
f = lambda D, rho, r: D*np.log(1 + rho/(D*(1 + r*(D-1))))     # in units k1t = 1
rho, r = 1e4, 10.0
print(f'   non-monotone example rho=1e4, kdR/kd1t=10 (small-depth criterion says "hurts": {r:.0f} > '
      f'{(1+rho)*np.log(1+rho)/rho-1:.2f}):')
print('   f(1)={:.4f} f(1.01)={:.4f} f(1.1)={:.4f} f(2)={:.4f}'.format(*(f(D, rho, r) for D in (1, 1.01, 1.1, 2))))
res = minimize_scalar(lambda D: -f(D, rho, r), bounds=(1, 1e4), method='bounded', options={'xatol': 1e-10})
bp = rho/r
print(f'   global optimum D*={res.x:.3f} (asymptote 0.50498*sqrt(beta\')-0.342 = {0.504976*np.sqrt(bp)-0.342:.3f}), '
      f'gain {-res.fun/f(1, rho, r):.3f} (asymptote (0.8047 sqrt(b\')+0.797)/ln(1+rho) = {(0.804742*np.sqrt(bp)+0.797)/np.log(1+rho):.3f})')
for bp in (1e2, 1e4, 1e6):
    g = lambda D: -D*np.log(1 + bp/(D*(D-1)))
    rr = minimize_scalar(g, bounds=(1.0001, 1e5), method='bounded', options={'xatol': 1e-10})
    print(f'   beta\'={bp:.0e}: D* - 0.50498 sqrt(beta\') = {rr.x - 0.504976*np.sqrt(bp):+.4f}; '
          f'TON* - 0.80474 sqrt(beta\') = {-rr.fun - 0.804742*np.sqrt(bp):+.4f}')
# 4. cross-deactivation X + R -> 2D, X = A (deaths from A), reservoir on B
c0, K = 1e-3, 30.0
worst = 0
for kx in (0.0, 0.25*kd2*fA, 0.5*kd2*fA, 1.0*kd2*fA):
    tons = []
    for K in (0.0, 5.0, 30.0, 300.0):
        ton, D = cycle(c0, K=K, kd1=kd1, kd2=kd2, kx=kx)
        kap2 = k2t + 2*fA*kx*(D-1)
        pred = kP*D/(kap2*c0)*np.log(1 + kap2*c0/(D*k1t))
        worst = max(worst, abs(ton/pred-1)); tons.append(ton)
    print(f'4. cross-deact kx/(kd2 fA) = {kx/(kd2*fA):.2f}: TON at K=0,5,30,300 =', ' '.join(f'{t:.1f}' for t in tons))
print(f'   closed form max rel dev {worst:.1e}')
# 5. dimeric reservoir 2X <-> X2, turnover kP X, death kd1 X + kd2 X^2 (single-state lumped cycle)
def dimer_ode(c0, Kd, kP_, kd1_, kd2_, kex=1e3):
    def rhs(t, y):
        X, X2, P = y
        rd = kex*(Kd*X*X - X2)
        return [-2*rd - kd1_*X - kd2_*X*X, rd, kP_*X]
    X0 = (np.sqrt(1+8*Kd*c0)-1)/(4*Kd) if Kd > 0 else c0
    sol = solve_ivp(rhs, (0, 1e14), [X0, (c0-X0)/2, 0], **opts)
    return sol.y[2, -1]/c0
def dimer_cf(c0, Kd, kP_, kd1_, kd2_):
    X0 = (np.sqrt(1+8*Kd*c0)-1)/(4*Kd)
    return kP_/c0*(4*Kd*X0/kd2_ + (1/kd2_)*(1 - 4*Kd*kd1_/kd2_)*np.log(1 + kd2_*X0/kd1_))
worst = 0
for c0 in (1e-5, 1e-4, 1e-3, 1e-2):
    for Kd in (10.0, 1e3, 1e5):
        a, b = dimer_ode(c0, Kd, 1.0, 1e-4, 1.0), dimer_cf(c0, Kd, 1.0, 1e-4, 1.0)
        worst = max(worst, abs(a/b-1))
sl = np.log(dimer_cf(1e-1, 1e5, 1, 1e-4, 1)/dimer_cf(1e-2, 1e5, 1, 1e-4, 1))/np.log(10)
print(f'5. dimeric reservoir closed form (12 points) max rel dev {worst:.1e}; loading slope at high loading {sl:.3f}')
# also: with first-order death only the dimer is a pendant reservoir -> TON = kP/kd1
print('   first-order death only, Kd = 0, 1e3, 1e5:', [round(dimer_ode(1e-3, Kd, 1.0, 1e-4, 0.0), 4) for Kd in (1e-12, 1e3, 1e5)])
# 6. bimetallic turnover: P flux kP2 F^2, death kd1 F; TON = kP2 c0/(2 kd1 D)
def bimet(c0, D, kP2=1e3, kd1_=1e-3):
    sol = solve_ivp(lambda t, y: [-kd1_*y[0]/D, kP2*(y[0]/D)**2], (0, 1e14), [c0, 0], **opts)
    return sol.y[1, -1]/c0, kP2*c0/(2*kd1_*D)
print('6. bimetallic TON(D) ODE vs closed form:', [tuple(round(v, 4) for v in bimet(1e-3, D)) for D in (1, 4, 16)])
