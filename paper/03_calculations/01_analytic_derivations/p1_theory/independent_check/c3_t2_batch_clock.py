"""Independent check of T2 (Prop. batch and Prop. clock) with a model different from the SI's:
3-state cycle A+S<=>B (k1,km1), B->C (k2), C->A+P (k3); deaths A->D (kdA), C->D (kdC).
Reservoirs: A+L<=>AL (L in excess), C+P<=>CP (product inhibition), slow full reservoir on B,
A+2S<=>AS2 (depth falls as S is consumed: HBpin-type).  Negative control: reservoir with a death
channel (not pendant)."""
import numpy as np
from scipy.integrate import solve_ivp, quad
from scipy.optimize import brentq
import mpmath
k1, km1, k2, k3, kdA, kdC = 2e3, 5.0, 3.0, 8.0, 0.4, 1e-3
S0 = 0.05
def eps_of_S(S):
    # quasi-stationary flux ratio J_D/J_P of the reservoir-free cycle at substrate S (linear algebra)
    Q = np.array([[-(k1*S+kdA), km1, k3],
                  [k1*S, -(km1+k2), 0],
                  [0, k2, -(k3+kdC)]])
    # principal eigenvector of the live block (quasi-stationary distribution)
    w, V = np.linalg.eig(Q); v = np.real(V[:, np.argmax(np.real(w))]); v = v/v.sum()
    return (kdA*v[0]+kdC*v[2])/(k3*v[2])
def P_pred(c0):
    f = lambda P: c0 - quad(lambda p: eps_of_S(S0-p), 0, P, limit=200)[0]
    return S0 if f(S0*(1-1e-12)) > 0 else brentq(f, 0, S0*(1-1e-12), xtol=1e-16)
def run(c0, KL=0.0, kexL=1e3, KP=0.0, kexP=1e3, Bres=None, KS2=0.0, kexS=1e2, kdR=0.0):
    # y: A B C AL CP RB AS2 S P D
    KbR, kexB, full = Bres if Bres else (0.0, 1.0, False)
    def rhs(t, y):
        A,B,C,AL,CP,RB,AS2,S,P,D = y
        r1 = k1*A*S - km1*B; r2 = k2*B; r3 = k3*C
        rL = kexL*(KL*A - AL); rP = kexP*(KP*C*P - CP); rB = kexB*(KbR*B - RB)
        rS = kexS*(KS2*A*S*S - AS2)
        dA = -r1 + r3 - kdA*A - rL - rS
        dB = r1 - r2 - rB
        dC = r2 - r3 - kdC*C - rP
        return [dA, dB, dC, rL - kdR*AL, rP, rB, rS, -r1 - 2*rS, r3 - rP, kdA*A + kdC*C + kdR*AL]
    y0 = [c0,0,0,0,0,0,0,S0,0,0]
    if full: y0 = [0,0,0,0,0,c0,0,S0,0,0]
    sol = solve_ivp(rhs, (0, 1e9), y0, method='LSODA', rtol=1e-11, atol=1e-20, dense_output=False)
    y = sol.y[:, -1]
    live = y[:7].sum()
    return y[8] + y[4], live, sol
print('closed batch: P_inf / P_inf(no reservoir) - 1')
for c0 in (1e-5, 5e-5, 2e-4):
    Pp = P_pred(c0); P0, live0, _ = run(c0)
    print(f' c0={c0:.0e}: conversion {P0/S0:.3f}; ODE vs QSS prediction {P0/Pp-1:+.1e} (c0/S0={c0/S0:.0e}); live left {live0:.1e}')
    devs = {}
    devs['A+L fast K=50'] = run(c0, KL=50)[0]
    devs['A+L slow (1e-3) K=50'] = run(c0, KL=50, kexL=1e-3)[0]
    devs['C+P adduct K_P=1e4/M'] = run(c0, KP=1e4)[0]
    devs['B reservoir K=20, slow 1e-3, full'] = run(c0, Bres=(20.0, 1e-3, True))[0]
    devs['A+2S adduct K=4e4/M^2 (D up to 101)'] = run(c0, KS2=4e4)[0]
    devs['NEG CONTROL: A+L K=50 with R->dead 1e-3'] = run(c0, KL=50, kdR=1e-3)[0]
    for k, v in devs.items(): print(f'    {k:42s} {v/P0-1:+.2e}')
# --- external clock: substrate decays uncatalysed, catalyst-limited; reservoir A+L fast ---
print('external clock (S decays, ks): ODE vs Eq. (clock) quadrature vs Psi')
def qss(S):
    Q = np.array([[-(k1*S+kdA), km1, k3],[k1*S, -(km1+k2), 0],[0, k2, -(k3+kdC2)]])
    w, V = np.linalg.eig(Q); v = np.real(V[:, np.argmax(np.real(w))]); return v/v.sum()
kdC2 = 0.0
def ton_clock(ks, KL):
    c0 = 1e-12
    def rhs(t, y):
        A,B,C,AL,S,P,Dd = y
        r1 = k1*A*S - km1*B; r2 = k2*B; r3 = k3*C; rL = 1e3*(KL*A - AL)
        return [-r1 + r3 - kdA*A - rL, r1 - r2, r2 - r3 - kdC2*C, rL, -ks*S, r3, kdA*A+kdC2*C]
    sol = solve_ivp(rhs, (0, 1e10), [c0,0,0,0,S0,0,0], method='LSODA', rtol=1e-10, atol=1e-28)
    return sol.y[5,-1]/c0
def ton_quad(ks, KL):
    tg = np.concatenate([[0], np.logspace(-4, 9, 6000)])
    V = np.array([qss(S0*np.exp(-ks*t)) for t in tg])
    D = 1 + KL*V[:,0]; r = k3*V[:,2]/D; h = kdA*V[:,0]/D
    H = np.concatenate([[0], np.cumsum(0.5*(h[1:]+h[:-1])*np.diff(tg))])
    f = r*np.exp(-H); return np.sum(0.5*(f[1:]+f[:-1])*np.diff(tg))
t0 = ton_clock(0.0, 0.0)
for ks in (1e-5, 1e-4, 1e-3):
    for KL in (0.0, 10.0, 100.0):
        v = qss(S0); D = 1 + KL*v[0]; r = k3*v[2]; eps0 = kdA*v[0]/(k3*v[2]); tau0 = 1/(eps0*r)
        z = ks*D*tau0       # eps ~ 1/S at high S, so lambda = ks
        psi = float(mpmath.re((1/z)*mpmath.exp(1/z)*mpmath.e1(1/z)))
        t = ton_clock(ks, KL); q = ton_quad(ks, KL)
        print(f' ks={ks:.0e} K_L={KL:5.0f}: D={D:7.3f} z={z:7.3f}  ODE {t/t0:.4f}  quadrature {q/t0:.4f}  Psi {psi:.4f}  (ODE/quad-1 {t/q-1:+.1e})')
print('TON0 =', t0)
print('clock equivalence: TON(ks, D) vs TON(D*ks, no reservoir)')
for ks in (1e-4, 1e-3):
    for KL in (10.0, 100.0):
        D = 1 + KL*qss(S0)[0]
        a = ton_clock(ks, KL); b = ton_clock(ks*D, 0.0)
        print(f' ks={ks:.0e} D={D:.3f}: {a:.6f} vs {b:.6f}  rel {a/b-1:+.1e}')
