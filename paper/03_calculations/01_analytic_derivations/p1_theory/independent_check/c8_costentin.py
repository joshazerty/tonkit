"""Method check: reproduce Costentin et al., ACS Catal. 2022, 12, 6246 (one-electron reductive-quenching
scheme, Schemes 1a/2) with a full mass-action ODE model (no steady-state assumption), and test:
 (1) eq 4, ideal-system TON(t) polynomial;
 (2) Table 1, catalyst degradation: TON_lim,c = 1/p_c, p_c = k_c/(k[Sox]), independent of [Cat]0, [PS]0
     and of back electron transfer (our Theorem 1: the back-ET loop Cat_red -> Cat_ox -> Cat_red is a pendant
     excursion with a time-dependent rate, since SD.+ accumulates);
 (3) Table 1, PS.- degradation: TON_lim,i = (gamma/p_betc)[-1 + sqrt(1 + 2 p_betc/(gamma p_i))].
Rate constants: Table 2 (TATA+ column), [SD] = 0.076 M."""
import numpy as np
from scipy.integrate import solve_ivp
from scipy.optimize import brentq
kb, kQ, kbet, kbetc, kET, kS, kabs = 7.14e7, 3.6e9, 3.26e9, 2.6e7, 7.35e8, 7.1e3, 3.16e3   # kS = k[Sox] (s-1)
SD = 0.076
pQ = kQ*SD/(kb + kQ*SD)
def model(PS0, Cat0, kc=0.0, ki=0.0, kbetc_=kbetc, tend=1e7, npts=60):
    # y: PS, PS*, PS.-, Cox, Cred, SD.+, P, Cdead, PSdead
    def rhs(t, y):
        PS, PSs, PSm, Cox, Cred, SDp, P, Cd, PSd = y
        r_abs = kabs*PS; r_b = kb*PSs; r_Q = kQ*SD*PSs; r_bet = kbet*PSm*SDp; r_ET = kET*PSm*Cox
        r_betc = kbetc_*Cred*SDp; r_cat = kS*Cred; r_c = kc*Cred; r_i = ki*PSm
        return [-r_abs + r_b + r_bet + r_ET, r_abs - r_b - r_Q, r_Q - r_bet - r_ET - r_i,
                -r_ET + r_betc + r_cat, r_ET - r_betc - r_cat - r_c, r_Q - r_bet - r_betc, r_cat, r_c, r_i]
    ts = np.logspace(-2, np.log10(tend), npts)
    sol = solve_ivp(rhs, (0, tend), [PS0, 0, 0, Cat0, 0, 0, 0, 0, 0], method='LSODA', t_eval=ts,
                    rtol=1e-10, atol=1e-26)
    return sol.t, sol.y[6]/Cat0
# (1) ideal system vs eq 4
PS0, Cat0 = 5e-4, 5e-6
gam = PS0/Cat0; pbet = kbet/kET; pbetc = kbetc*PS0/kS; TOF0 = gam*pQ*kabs
t, ton = model(PS0, Cat0, tend=1e5)
def ton_eq4(t):
    f = lambda x: x + (pbet + pbetc/gam)*x**2/2 + pbet*(pbetc/gam)*x**3/3 - TOF0*t
    return brentq(f, 0, 1e9)
sel = t > 1.0
dev = max(abs(ton[i]/ton_eq4(t[i]) - 1) for i in np.where(sel)[0])
print(f'(1) ideal system, gamma={gam:.0f}, p_bet={pbet:.3f}, p_betc/gamma={pbetc/gam:.2e}, TOF0={TOF0:.4g} s-1: '
      f'max |TON_ODE/TON_eq4 - 1| for t = 1 s..1e5 s = {dev:.1e}  (TON(1e5 s) = {ton[-1]:.0f})')
# (2) catalyst degradation: TON_lim = 1/p_c
for kc in (7.1, 0.71):
    pc = kc/kS
    rows = []
    for PS0_, Cat0_, kb_ in ((5e-4, 5e-6, kbetc), (5e-4, 5e-5, kbetc), (1e-4, 5e-6, kbetc), (5e-4, 5e-6, 100*kbetc), (5e-4, 5e-6, 0.0)):
        t, ton = model(PS0_, Cat0_, kc=kc, kbetc_=kb_, tend=1e10)
        t50 = t[np.argmax(ton >= 0.5*ton[-1])]
        rows.append(f'[PS]0={PS0_:.0e},[Cat]0={Cat0_:.0e},kbetc x{kb_/kbetc:g}: TON {ton[-1]:.2f} (t50 {t50:.2g} s)')
    print(f'(2) p_c = {pc:.0e}: 1/p_c = {1/pc:.1f}\n     ' + '\n     '.join(rows))
# (3) PS.- degradation
for ki in (1.0, 13.2):
    for Cat0_ in (2.5e-6, 1e-5):
        gam_ = PS0/Cat0_; pi = ki/(kET*PS0)
        pred = (gam_/pbetc)*(-1 + np.sqrt(1 + 2*pbetc/(gam_*pi)))
        t, ton = model(PS0, Cat0_, ki=ki, tend=1e10)
        print(f'(3) k_i={ki}, [Cat]0={Cat0_:.1e}: p_i={pi:.2e}, p_betc/(gamma p_i)={pbetc/(gam_*pi):.3g}: '
              f'TON_ODE {ton[-1]:.1f}, Table 1 {pred:.1f} ({ton[-1]/pred-1:+.1e})')
# (4) the residual deviations in (1) and (3) come from Cat_red accumulating (photon flux per catalyst,
#     gamma*pQ*kabs, exceeds k[Sox]); Costentin assumes intermediates do not accumulate. Lower kabs 100x:
kabs = 31.6
TOF0 = gam*pQ*kabs
t, ton = model(PS0, Cat0, tend=1e7)
dev = max(abs(ton[i]/ton_eq4(t[i]) - 1) for i in np.where(t > 10.0)[0])
print(f'(4) kabs/100: eq 4 max dev {dev:.1e}')
for ki in (1.0, 13.2):
    for Cat0_ in (2.5e-6, 1e-5):
        gam_ = PS0/Cat0_; pi = ki/(kET*PS0)
        pred = (gam_/pbetc)*(-1 + np.sqrt(1 + 2*pbetc/(gam_*pi)))
        t, ton = model(PS0, Cat0_, ki=ki, tend=1e12)
        print(f'    k_i={ki}, [Cat]0={Cat0_:.1e}: TON_ODE {ton[-1]:.1f}, Table 1 {pred:.1f} ({ton[-1]/pred-1:+.1e})')
# (5) origin of the residual in (3): PS.- degradation strands one SD.+ per dead PS, so [SD.+] = P + [PS]_dead,
#     not P. Integrating dP/dL = (kET Cat0/ki) kS/(kS + kbetc (P + L)), L = PS lost, L: 0 -> PS0:
for ki in (1.0, 13.2):
    for Cat0_ in (2.5e-6, 1e-5):
        sol = solve_ivp(lambda L, P: [(kET*Cat0_/ki)*kS/(kS + kbetc*(P[0] + L))], (0, PS0), [0.0], rtol=1e-12, atol=1e-20)
        print(f'(5) k_i={ki}, [Cat]0={Cat0_:.1e}: corrected TON_lim,i = {sol.y[0,-1]/Cat0_:.1f}')
