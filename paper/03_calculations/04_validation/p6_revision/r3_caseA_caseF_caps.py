"""P6 revision checks (S2, S4): cap correction for Fe-TAML (Case A) as for Case F; Case F sensitivity
to a horizon-limited 1-ppm TON.

Cap correction (SI Case F): TON_cap = cap [1 - exp(-TON_inf / cap)]  ->  TON_inf = -cap ln(1 - TON_cap / cap).
Mixed-order inversion (Case F): TON_inf(c) = tau1 ln(1 + c/c*) / (c/c*); gain(D) = D ln(1 + u/D) / ln(1 + u), u = c/c*.
"""
import numpy as np
from scipy.optimize import brentq

def cap_corr(ton, cap):
    return -cap*np.log(1 - ton/cap)

print("Case A (Ma 2024, ofloxacin 2e-5 M): caps 2000 (10 nM), 200 (100 nM)")
t10 = cap_corr(1245, 2000)
for t100 in (190, 195, 199):
    t = cap_corr(t100, 200)
    print(f"  TON_cap 1245 -> {t10:.0f};  TON_cap {t100} -> {t:.0f};  ratio {t/t10:.3f};  s = {np.log10(t/t10):+.2f}")
print("  raw ratio 195/1245 = %.3f, s_raw = %+.2f" % (195/1245, np.log10(195/1245)))

print("\nCase F (Nascimento 2019, nG(C1), 1 and 50 ppm, cap 1e6 and 2e4)")
T1 = cap_corr(27800, 1e6); T50 = cap_corr(6500, 2e4)
def invert(T1, T50, r=50.0):
    ratio = T50/T1
    f = lambda lu: np.log1p(r*np.exp(lu))/(r*np.log1p(np.exp(lu))) - ratio
    u1 = np.exp(brentq(f, np.log(1e-6), np.log(1e4)))
    tau1 = T1*u1/np.log1p(u1)
    return u1, tau1
for mult in (1.0, 1.5, 2.0, 3.0):
    u1, tau1 = invert(T1*mult, T50)
    u50 = 50*u1
    G10 = 10*np.log1p(u50/10)/np.log1p(u50); ceil = u50/np.log1p(u50)
    print(f"  1-ppm TON x{mult}: c* = {1/u1:.2f} ppm, tau1 = {tau1:.0f}, G(D=10, 50 ppm) = {G10:.2f}, ceiling {ceil:.2f}")
