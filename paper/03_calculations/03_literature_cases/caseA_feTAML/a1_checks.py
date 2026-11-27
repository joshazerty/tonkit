"""A1: Fe-TAML (Ma et al., ACS Sustainable Chem. Eng. 2024, 12, 14482) - what the published constants can and cannot test.

Constants (main text, eq 6, consumption form -d[NT7]/dt = ki[AC] + k2i[AC]^2 + koi[H2O2][AC]):
ki = 2.7e-4 s^-1, k2i = 4.1e3 M^-1 s^-1, koi = 0.73 M^-1 s^-1 (all catalyst taken as AC at high H2O2, no substrate).
(1) The '16.4 % bimolecular share at 100 nM NT7': instantaneous ratio vs integrated fraction of NT7 that dies by the
    k2i path during a full decay, at the H2O2 levels used (1 mM, Fig. 6a; 3.5 mM, Fig. 6c).
(2) TONs of Fig. 6a inset (1245 at 10 nM, 195 at 100 nM; ofloxacin 2e-5 M -> caps 2000, 200): with turnover first
    order in AC, TON_inf(c0)/TON_inf(0) = ln(1+rho)/rho, rho = k2i c0/(ki + koi[H2O2]); check whether the reported
    pair is explained by capping alone.
(3) Ceiling of any reservoir gain (T3): rho/ln(1+rho) at 10 nM, 100 nM, 1 uM.
"""
import json, os
import numpy as np
from scipy.optimize import brentq

HERE = os.path.dirname(os.path.abspath(__file__))
ki, k2i, koi = 2.7e-4, 4.1e3, 0.73
out = {}
rows = []
for H in (1e-3, 2.5e-3, 3.5e-3):
    k1 = ki + koi * H
    for c in (1e-8, 1e-7):
        rho = k2i * c / k1
        inst = k2i * c / (k1 + k2i * c)
        integ = 1 - np.log1p(rho) / rho
        rows.append(dict(H2O2_M=H, NT7_M=c, rho=rho, share_instantaneous=inst, share_integrated=integ))
out["bimolecular_share"] = rows
# (2) capping
S0 = 2e-5
H = 1e-3; k1 = ki + koi * H
phi = lambda c: np.log1p(k2i * c / k1) / (k2i * c / k1)
cap = lambda c: S0 / c
# infer TON_inf(10 nM) from the reported capped TON (first-order-in-substrate closed batch), predict 100 nM
t10 = -cap(1e-8) * np.log1p(-1245 / cap(1e-8))
t100_inf = t10 * phi(1e-7) / phi(1e-8)
t100_cap = cap(1e-7) * (1 - np.exp(-t100_inf / cap(1e-7)))
out["capping"] = dict(cap_10nM=cap(1e-8), cap_100nM=cap(1e-7), TON_inf_10nM_inferred=t10, TON_inf_100nM_predicted=t100_inf,
                      TON_cap_100nM_predicted=t100_cap, TON_cap_100nM_reported=195,
                      catalyst_limited_ratio_100_over_10=phi(1e-7) / phi(1e-8), reported_ratio=195 / 1245)
out["reservoir_ceiling"] = {f"{c*1e9:g} nM": (k2i * c / k1) / np.log1p(k2i * c / k1) for c in (1e-8, 1e-7, 1e-6)}
json.dump(out, open(os.path.join(HERE, "out", "a1_checks.json"), "w"), indent=1)
print(json.dumps(out, indent=1))
