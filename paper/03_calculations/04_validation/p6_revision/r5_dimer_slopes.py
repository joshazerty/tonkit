"""P6 revision check (M8): local loading slope of TON_inf for a dimeric reservoir 2X <=> X2 (K_dim, M^-1) with turnover kP X
and death kd1 X + kd2 X^2 (SI closed form). The slope depends on K_dim c0 and on g = (kd2/kd1)/K_dim, so the quoted slopes need both.
"""
import numpy as np

def ton(c0, K, kd1, kd2, kP=1.0):
    X0 = (np.sqrt(1 + 8*K*c0) - 1)/(4*K)
    return kP/c0*(4*K*X0/kd2 + (1/kd2)*(1 - 4*K*kd1/kd2)*np.log1p(kd2*X0/kd1))

def slope(c0, K, kd1, kd2, h=1e-4):
    return (np.log(ton(c0*(1+h), K, kd1, kd2)) - np.log(ton(c0*(1-h), K, kd1, kd2)))/(np.log1p(h) - np.log1p(-h))

kd1 = 1.0
for g in (0.01, 0.172, 1.0, 10.0):
    K = 1e4/g  # kd2/kd1 = 1e4 M^-1 as in the SI; K_dim = (kd2/kd1)/g
    kd2 = 1e4*kd1
    s = [slope(x/K, K, kd1, kd2) for x in (1e2, 1e4, 1e6)]
    print(f"g = {g:6.3g} (K_dim = {K:.3g} M^-1): slopes at K_dim c0 = 1e2, 1e4, 1e6: " + ", ".join(f"{v:+.3f}" for v in s))
