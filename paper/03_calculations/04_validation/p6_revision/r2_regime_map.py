"""P6 revision check (M9): where does the best fast reservoir beat a batch by more than 5 %?

Mixed-order closed form at a horizon (SI eq S-mixed horizon):
  P(T; D) proportional to D ln[1 + (rho/D)(1 - exp(-gamma/D))],  rho = beta/gamma.
Product gain = max_D P(T;D) / P(T;1). Grid over beta (second-order deaths possible in T) and gamma (first-order).
"""
import numpy as np
from scipy.optimize import minimize_scalar

def P(D, beta, gamma):
    rho = beta/gamma
    return D*np.log1p((rho/D)*(-np.expm1(-gamma/D)))

def best_gain(beta, gamma):
    r = minimize_scalar(lambda l: -P(np.exp(l), beta, gamma), bounds=(0, np.log(1e7)), method="bounded")
    return max(-r.fun, P(1.0, beta, gamma))/P(1.0, beta, gamma)

betas = np.geomspace(1, 1e3, 61); gammas = np.geomspace(1e-3, 1e3, 61)
G = np.array([[best_gain(b, g) for g in gammas] for b in betas])
# smallest beta with gain > 1.05 for each gamma
print("gamma   rho_at_thresh  beta_min(gain>5%)")
for j, g in enumerate(gammas[::6]):
    col = G[:, j*6]; idx = np.argmax(col > 1.05) if np.any(col > 1.05) else None
    print(f"{g:8.3g}  {betas[idx]/g if idx is not None else float('nan'):10.3g}  {betas[idx] if idx is not None else float('nan'):8.3g}")
print("global min beta with gain > 5%:", betas[np.where((G > 1.05).any(axis=1))[0][0]])
for b, g in [(3, 10), (5, 5), (9, 1e-3), (9, 90), (3, 1), (2, 2), (4, 4)]:
    print(f"beta={b}, gamma={g}, rho={b/g:.3g}: gain {best_gain(b, g):.4f}")
# largest gain with rho <= 0.1
mask = (betas[:, None]/gammas[None, :]) <= 0.1
print("max gain at rho<=0.1:", G[mask].max())
