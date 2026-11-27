"""Independent stochastic check of Theorem 1 for a reservoir whose rates depend on OTHER molecules
(dimeric resting state 2A <-> A2) plus time-dependent rates with a per-state common factor (condition B).
Many-molecule Gillespie with thinning; each molecule's net turnover count is recorded and compared with
the exact single-molecule geometric law of the reservoir-free network."""
import numpy as np, math
from scipy.stats import chisquare, ks_2samp
rng = np.random.default_rng(2026)
k1, k2, kdA, kdB = 1.0, 0.5, 0.02, 0.03          # A->B, B->A+P, A->dead, B->dead
kdim, kdiss = 0.002, 0.2                          # per pair; per dimer
fA = lambda t: 1 + 0.8*math.sin(0.3*t)            # common factor on all exits of A (not the dimerisation)
fB = lambda t: 1 + 0.5*math.cos(0.11*t)
fmaxA, fmaxB = 1.8, 1.5
s = (k1/(k1+kdA))*(k2/(k2+kdB))                   # survival per cycle
def run(n0, dimer=True, tdep=True):
    st = np.zeros(n0, int); N = np.zeros(n0, int); partner = -np.ones(n0, int)
    A = list(range(n0)); posA = {i:i for i in range(n0)}; B = []; posB = {}; dimers = []
    def rem(lst, pos, i):
        j = pos.pop(i); last = lst.pop()
        if last != i: lst[j] = last; pos[last] = j
    def add(lst, pos, i): pos[i] = len(lst); lst.append(i)
    t = 0.0; done = []
    while A or B or dimers:
        nA, nB, nD = len(A), len(B), len(dimers)
        cA = (fmaxA if tdep else 1)*(k1+kdA)*nA
        cB = (fmaxB if tdep else 1)*(k2+kdB)*nB
        cdim = kdim*nA*(nA-1)/2 if dimer else 0.0
        cdis = kdiss*nD
        tot = cA+cB+cdim+cdis
        t += rng.exponential(1/tot); u = rng.random()*tot
        if u < cA:
            if tdep and rng.random() > fA(t)/fmaxA: continue      # thinning
            i = A[rng.integers(nA)]
            rem(A, posA, i)
            if rng.random() < k1/(k1+kdA): add(B, posB, i)
            else: done.append(N[i])
        elif u < cA+cB:
            if tdep and rng.random() > fB(t)/fmaxB: continue
            i = B[rng.integers(nB)]
            rem(B, posB, i)
            if rng.random() < k2/(k2+kdB): N[i] += 1; add(A, posA, i)
            else: done.append(N[i])
        elif u < cA+cB+cdim:
            a = rng.choice(nA, 2, replace=False); i, j = A[a[0]], A[a[1]]
            rem(A, posA, i); rem(A, posA, j); dimers.append((i, j))
        else:
            d = rng.integers(nD); i, j = dimers[d]; dimers[d] = dimers[-1]; dimers.pop()
            add(A, posA, i); add(A, posA, j)
    return np.array(done), t

samples, samples0, tends = [], [], []
for r in range(160):
    x, te = run(300); samples.append(x); tends.append(te)
for r in range(60):
    x, te = run(300, dimer=False); samples0.append(x)
X = np.concatenate(samples); X0 = np.concatenate(samples0)
nmax = 60
obs = np.bincount(np.minimum(X, nmax), minlength=nmax+1)
pexp = np.array([s**k*(1-s) for k in range(nmax)] + [s**nmax])
print(f'{len(X)} molecules with dimer reservoir + time-dependent rates; mean N = {X.mean():.3f} (exact {s/(1-s):.3f}), '
      f'var {X.var():.2f} (exact {s/(1-s)**2:.2f})')
print('chi2 vs exact geometric:', chisquare(obs, pexp*len(X)))
print('KS vs no-dimer simulation:', ks_2samp(X, X0))
print('mean final time with dimer reservoir:', np.mean(tends))
