"""Independent check of Theorem 1 (T1) and Corollary 2.
Exact per-molecule CTMC on (state, net turnover count n), solved by sparse linear algebra,
WITH the reservoirs present (no censoring argument used). Compares P(N=n, dead end j) with and
without three pendant reservoirs of different topology, and the mean lifetime with Eq. (life)."""
import numpy as np, scipy.sparse as sp, scipy.sparse.linalg as spl
rng = np.random.default_rng(7)

def build(with_res, M=600):
    # live states: cycle I0..I3; reservoirs R1 (on I0), R2a-R2b chain (on I2), R3a->R3b loop (on I1)
    live = ['I0','I1','I2','I3'] + (['R1','R2a','R2b','R3a','R3b'] if with_res else [])
    idx = {s:i for i,s in enumerate(live)}
    # (from, to, rate, nu)
    tr = [('I0','I1',2.0,0),('I1','I0',0.7,0),('I1','I2',1.3,0),('I2','I1',0.4,0),
          ('I2','I3',3.0,0),('I3','I2',0.5,0),('I3','I0',1.1,+1),('I0','I3',0.15,-1)]
    deaths = [('I1','d1',0.06),('I3','d2',0.03)]
    if with_res:
        tr += [('I0','R1',1.8,0),('R1','I0',0.3,0),                     # K = 6
               ('I2','R2a',0.9,0),('R2a','I2',0.5,0),('R2a','R2b',0.8,0),('R2b','R2a',0.2,0),
               ('I1','R3a',0.25,0),('R3a','R3b',0.05,0),('R3b','I1',0.1,0)]  # irreversible loop
    L = len(live); nN = 2*M+1
    def k(s, n): return idx[s]*nN + (n+M)
    rows, cols, vals = [], [], []
    out = np.zeros(L*nN)
    for (a,b,r,nu) in tr:
        for n in range(-M, M+1):
            m = n+nu
            out[k(a,n)] += r
            if -M <= m <= M:
                rows.append(k(b,m)); cols.append(k(a,n)); vals.append(r)
    for (a,d,r) in deaths:
        for n in range(-M, M+1): out[k(a,n)] += r
    A = sp.csr_matrix((vals,(rows,cols)), shape=(L*nN, L*nN)) - sp.diags(out)
    b = np.zeros(L*nN); b[k('I0',0)] = -1.0
    tau = spl.spsolve(A.tocsc(), b)          # expected occupation times
    dist = {}
    for (a,d,r) in deaths:
        dist[d] = np.array([tau[k(a,n)]*r for n in range(-M,M+1)])
    T_I = {s: sum(tau[k(s,n)] for n in range(-M,M+1)) for s in live}
    return dist, T_I, np.arange(-M,M+1)

d0, T0, n = build(False)
d1, T1, _ = build(True)
for j in ('d1','d2'):
    print(j, 'P(dead end) without/with:', d0[j].sum(), d1[j].sum(), ' max|dP| =', np.abs(d0[j]-d1[j]).max())
p0 = d0['d1']+d0['d2']; p1 = d1['d1']+d1['d2']
print('total mass', p0.sum(), p1.sum(), ' mean N', (n*p0).sum(), (n*p1).sum(),
      ' var N', (n**2*p0).sum()-(n*p0).sum()**2, (n**2*p1).sum()-(n*p1).sum()**2)
print('max |P0(N=n) - P1(N=n)| =', np.abs(p0-p1).max(), ' P(N<0) =', p0[n<0].sum())
# Corollary: <tau> = <tau0> + sum_a K_a <T_a^0>
K_I0 = 1.8/0.3
K_I2 = (0.9/0.5)*(1+0.8/0.2)                 # chain equilibrium [R2a+R2b]/[I2]
K_I1 = 0.25*(1/0.05+1/0.1)                   # kappa * mean excursion time
life0 = sum(T0.values()); life1 = sum(T1.values())
pred = life0 + K_I0*T0['I0'] + K_I2*T0['I2'] + K_I1*T0['I1']
print(f'lifetime without {life0:.6f}, with {life1:.6f}, corollary {pred:.6f}, rel diff {life1/pred-1:.1e}')
print('time in competent states unchanged:', {s: (round(T0[s],6), round(T1[s],6)) for s in T0})
