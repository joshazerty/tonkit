"""T1 check - no-go theorem for linear networks (project 22, P1).

Network (one catalyst molecule, all steps first order in catalyst):
  on-cycle   A <-> B (k1*S, km1),  B -> C (k2),  C -> A + P (k3)      [C = resting state]
  dead ends  A -> D1 (kdA),  C -> D2 (kdC)
  reservoirs R1 <-> C   (pendant on the resting state; entry rate may be time dependent)
             B <-> R2 <-> R3  (two-species pendant chain on B)

Theorem: the law of N (turnovers before death), the dead-end split and the visit
counts are the same with and without the reservoirs; only the clock changes.

Checks
  1. exact P(N=n) from the jump chain (matrix formula), with and without reservoirs
  2. vectorised Gillespie (2e5 molecules each), constant reservoir rates
  3. same, with a time-dependent reservoir entry rate k_on(t) (thinning)
  4. mean lifetime: <tau> = <tau0> + sum_a K_a <T_a0>   (exact corollary)
"""
import numpy as np
from scipy import stats

rng = np.random.default_rng(20261012)

# ---------------- parameters (arbitrary units, s^-1) ----------------
S = 1.0
k1, km1, k2, k3 = 5.0, 1.0, 4.0, 1.0
kdA, kdC = 0.10, 0.02
kon1, koff1 = 3.0, 0.5           # R1 on C : K1 = 6
kon2, koff2 = 2.0, 1.0           # R2 on B : K2 = 2
k23, k32 = 0.5, 0.25             # R2 <-> R3 : K23 = 2  -> B-attached reservoir ratio = 2*(1+2) = 6

# state indices
A, B, C, R1, R2, R3, D1, D2 = range(8)
names = ['A', 'B', 'C', 'R1', 'R2', 'R3', 'D1', 'D2']


def rate_matrix(with_res=True):
    """K[x, y] = rate x -> y ; NU[x, y] = products released on that jump."""
    K = np.zeros((8, 8)); NU = np.zeros((8, 8), dtype=int)
    K[A, B] = k1 * S; K[B, A] = km1; K[B, C] = k2; K[C, A] = k3; NU[C, A] = 1
    K[A, D1] = kdA; K[C, D2] = kdC
    if with_res:
        K[C, R1] = kon1; K[R1, C] = koff1
        K[B, R2] = kon2; K[R2, B] = koff2; K[R2, R3] = k23; K[R3, R2] = k32
    return K, NU


def exact_N_distribution(K, NU, start=A, nmax=400):
    """P(N=n), n=0..nmax, and dead-end split, from the embedded jump chain.
    Transient states T, absorbing D. Jump matrix split into product-free (M0) and
    product-forming (M1) parts: P(N=n) = e^T [(I-M0)^-1 M1]^n (I-M0)^-1 b."""
    q = K.sum(1)
    trans = [i for i in range(8) if q[i] > 0]
    absb = [i for i in range(8) if q[i] == 0]
    idx = {s: j for j, s in enumerate(trans)}
    n = len(trans)
    M0 = np.zeros((n, n)); M1 = np.zeros((n, n)); Bm = np.zeros((n, len(absb)))
    for s in trans:
        for t in range(8):
            if K[s, t] == 0:
                continue
            p = K[s, t] / q[s]
            if t in idx:
                (M1 if NU[s, t] else M0)[idx[s], idx[t]] += p
            else:
                Bm[idx[s], absb.index(t)] += p
    F = np.linalg.inv(np.eye(n) - M0)
    G = F @ M1
    v = np.zeros(n); v[idx[start]] = 1.0
    pN = []; w = v.copy()
    for _ in range(nmax + 1):
        pN.append((w @ F @ Bm).sum()); w = w @ G
    split = v @ np.linalg.inv(np.eye(n) - M0 - M1) @ Bm
    return np.array(pN), dict(zip([names[i] for i in absb], split))


def mean_times(K, start=A):
    """Expected total time in each transient state before absorption (exact)."""
    q = K.sum(1)
    trans = [i for i in range(8) if q[i] > 0]
    Q = K[np.ix_(trans, trans)] - np.diag(q[trans])
    v = np.zeros(len(trans)); v[trans.index(start)] = 1.0
    T = v @ np.linalg.inv(-Q)
    return dict(zip([names[i] for i in trans], T))


def gillespie(K, NU, nmol=200_000, start=A, kon_t=None, kmax=None, maxsteps=200_000):
    """Vectorised Gillespie for independent molecules. If kon_t is given, the C->R1
    entry rate is time dependent, k(t) = kon_t(t) <= kmax, handled by thinning."""
    K = K.copy()
    if kon_t is not None:
        K[C, R1] = kmax                       # proposal rate; acceptance k(t)/kmax
    q = K.sum(1)
    P = np.zeros_like(K)
    nz = q > 0
    P[nz] = K[nz] / q[nz, None]
    cum = np.cumsum(P, axis=1)
    state = np.full(nmol, start); N = np.zeros(nmol, dtype=np.int64); t = np.zeros(nmol)
    alive = q[state] > 0
    for _ in range(maxsteps):
        ia = np.nonzero(alive)[0]
        if ia.size == 0:
            break
        s = state[ia]
        t[ia] += rng.exponential(1.0 / q[s])
        u = rng.random(ia.size)
        new = (u[:, None] < cum[s]).argmax(1)
        if kon_t is not None:                 # thinning of the C -> R1 proposal
            prop = (s == C) & (new == R1)
            if prop.any():
                acc = rng.random(prop.sum()) < kon_t(t[ia][prop]) / kmax
                rej = np.nonzero(prop)[0][~acc]
                new[rej] = C                  # fictitious self-jump
        N[ia] += NU[s, new]
        state[ia] = new
        alive[ia] = q[new] > 0
    return N, state, t


def compare(label, N0, Nr):
    m = max(N0.max(), Nr.max()) + 1
    h0 = np.bincount(N0, minlength=m); hr = np.bincount(Nr, minlength=m)
    keep = (h0 + hr) >= 10
    table = np.vstack([np.r_[h0[keep], h0[~keep].sum()], np.r_[hr[keep], hr[~keep].sum()]])
    table = table[:, table.sum(0) > 0]
    chi2, p, dof, _ = stats.chi2_contingency(table)
    ks = stats.ks_2samp(N0, Nr)
    print(f'  {label}: mean {N0.mean():.3f} vs {Nr.mean():.3f}; sd {N0.std():.3f} vs {Nr.std():.3f}; '
          f'chi2 p = {p:.3f} (dof {dof}); KS p = {ks.pvalue:.3f}')
    return p


if __name__ == '__main__':
    K0, NU = rate_matrix(False); Kr, _ = rate_matrix(True)
    p0, split0 = exact_N_distribution(K0, NU)
    pr, splitr = exact_N_distribution(Kr, NU)
    n = np.arange(len(p0))
    print('1. Exact jump-chain distribution of N')
    print(f'   max |P0(n) - PR(n)| = {np.abs(p0 - pr).max():.2e};  sum P = {p0.sum():.12f}')
    print(f'   <N> = {np.dot(n, p0):.6f} (no reservoir) vs {np.dot(n, pr):.6f} (reservoirs)')
    print(f'   dead-end split: {split0}  vs  {splitr}')
    T0 = mean_times(K0); Tr = mean_times(Kr)
    tau0 = sum(T0.values()); taur = sum(Tr.values())
    K1 = kon1 / koff1; KB = (kon2 / koff2) * (1 + k23 / k32)
    pred = tau0 + K1 * T0['C'] + KB * T0['B']
    print(f'   <tau>: no reservoir {tau0:.4f}; with reservoirs {taur:.4f}; '
          f'corollary tau0 + K1*T_C + K_B*T_B = {pred:.4f}')
    print(f'   time in C+R1 / time in C (no res) = {(Tr["C"] + Tr["R1"]) / T0["C"]:.4f} (1+K1 = {1 + K1})')

    print('2. Gillespie, constant reservoir rates (2e5 molecules each)')
    N0, s0, t0 = gillespie(K0, NU)
    Nr, sr, tr = gillespie(Kr, NU)
    compare('N distribution', N0, Nr)
    print(f'   D2 fraction {np.mean(s0 == D2):.4f} vs {np.mean(sr == D2):.4f} (exact {split0["D2"]:.4f})')
    print(f'   mean lifetime {t0.mean():.3f} vs {tr.mean():.3f} (exact {tau0:.3f}, {taur:.3f})')

    print('3. Gillespie, time-dependent entry rate k_on(t) = 3(1 + sin(t/3))  (thinning)')
    kon_t = lambda tt: 3.0 * (1.0 + np.sin(tt / 3.0))
    Nt, st, tt = gillespie(Kr, NU, kon_t=kon_t, kmax=6.0)
    compare('N distribution', N0, Nt)
    print(f'   D2 fraction {np.mean(st == D2):.4f};  mean lifetime {tt.mean():.3f}')

    # save the exact distributions for the figure
    np.savetxt('t1_exact_N_distribution.csv', np.c_[n, p0, pr], delimiter=',',
               header='n,P_no_reservoir,P_with_reservoirs', comments='')
    np.savez_compressed('t1_gillespie_samples.npz', N0=N0, Nr=Nr, Nt=Nt, t0=t0, tr=tr, tt=tt)
