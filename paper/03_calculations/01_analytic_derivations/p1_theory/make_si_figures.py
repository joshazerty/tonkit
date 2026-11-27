"""Working figures for the P1 SI draft (S1-S7). Not the final paper figures (those are P4).
Palette: reference categorical slots 1-4 (validated: adjacent CVD dE >= 9.1, normal-vision >= 22.9 on white);
aqua/yellow are < 3:1 on white -> every multi-series panel carries a legend and distinct markers.
"""
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from scipy.optimize import minimize_scalar
import mpmath
from p1lib import (integrate, ton_inf_mixed, ton_T_mixed, xstar, slow_release_P, const_feed_P, dosing_bound_P)

C = ['#2a78d6', '#eb6834', '#1baf7a', '#eda100']
INK, INK2, MUTED, GRID = '#0b0b0b', '#52514e', '#898781', '#e1e0d9'
MK = ['o', 's', '^', 'D']
plt.rcParams.update({
    'font.family': 'DejaVu Sans', 'font.size': 8.5, 'axes.edgecolor': '#c3c2b7', 'axes.linewidth': 0.8,
    'axes.labelcolor': INK, 'xtick.color': INK2, 'ytick.color': INK2, 'axes.grid': True, 'grid.color': GRID,
    'grid.linewidth': 0.6, 'grid.linestyle': '-', 'lines.linewidth': 1.6, 'lines.solid_capstyle': 'round',
    'legend.frameon': False, 'legend.fontsize': 7.5, 'axes.titlesize': 9, 'axes.titleweight': 'bold',
    'axes.titlelocation': 'left', 'axes.spines.top': False, 'axes.spines.right': False, 'savefig.dpi': 200})
x_, y_ = xstar(); g_ = 2 * x_ / (1 + x_**2)


def save(fig, name):
    fig.tight_layout()
    fig.savefig(f'figs/{name}.pdf'); fig.savefig(f'figs/{name}.png')
    plt.close(fig)


import os
os.makedirs('figs', exist_ok=True)

# ---------------- S1: T1 no-go ----------------
d = np.loadtxt('t1_exact_N_distribution.csv', delimiter=',', skiprows=1)
s = np.load('t1_gillespie_samples.npz')
fig, ax = plt.subplots(1, 2, figsize=(7.2, 2.8))
n = d[:, 0]
ax[0].plot(n, d[:, 1], color=C[0], label='exact, no reservoir')
ax[0].plot(n, d[:, 2], color=C[1], ls=(0, (1, 1.5)), lw=2.2, label='exact, with reservoirs')
for key, col, mk, lab in (('Nr', C[2], 's', 'Gillespie, reservoirs'), ('Nt', C[3], '^', 'Gillespie, k_on(t)')):
    h = np.bincount(s[key], minlength=200)[:200] / len(s[key])
    ax[0].plot(np.arange(0, 200, 6), h[::6], mk, ms=4.5, color=col, mec='white', mew=0.8, label=lab, ls='none')
ax[0].set_xlim(0, 150); ax[0].set_yscale('log'); ax[0].set_ylim(1e-5, 0.1)
ax[0].set_xlabel('turnovers before death, N'); ax[0].set_ylabel('P(N = n)'); ax[0].legend(loc='upper right')
ax[0].set_title('a  TON distribution: unchanged')
for key, col, lab in (('t0', C[0], 'no reservoir'), ('tr', C[1], 'reservoirs (constant)'), ('tt', C[3], 'reservoirs, k_on(t)')):
    tt = np.sort(s[key]); ccdf = 1 - np.arange(len(tt)) / len(tt)
    ax[1].plot(tt[::50], ccdf[::50], color=col, label=lab)
ax[1].set_xscale('log'); ax[1].set_xlabel('catalyst lifetime, t (model units)'); ax[1].set_ylabel('P(lifetime > t)')
ax[1].legend(loc='lower left'); ax[1].set_title('b  lifetime: stretched')
save(fig, 'S1_T1_nogo')

# ---------------- S2: T2 ----------------
fig, ax = plt.subplots(1, 2, figsize=(7.2, 2.8))
# (a) closed batch: data from t2 script rerun (compact)
from t2_time_dependent_branching import run_P_inf, P_inf_pred
pars = (1e3, 1.0, 0.1, 2e-4); S0 = 0.1
Ks = np.array([0.0, 1.0, 10.0, 100.0])
for j, (kex, full, lab) in enumerate(((1e3, False, 'fast exchange, empty'), (1e-3, False, 'slow exchange, empty'),
                                      (1e-3, True, 'slow exchange, starts full'))):
    base = run_P_inf(S0, 7e-5, pars, 0.0, 1e3, 'B')[0]
    vals = [run_P_inf(S0, 7e-5, pars, K, kex, 'B', full=(full and K > 0))[0] / base - 1 for K in Ks]
    ax[0].plot((Ks + 0.3) * (1.12 ** (j - 1)), 100 * np.array(vals) + 0.04 * (j - 1) * 0, marker=MK[j], color=C[j], ms=5,
               mec='white', mew=0.8, ls=['-', (0, (4, 2)), (0, (1, 1.5))][j], label=lab)
ax[0].set_xscale('log'); ax[0].set_ylim(-1, 1)
ax[0].set_xlabel('K_R + 0.3 (log axis; series offset sideways)'); ax[0].set_ylabel('P∞ change vs no reservoir (%)')
ax[0].set_title('a  closed batch, 46 % conversion'); ax[0].legend(loc='lower left')
# (b) external clock Psi
z = np.logspace(-3, 1.5, 200)
psi = np.array([float((1 / zz) * mpmath.exp(1 / zz) * mpmath.e1(1 / zz)) for zz in z])
ax[1].plot(z, psi, color=C[0], label=r'$\Psi(z) = z^{-1}e^{1/z}E_1(1/z)$')
ax[1].plot(z, 1 - z, color=C[1], ls=(0, (4, 2)), label=r'first order, $1 - z$')
# z = ks * tau_life(K): values from t2 output (K_R = 0, 10, 100 at ks = 1e-6, 1e-5, 1e-4)
tau0 = 1000 / (100 / 101)
pts = []
for ks, row in ((1e-6, (999.0, 989.2, 914.9)), (1e-5, (990.1, 908.5, 594.5)), (1e-4, (914.9, 577.7, 200.6))):
    for K, ton in zip((0, 10, 100), row):
        D0 = 1 + K * 100 / 101
        pts.append((ks * tau0 * D0, ton / 1000))
pts = np.array(pts)
ax[1].plot(pts[:, 0], pts[:, 1], 'o', color=C[2], ms=5, mec='white', mew=0.8, label='ODE (9 runs)')
ax[1].set_xscale('log'); ax[1].set_ylim(0, 1.05); ax[1].set_xlabel(r'$z = \lambda\, D\, \tau_{\mathrm{life},0}$'); ax[1].set_ylabel('TON / TON(no drift)')
ax[1].set_title('b  external clock: reservoir speeds it up'); ax[1].legend(loc='lower left')
save(fig, 'S2_T2_corrections')

# ---------------- S3: T3 ----------------
fig, ax = plt.subplots(1, 3, figsize=(10.0, 2.9))
Dg = np.logspace(0, 4, 200)
for j, rho in enumerate((0.1, 10.0, 1e3)):
    G = [ton_inf_mixed(1, 1, rho, 1, D=D) / ton_inf_mixed(1, 1, rho, 1, D=1) for D in Dg]
    ax[0].plot(Dg, G, color=C[j], label=f'ρ = {rho:g}')
    ax[0].axhline(rho / np.log1p(rho), color=C[j], lw=0.8, ls=(0, (2, 2)))
ax[0].plot(Dg, Dg, color=MUTED, lw=0.8, label='G = D (pure 2nd order)')
ax[0].set_xscale('log'); ax[0].set_yscale('log'); ax[0].set_ylim(0.9, 300)
ax[0].set_xlabel('reservoir depth D = 1 + K_R θ_a'); ax[0].set_ylabel('TON∞ gain G(D)')
ax[0].set_title('a  order rule, mixed order'); ax[0].legend(loc='upper left')
for j, (kdR, lab) in enumerate(((1e-4, 'k_dR = 10⁻⁴ s⁻¹ (does not pay)'), (1e-7, 'k_dR = 10⁻⁷ s⁻¹ (pays)'))):
    T1 = ton_inf_mixed(1, 1e-6, 10, 1e-3, D=1)
    G = [ton_inf_mixed(1, 1e-6, 10, 1e-3, D=D, kdR=kdR) / T1 for D in Dg]
    ax[1].plot(Dg, G, color=C[j], label=lab)
    Ds = x_ * np.sqrt(10 * 1e-3 / kdR) - 0.342
    ax[1].plot([Ds], [ton_inf_mixed(1, 1e-6, 10, 1e-3, D=Ds, kdR=kdR) / T1], MK[j], color=C[j], ms=6, mec='white', mew=0.8)
ax[1].set_xscale('log'); ax[1].set_yscale('log'); ax[1].set_xlabel('D'); ax[1].set_ylabel('TON∞ / TON∞(D = 1)')
ax[1].set_title('b  reservoir that decomposes'); ax[1].legend(loc='lower left')
ax[1].text(0.97, 0.30, 'markers: interior optimum\nD* ≈ 0.505√(k_d2c₀/k_dR) − 0.34', transform=ax[1].transAxes, ha='right', va='top', color=INK2, fontsize=7)
for j, r in enumerate((0.0, 0.25, 0.5, 0.75)):
    G = [ton_inf_mixed(1, 1e-5, 1, 1e-1 * 1, D=D, kx=r) / ton_inf_mixed(1, 1e-5, 1, 1e-1, D=1) for D in Dg]
    ax[2].plot(Dg, G, color=C[j], marker=MK[j], markevery=25, ms=4.5, mec='white', mew=0.8, label=f'k_x/k_d2 = {r:g}')
ax[2].set_xscale('log'); ax[2].set_yscale('log'); ax[2].set_xlabel('D'); ax[2].set_ylabel('TON∞ gain')
ax[2].set_title('c  cross-deactivation X + R'); ax[2].legend(loc='upper left')
save(fig, 'S3_T3_order_rule')

# ---------------- S4: T4 ----------------
fig, ax = plt.subplots(1, 3, figsize=(10.0, 2.9))
for j, beta in enumerate((1e2, 1e4, 1e6)):
    Dd = np.logspace(0, np.log10(50 * np.sqrt(beta)), 300)
    eff = [ton_T_mixed(1, 0, beta, 1, 1, D=D) / np.sqrt(1 / beta) for D in Dd]   # c0 = 1, T = 1, kd2 = beta
    ax[0].plot(Dd / np.sqrt(beta), eff, color=C[j], label=f'β = {beta:.0e}')
ax[0].axvline(x_, color=MUTED, lw=0.8); ax[0].axhline(g_, color=MUTED, lw=0.8)
ax[0].text(x_ * 1.08, 0.08, 'D*/√β = 0.505', color=INK2, fontsize=7)
ax[0].text(0.015, g_ + 0.03, 'efficiency 0.805', color=INK2, fontsize=7)
ax[0].set_xscale('log'); ax[0].set_xlim(0.01, 50); ax[0].set_ylim(0, 1)
ax[0].set_xlabel('D / √β'); ax[0].set_ylabel('TON(T) / dosing bound'); ax[0].set_title('a  fast reservoir')
ax[0].legend(loc='upper right', title='curves coincide', title_fontsize=7)
kT = np.logspace(-1, 2.5, 200)
for j, beta in enumerate((1e2, 1e4, 1e6)):
    eff = [slow_release_P(1, beta, 1, k, 1) / np.sqrt(1 / beta) for k in kT]
    ax[1].plot(kT, eff, color=C[j], label=f'β = {beta:.0e}')
ax[1].axvline(2.513, color=MUTED, lw=0.8); ax[1].text(2.7, 0.93, 'k_off T = 2.51', color=INK2, fontsize=7)
ax[1].set_xscale('log'); ax[1].set_ylim(0, 1); ax[1].set_xlabel('k_off T'); ax[1].set_ylabel('TON(T) / dosing bound')
ax[1].set_title('b  slow release (k_on = 0)'); ax[1].legend(loc='lower left')
bs = np.logspace(0.7, 7, 40)
effs = {k: [] for k in ('batch', 'fast', 'rel', 'feed')}
for b in bs:
    bound = np.sqrt(1 / b) * 1.0
    effs['batch'].append(ton_T_mixed(1, 0, b, 1, 1, D=1) / bound)
    effs['fast'].append(ton_T_mixed(1, 0, b, 1, 1, D=max(1, x_ * np.sqrt(b))) / bound)
    r = minimize_scalar(lambda lk: -slow_release_P(1, b, 1, 10**lk, 1), bounds=(-2, 3), method='bounded')
    effs['rel'].append(-r.fun / bound)
    effs['feed'].append(const_feed_P(1, b, 1, 1) / bound)
for j, (k, lab) in enumerate((('batch', 'batch (no reservoir)'), ('fast', 'fast reservoir, D*'),
                              ('rel', 'slow release, optimal k_off'), ('feed', 'constant addition'))):
    ax[2].plot(bs, effs[k], color=C[j], marker=MK[j], markevery=6, ms=4.5, mec='white', mew=0.8, label=lab)
ax[2].set_xscale('log'); ax[2].set_ylim(0, 1.02); ax[2].set_xlabel('β = k_d2 c₀ T'); ax[2].set_ylabel('efficiency')
ax[2].set_title('c  vs the dosing bound'); ax[2].legend(loc='lower left')
save(fig, 'S4_T4_optimum')

# ---------------- S5: T5 ----------------
r = np.loadtxt('t5_pareto.csv', delimiter=',', skiprows=1)
mp_ = np.load('t5_regime_map.npz')
from scipy.optimize import brentq
fig, ax = plt.subplots(1, 3, figsize=(10.0, 3.0))
th = np.logspace(-2.6, np.log10(0.6), 60)
bb = [brentq(lambda b: np.log1p(b) / b - t, 1e-9, 1e9) for t in th]
ax[0].plot(th, np.log1p(bb), color=C[0], label='batch / dilution')
thr = th[th < g_ / np.sqrt(y_)]
ax[0].plot(thr, g_**2 / thr, color=C[1], label='fast reservoir, D*')
ax[0].plot(r[:, 0], r[:, 6], marker='^', color=C[2], ms=5, mec='white', mew=0.8, label='slow release, optimal')
ax[0].plot(r[:, 0], r[:, 8], marker='D', color=C[3], ms=4.5, mec='white', mew=0.8, label='constant addition')
ax[0].plot(th, 1 / th, color=INK, lw=0.9, label='bound')
ax[0].set_xscale('log'); ax[0].set_yscale('log')
ax[0].set_xlabel('TON per metal, θ = TON/(k_P T)'); ax[0].set_ylabel('product per batch, P k_d2/k_P')
ax[0].set_title('a  same horizon, metal free'); ax[0].legend(loc='upper right')
Yn = np.linspace(0.2, 8, 200)
ax[1].plot(Yn, np.expm1(Yn), color=C[0], label='batch')
ax[1].plot(Yn, np.where(Yn > np.log1p(y_), (Yn / g_)**2, np.expm1(Yn)), color=C[1], label='fast reservoir, D*')
ax[1].plot(Yn, Yn**2, color=INK, lw=0.9, label='bound (slow addition)')
ax[1].set_yscale('log'); ax[1].set_xlabel('target product, Y k_d2/k_P'); ax[1].set_ylabel('time needed, k_d2 c₀ t')
ax[1].axvline(np.log1p(y_), color=MUTED, lw=0.8); ax[1].text(np.log1p(y_) + 0.15, 1.2e3, 'batch wins\nleft of 1.59', color=INK2, fontsize=7)
ax[1].set_title('b  time to a target, metal fixed'); ax[1].legend(loc='lower right')
B, Gm = np.log10(mp_['betas']), np.log10(mp_['gammas'])
cs = ax[2].contourf(B, Gm, np.log10(mp_['G_res']), levels=np.linspace(0, 2.0, 9),
                    cmap=matplotlib.colors.LinearSegmentedColormap.from_list('b', ['#f0efec', '#9ec5f4', '#3987e5', '#1c5cab', '#0d366b']))
ax[2].contour(B, Gm, mp_['G_res'], levels=[1.05], colors=INK, linewidths=1.0)
ax[2].plot(B, B, color=C[1], lw=1.0)
ax[2].set_xlim(B[0], B[-1]); ax[2].set_ylim(Gm[0], Gm[-1])
cb = fig.colorbar(cs, ax=ax[2]); cb.set_label('log₁₀ gain, reservoir / batch')
ax[2].set_xlabel('log₁₀ β = k_d2 c₀ T'); ax[2].set_ylabel('log₁₀ γ = k_d1 T')
ax[2].text(0.0, 2.2, 'ρ < 1', color=INK, fontsize=7); ax[2].text(3.3, -2.6, 'reservoir helps', color='white', fontsize=7)
ax[2].text(-0.9, -2.6, 'no gain', color=INK, fontsize=7)
ax[2].set_title('c  regime map')
ax[2].grid(False)
save(fig, 'S5_T5_strategy_map')

# ---------------- S6: T6 + T7 ----------------
fig, ax = plt.subplots(1, 2, figsize=(7.2, 2.9))
from t6_selective_reservoir import ton_ode as ton6
Lg = np.logspace(-4.5, -0.5, 9)
for j, (kw, lab) in enumerate(((dict(turn='i', deact=('a1',)), 'death needs L loss: Δn_L = +1'),
                               (dict(turn='i', deact=('b',)), 'same L content: Δn_L = 0'),
                               (dict(turn='i', deact=('c',)), 'L-promoted death: Δn_L = −1'),
                               (dict(turn='i', deact=('a1', 'b')), 'two channels: weighted'))):
    ax[0].plot(Lg, [ton6(L, **kw) for L in Lg], marker=MK[j], color=C[j], ms=4.5, mec='white', mew=0.8, label=lab)
ax[0].set_xscale('log'); ax[0].set_yscale('log'); ax[0].set_xlabel('[L] (M)'); ax[0].set_ylabel('TON∞')
ax[0].set_title('a  additive (ligand) order rule')
ax[0].legend(loc='lower right', fontsize=6.8, frameon=True, facecolor='white', edgecolor='none', framealpha=0.92)
from t7_degree_of_ton_control import ton_linear, xton, G0, INT, TS
X = xton(lambda G: ton_linear(G)[0], G0, INT + TS)
names = INT + TS
vals = [X[k] for k in names]
cols = [C[0] if k in INT else (C[1] if X[k] < 0 else C[2]) for k in names]
ax[1].bar(range(len(names)), vals, color=cols, width=0.6, zorder=3)
ax[1].grid(axis='x', visible=False)
ax[1].axhline(0, color='#c3c2b7', lw=0.8)
ax[1].set_xticks(range(len(names))); ax[1].set_xticklabels(names, rotation=45, ha='right')
ax[1].set_ylabel('degree of TON control, X_TON'); ax[1].set_title('b  linear network: only TSs carry control')
for i, v in enumerate(vals):
    if abs(v) > 0.05:
        ax[1].text(i, v + (0.04 if v > 0 else -0.1), f'{v:+.2f}', ha='center', color=INK, fontsize=7)
ax[1].text(0.2, 0.55, 'intermediates\n(incl. resting state\nand reservoir R): 0', color=INK2, fontsize=7)
save(fig, 'S6_T6_T7_additives_control')

# ---------------- S7: T8 ----------------
fig, ax = plt.subplots(1, 2, figsize=(7.2, 2.8))
u = np.logspace(-3, 5, 200)
ax[0].plot(u, -1 + u / ((1 + u) * np.log1p(u)), color=C[0], label='TON∞ slope s(u), u = c₀/c*')
ax[0].plot(u, -1 + u / ((1 + u) * np.log1p(u)), color=C[1], ls=(0, (1, 1.6)), lw=2.2,
           label='TON(T) slope, pure 2nd order (u → β)')
ax[0].axhline(-0.5, color=MUTED, lw=0.8); ax[0].text(2e-3, -0.56, 'dimeric resting state → −1/2', color=INK2, fontsize=7)
ax[0].set_xscale('log'); ax[0].set_ylim(-1.05, 0.05); ax[0].set_xlabel('u = k_d2 c₀ / k_d1   (or β = k_d2 c₀ T)')
ax[0].set_ylabel('d ln TON / d ln c₀'); ax[0].set_title('a  the diagnostic'); ax[0].legend(loc='lower left')
Xc = np.linspace(0.01, 0.99, 200)
ax[1].plot(100 * Xc, -1 - (1 - Xc) * np.log(1 - Xc) / Xc, color=C[0], label='death competes with substrate binding')
ax[1].plot(100 * Xc, 0 * Xc, color=C[1], ls=(0, (4, 2)), label='death independent of [S]')
pts = [(0.05, -0.0254), (0.2, -0.1074), (0.5, -0.3069), (0.8, -0.5976), (0.95, -0.8423)]
ax[1].plot([100 * p[0] for p in pts], [p[1] for p in pts], 'o', color=C[2], ms=5, mec='white', mew=0.8, label='ODE')
ax[1].set_ylim(-1.05, 0.1); ax[1].set_xlabel('final conversion (%)'); ax[1].set_ylabel('apparent slope (true: 0)')
ax[1].set_title('b  bias from conversion capping'); ax[1].legend(loc='lower left')
save(fig, 'S7_T8_diagnostic')
print('figures written to figs/')
