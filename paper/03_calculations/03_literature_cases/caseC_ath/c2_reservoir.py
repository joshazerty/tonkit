"""C2: vary the base reservoir of the Noyori ATH model (first-order deactivation from 3; adduct 4 on 2).

Theory (T1, T2): a pendant reservoir with first-order deactivation leaves the whole TON distribution unchanged
and stretches time by D = 1 + K_R theta_2. Tests, for the published constants (k2/k-2 swap) and the best refit (C1):
  (a) exact single-molecule law of N at fixed composition (t = 0 after acetophenone), 1-40 equiv KOH;
  (b) closed batch at a catalyst-limited loading (Ru 2-20 uM, death before equilibrium): final TON vs equiv KOH;
  (c) closed batch at the experimental loading (2 mM): final conversion (equilibrium) and t50 stretch vs D;
  (d) loading slope s = dlnTON/dln c0 in the catalyst-limited regime (first order: s = 0).
Writes out/c2_*.csv|json and figs/c2_reservoir.png.
"""
import csv, json, os
import numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from tonkit import ton_inf
from tonkit.markov import linear_chain, N_distribution, mean_N, mean_lifetime
from ath_model import build, run_events, HALL

HERE = os.path.dirname(os.path.abspath(__file__))
best = json.load(open(os.path.join(HERE, "out", "c1_reproduce.json")))["best_fit"]
SETS = {"published (k2 swap)": (HALL, 1.0), "best refit": (best["k"], best["n_KOH"])}
EQ = [1, 2.5, 5, 10, 20, 40]
out = {}


def fixed_net(k, n, neq, Ru=0.002):
    """Composition fixed at the start of turnover: AP 0.4 M, IPA 12.64 M, no products, excess KOH."""
    st = dict(C1=0.0, C2=Ru, C3=0.0, C4=0.0, C5=0.0, KOH=0.002 * neq - Ru + 1e-12, AP=0.4, KOH_excess=0.002 * neq - Ru)
    net = build(k, state=st, Ru=Ru, KOH=0.002 * neq, n_KOH=n, fixed=True)
    net.reactions = [r for r in net.reactions if r.id not in ("r3_rev", "act")]   # PE = 0: rate 0; C1 already activated
    used = set()
    for r in net.reactions:
        used |= set(r.reactants) | set(r.products)
    net.species = [s_ for s_ in net.species if s_.name in used]
    return net


rows_a = []
fig, axs = plt.subplots(1, 3, figsize=(16, 4.4))
for lab, (k, n) in SETS.items():
    laws = {}
    for neq in EQ:
        ch = linear_chain(fixed_net(k, n, neq))
        p = N_distribution(ch)
        laws[neq] = p
        rows_a.append(dict(set=lab, equiv=neq, mean_N=float(mean_N(ch)), lifetime_s=float(mean_lifetime(ch)),
                           L1_vs_1equiv=float(np.sum(np.abs(np.pad(p, (0, max(0, len(laws[1]) - len(p)))) -
                                                         np.pad(laws[1], (0, max(0, len(p) - len(laws[1]))))))) if neq != 1 else 0.0))
    if lab == "published (k2 swap)":
        for neq in (1, 40):
            nn = np.arange(len(laws[neq]))
            axs[0].semilogy(nn, laws[neq], lw=2 if neq == 1 else 1, ls="-" if neq == 1 else "--", label=f"{neq} equiv KOH")
axs[0].set_xlim(0, 3e4); axs[0].set_ylim(1e-9, 1e-3); axs[0].set_xlabel("N (turnovers of one Ru before death)")
axs[0].set_ylabel("P(N)"); axs[0].legend(); axs[0].set_title("(a) exact law of N at fixed composition")
for r in rows_a:
    print(f"{r['set']:20s} {r['equiv']:5} <N>={r['mean_N']:10.2f} lifetime={r['lifetime_s']:9.1f} s  L1(P_N - P_N[1 eq])={r['L1_vs_1equiv']:.2e}")

# (b) catalyst-limited closed batch, (c) experimental loading. The reservoir effect is isolated by pairing every
# run with a control without the adduct step (k4 = 0) at the same KOH: activation speed and the pre-incubation
# clock (Ru sits as 3 and dies before acetophenone arrives) are then identical in both runs.
def t_half(P, tt):
    return float(np.interp(0.5 * P[-1], P, tt))


rows_b = []
tt = np.geomspace(1.0, 3e7, 500)
for lab, (k, n) in SETS.items():
    K4 = k["k4"] / k["km4"]
    for Ru in (2e-6, 2e-5, 2e-3):
        for ex in (0, 3, 8, 18, 38, 78):     # mM excess KOH (1-40 equiv at 2 mM Ru)
            KOH = Ru + ex * 1e-3
            s = run_events(k, Ru=Ru, KOH=KOH, t_pre=1020.0, t_eval=tt, n_KOH=n)
            s0 = run_events(dict(k, k4=0.0), Ru=Ru, KOH=KOH, t_pre=1020.0, t_eval=tt, n_KOH=n)
            live = s["C2"] + s["C3"] + s["C4"]
            onc = s["C2"] + s["C3"]
            P, P0 = s["PE"], s0["PE"]
            th = t_half(P, tt)
            m = tt <= th
            D_avg = float(np.trapezoid(live[m] / onc[m], tt[m]) / (tt[m][-1] - tt[m][0])) if m.sum() > 1 else 1.0
            KR = K4 * (ex * 1e-3) ** n if ex > 0 else 0.0
            rows_b.append(dict(set=lab, Ru_M=Ru, KOH_excess_mM=ex, K_R=KR, TON=float(P[-1] / Ru), TON_no_adduct=float(P0[-1] / Ru),
                               gain=float(P[-1] / P0[-1]), t50=th, t50_no_adduct=t_half(P0, tt), stretch=th / t_half(P0, tt),
                               D_avg_first_half=D_avg, conv_final=float(P[-1] / 0.4)))
with open(os.path.join(HERE, "out", "c2_batch.csv"), "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=list(rows_b[0].keys())); w.writeheader(); w.writerows(rows_b)
summary = {}
for lab in SETS:
    for Ru in (2e-6, 2e-5, 2e-3):
        rr = [r for r in rows_b if r["set"] == lab and r["Ru_M"] == Ru]
        key = f"{lab}, Ru = {Ru*1e3:g} mM"
        summary[key] = dict(max_abs_gain_minus_1=max(abs(r["gain"] - 1) for r in rr),
                            stretch_vs_D=[(r["KOH_excess_mM"], round(r["stretch"], 4), round(r["D_avg_first_half"], 4)) for r in rr],
                            conv_final=[round(r["conv_final"], 4) for r in rr])
        print(f"{key:34s} max|gain-1| = {summary[key]['max_abs_gain_minus_1']:.2e}; (excess mM, t50 stretch, D avg):", summary[key]["stretch_vs_D"])
        if lab == "best refit":
            axs[1].plot([r["D_avg_first_half"] for r in rr], [r["gain"] for r in rr], "o-", label=f"TON gain, Ru {Ru*1e3:g} mM")
            axs[1].plot([r["D_avg_first_half"] for r in rr], [r["stretch"] for r in rr], "s--", label=f"t50 stretch, Ru {Ru*1e3:g} mM")
axs[1].plot([1, 2.2], [1, 2.2], "k:", lw=0.8, label="y = D0")
axs[1].set_xlabel("D (time average over the first half-life)"); axs[1].set_ylabel("ratio to the same run without adduct"); axs[1].legend(fontsize=7)
axs[1].set_title("(b,c) best refit: TON flat, time stretched by ~D")

# (d) loading slope in the catalyst-limited regime
rows_d = []
for lab, (k, n) in SETS.items():
    for KOHex in (0, 78):
        tons = []
        for Ru in (1e-6, 2e-6, 4e-6, 8e-6, 1.6e-5):
            s = run_events(k, Ru=Ru, KOH=Ru + KOHex * 1e-3, t_pre=1020.0, t_eval=np.array([3e7]), n_KOH=n)
            tons.append(s["PE"][-1] / Ru)
        slope = np.polyfit(np.log([1e-6, 2e-6, 4e-6, 8e-6, 1.6e-5]), np.log(tons), 1)[0]
        rows_d.append(dict(set=lab, KOH_excess_mM=KOHex, slope=float(slope), TON_at_1uM=float(tons[0]), conv_at_16uM=float(tons[-1] * 1.6e-5 / 0.4)))
        if lab == "best refit":
            axs[2].loglog([1e-6, 2e-6, 4e-6, 8e-6, 1.6e-5], tons, "o-", label=f"excess KOH {KOHex} mM, s = {slope:+.3f}")
axs[2].set_xlabel("[Ru]0 / M"); axs[2].set_ylabel("final TON"); axs[2].legend(fontsize=7); axs[2].set_title("(d) loading slope (catalyst-limited)")
fig.tight_layout(); fig.savefig(os.path.join(HERE, "figs", "c2_reservoir.png"), dpi=130); plt.close(fig)
out = dict(law_of_N=rows_a, batch_summary=summary, loading_slope=rows_d)
json.dump(out, open(os.path.join(HERE, "out", "c2_reservoir.json"), "w"), indent=1, default=float)
for r in rows_d:
    print(r)
