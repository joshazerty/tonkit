"""B2: reproduce every published Ryan 2026 kinetic fit with the published constants, in tonkit.

For each SI parameter table, rebuild the model of the matching SI figure, start it from the table's
initial concentrations, integrate to the data times of the matching raw table, and score the
agreement species by species (RMSE, RMSE / range, R^2, bias) against the point-to-point noise of the
data. Writes out/b2_reproduce.csv and figs/b2_*.png.
"""
import csv, os
import numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from tonkit import Network
from cuh_model import (read_param_table, read_timecourse, read_multi_timecourse, build, table_k,
                       table_init, run, metrics, noise_floor, HERE)

rows = []
figs = []

def score(case, table, data_table, obs, sim, extra=""):
    for sp, (o, s) in obs.items():
        m = metrics(o, sim[s])
        nf = noise_floor(None, o)
        rows.append(dict(case=case, param_table=f"S{table}", data_table=f"S{data_table}", species=sp,
                         n=m["n"], rmse=m["rmse"], nrmse=m["nrmse"], r2=m["r2"], bias=m["bias"],
                         noise=nf, rmse_over_noise=m["rmse"] / nf if nf and nf > 0 else np.nan, note=extra))

# ---------------------------------------------------------------- comprehensive models, cyclopentene
COLS = {"cyclopentene": "CP", "(cyclopentyl)Bpin": "P", "LCu(cyclopentyl)": "LCuCp", "LCu(H2Bpin)": "R"}
cp_sets = [(7, 25, "DS1"), (8, 26, "DS2"), (9, 27, "DS3"), (10, 28, "DS4"), (11, 29, "DS5")]
fig, axs = plt.subplots(2, 5, figsize=(20, 7))
for j, (tab, dat, lab) in enumerate(cp_sets):
    p = read_param_table(tab); d = read_timecourse(dat)
    net = build(table_k(p), **table_init(p))
    sim = run(net, d["t"])
    obs = {k: (d[k], v) for k, v in COLS.items()}
    score(f"cyclopentene {lab}", tab, dat, {k: (d[k], v) for k, v in COLS.items()}, sim)
    t = d["t"] / 3600
    ax = axs[0, j]
    for k, v, c in [("cyclopentene", "CP", "C0"), ("(cyclopentyl)Bpin", "P", "C4")]:
        ax.plot(t, d[k], "o", ms=3, color=c, alpha=.6); ax.plot(t, sim[v], "-", color="k", lw=1)
    ax.plot(t, sim["HBpin"], "--", color="C3", lw=1)
    ax.set_title(f"{lab} (Table S{tab}, data S{dat})"); ax.set_xlabel("t / h"); ax.set_ylabel("M")
    ax = axs[1, j]
    for k, v, c in [("LCu(H2Bpin)", "R", "C1"), ("LCu(cyclopentyl)", "LCuCp", "C9")]:
        ax.plot(t, d[k], "o", ms=3, color=c, alpha=.6); ax.plot(t, sim[v], "-", color="k", lw=1)
    ax.set_xlabel("t / h"); ax.set_ylabel("catalyst species / M")
fig.tight_layout(); fig.savefig(os.path.join(HERE, "figs", "b2_cyclopentene_DS1-5.png"), dpi=130); plt.close(fig)

# ---------------------------------------------------------------- trans-3-hexene (S12/S30; S13/S31-32)
HX = {"trans-3-hexene": "CP", "(hexan-3-yl)Bpin": "P", "LCu(H2Bpin)": "R"}
fig, axs = plt.subplots(1, 3, figsize=(15, 4.2))
cases = [(12, 30, 0, "hexene"), (13, 31, 0, "hexene racemic"), (13, 32, 1, "hexene enantiopure")]
for j, (tab, dat, col, lab) in enumerate(cases):
    p = read_param_table(tab, column=col); d = read_timecourse(dat)
    init = table_init(p, alkene_key="[trans-3-hexene]0")
    net = build(table_k(p), **init, diss2_from="LCuH" if tab == 13 else "LCuCp")
    sim = run(net, d["t"])
    score(lab, tab, dat, {k: (d[k], v) for k, v in HX.items()}, sim)
    t = d["t"] / 3600; ax = axs[j]
    for k, v, c in [("trans-3-hexene", "CP", "C0"), ("(hexan-3-yl)Bpin", "P", "C4")]:
        ax.plot(t, d[k], "o", ms=3, color=c, alpha=.6); ax.plot(t, sim[v], "k-", lw=1)
    ax2 = ax.twinx(); ax2.plot(t, d["LCu(H2Bpin)"], "o", ms=3, color="C1", alpha=.6); ax2.plot(t, sim["R"], "k:", lw=1)
    conv = 1 - sim["CP"][-1] / init["CP0"]
    hb = init["HBpin0"]; prod = sim["P"][-1] - init["P0"]
    ax.set_title(f"{lab}: model conv(alkene) {conv:.2f}, P/HBpin0 {prod/hb:.2f}")
    ax.set_xlabel("t / h")
fig.tight_layout(); fig.savefig(os.path.join(HERE, "figs", "b2_hexene.png"), dpi=130); plt.close(fig)

# ---------------------------------------------------------------- deactivation from R (S14/S33)
p3 = [read_param_table(14, column=c) for c in range(3)]
sets = read_multi_timecourse(33)
fig, ax = plt.subplots(figsize=(6, 4))
for i, (p, (t, c)) in enumerate(zip(p3, sets), 1):
    net = build(dict(kins=0.0, ktm=0.0, k1=p["k1"], km1=p["k-1"], kdim=p["kdim"], kdiss1=p["kdiss1"],
                     kdiss2=0.0, kBHE=0.0), R0=p["[LCuH2Bpin]0"], HBpin0=p["[HBpin]0"], CP0=0.0)
    # kins = 0 and ktm = 0 steps are harmless (no CP, no LCuCp)
    sim = run(net, t)
    simR = sim["R"] + p["[LCuH2Bpin] nuisance parameter"]
    score(f"deactivation from R, set {i}", 14, 33, {"LCu(H2Bpin)": (c, "R")}, {"R": simR},
          extra="nuisance parameter added as in SI")
    ax.plot(t / 3600, c, "o", ms=3, alpha=.6); ax.plot(t / 3600, simR, "k-", lw=1)
ax.set_xlabel("t / h"); ax.set_ylabel("[LCu(H2Bpin)] / M"); ax.set_title("S69: R decay (Table S14)")
fig.tight_layout(); fig.savefig(os.path.join(HERE, "figs", "b2_deactivation_R.png"), dpi=130); plt.close(fig)

# ---------------------------------------------------------------- LCu(cyclopentyl) decay (S15/S34)
p = read_param_table(15); d = read_timecourse(34)
net = build(dict(kins=p["kins"], kBHE=p["kBHE"], ktm=0.0, k1=0.0, kdim=p["kdim"], kdiss1=0.0,
                 kdiss2=p["kdiss1"]), LCuCp0=p["[LCu(cyclopentyl)]0"], CP0=p["[cyclopentene]0"], HBpin0=0.0)
sim = run(net, d["t"])
score("LCu(cyclopentyl) decay", 15, 34, {"LCu(cyclopentyl)": (d["LCu(cyclopentyl)"], "LCuCp")}, sim,
      extra="Table S15 'kdiss1' acts on LCu(cyclopentyl) (Fig. S70A)")

# ---------------------------------------------------------------- 230 K insertion + dimerisation (S16/S35-37)
def build_lowT(p):
    net = Network("lowT")
    net.add_species("LCuH", catalyst=True, conc0=p["[LCuH]0"])
    net.add_species("LCuCp", catalyst=True, conc0=p["[LCu(cyclopentyl)]0"])
    net.add_species("Dim", catalyst=True, metal=2, conc0=p["[L2Cu2H2]0"])
    net.add_species("Clu", dead=True, metal=2)
    net.add_species("CP", conc0=p["[cyclopentene]0"]); net.add_species("L", conc0=p["[L]0"]); net.add_species("P")
    net.add_reaction("LCuH + CP -> LCuCp", k=p["kins"], id="ins")
    net.add_reaction("2 LCuH -> Dim", k=p["kdim"], id="dim")
    net.add_reaction("Dim -> Clu + L", k=p["k1"], id="ldiss")
    net.objective = {"type": "species", "name": "P"}
    return net
fig, axs = plt.subplots(1, 3, figsize=(15, 4))
for j, (col, dat, lab) in enumerate([(0, 35, "230 K LCuH DS1"), (1, 36, "230 K LCuH DS2"), (2, 37, "230 K LCuD")]):
    p = read_param_table(16, column=col); d = read_timecourse(dat)
    hk = "LCuD" if "LCuD" in d else "LCuH"
    net = build_lowT(p); sim = run(net, d["t"])
    score(lab, 16, dat, {hk: (d[hk], "LCuH"), "LCu(cyclopentyl)": (d["LCu(cyclopentyl)"], "LCuCp"), "L": (d["L"], "L")}, sim,
          extra="L2Cu2H2 -> clusters + L (1 L per dimer)")
    ax = axs[j]
    for k, v, c in [(hk, "LCuH", "C3"), ("LCu(cyclopentyl)", "LCuCp", "C9"), ("L", "L", "C7")]:
        ax.plot(d["t"], d[k], "o", ms=3, color=c, alpha=.6); ax.plot(d["t"], sim[v], "k-", lw=1)
    ax.set_title(lab + " (Table S16)"); ax.set_xlabel("t / s")
fig.tight_layout(); fig.savefig(os.path.join(HERE, "figs", "b2_lowT.png"), dpi=130); plt.close(fig)

# ---------------------------------------------------------------- 230 K dimerisation (S17/S38, dataset 1)
p = read_param_table(17); (t, c) = read_multi_timecourse(38)[0]
net = build(dict(kins=0.0, ktm=0.0, k1=0.0, kdim=p["kdim"], kdiss1=0.0, kdiss2=0.0, kBHE=0.0), LCuH0=p["[LCuH]0"], CP0=0.0, HBpin0=0.0)
sim = run(net, t)
score("230 K dimerisation DS1", 17, 38, {"LCuH": (c, "LCuH")}, sim, extra="event convention (COPASI)")

# ---------------------------------------------------------------- VTNA on-cycle fits (S2-S6 / S20-S24)
for tab, dat, lab in [(2, 20, "VTNA DS1"), (3, 21, "VTNA DS2"), (4, 22, "VTNA DS3"), (5, 23, "VTNA DS4"), (6, 24, "VTNA DS5")]:
    p = read_param_table(tab); d = read_timecourse(dat)
    kk = table_k(p); kk.update(kdim=0.0, kdiss1=0.0, kdiss2=0.0, kBHE=0.0)
    net = build(kk, **table_init(p))
    tt = d["VTNA-adjusted time"] if "VTNA-adjusted time" in d else d["t"]
    sim = run(net, d["t"])
    score(lab, tab, dat, {k: (d[k], v) for k, v in COLS.items()}, sim, extra="no deactivation in model (VTNA data)")

# ---------------------------------------------------------------- write
keys = list(rows[0].keys())
with open(os.path.join(HERE, "out", "b2_reproduce.csv"), "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=keys); w.writeheader(); w.writerows(rows)
print(f"{'case':28s} {'tab':4s} {'species':20s} {'n':>4s} {'RMSE':>9s} {'RMSE/rng':>9s} {'R2':>7s} {'noise':>9s} {'RMSE/noise':>9s}")
for r in rows:
    print(f"{r['case']:28s} {r['param_table']:4s} {r['species']:20s} {r['n']:4d} {r['rmse']:9.2e} {r['nrmse']:9.4f} {r['r2']:7.4f} {r['noise']:9.2e} {r['rmse_over_noise']:9.2f}")
