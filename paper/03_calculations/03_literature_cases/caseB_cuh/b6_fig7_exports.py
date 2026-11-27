"""B6 (P4, 2026-10-13): exports for main-text Fig. 7. No new science: reruns of B2/B5 models, saved as tables.

  out/b6_ds1_data.csv          raw DS1 time course (Table S25)
  out/b6_ds1_model.csv         published model (Table S7) on a dense grid, all species
  out/b6_batch_timeseries.csv  DS1 batch, HBpin conversion vs time: published / no adduct / K x 0.1 / K x 10, all 7 sets
  out/b6_gain_vs_depth.csv     closed-form TON_inf gain vs depth D for the 7 constant sets (decaying and non-decaying)
"""
import csv, os
import numpy as np
from tonkit.closed_forms import ton_inf_mixed
from cuh_model import read_param_table, read_timecourse, build, table_k, table_init, run, HERE
import b5_reservoir as b5   # reuses SETS, mapping, DS1 (b5 reruns its own tables when imported: ~1 min)

OUT = os.path.join(HERE, "out")


def wcsv(name, rows):
    with open(os.path.join(OUT, name), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys())); w.writeheader(); w.writerows(rows)


# ---------------------------------------------------------------- (a) DS1: data and published model
p = read_param_table(7); d = read_timecourse(25)
keys = ["cyclopentene", "(cyclopentyl)Bpin", "LCu(H2Bpin)", "LCu(cyclopentyl)"]
wcsv("b6_ds1_data.csv", [dict(t_s=float(d["t"][i]), **{k: float(d[k][i]) for k in keys}) for i in range(len(d["t"]))])
tt = np.linspace(0, float(d["t"].max()), 600)
sim = run(build(table_k(p), **table_init(p)), tt, rtol=1e-9)
species = [s for s in sim if s != "t"]
wcsv("b6_ds1_model.csv", [dict(t_s=float(tt[i]), **{s: float(sim[s][i]) for s in species}) for i in range(len(tt))])

# ---------------------------------------------------------------- (c) batch counterfactual time series
tb = np.linspace(0, 36000, 721)
rows = []
for lab, k in b5.SETS.items():
    for case, mod in [("published", {}), ("no adduct", dict(k1=0.0)), ("K x 0.1", dict(k1=k["k1"] * 0.1)),
                      ("K x 10", dict(k1=k["k1"] * 10))]:
        kk = dict(k); kk.update(mod)
        ini = dict(b5.DS1)
        if kk["k1"] == 0:
            ini.update(LCuH0=b5.DS1["R0"], R0=0.0, HBpin0=b5.DS1["HBpin0"] + b5.DS1["R0"])
        s = run(build(kk, **ini), tb, rtol=1e-8)
        conv = (s["P"] - b5.DS1["P0"]) / (b5.DS1["HBpin0"] + b5.DS1["R0"])
        for i in range(len(tb)):
            rows.append(dict(set=lab, case=case, t_s=float(tb[i]), conv=float(conv[i])))
wcsv("b6_batch_timeseries.csv", rows)

# ---------------------------------------------------------------- (b) closed-form gain vs depth, all sets
Ds = np.geomspace(1, 1e4, 241)
rows = []
for lab, k in b5.SETS.items():
    m = b5.mapping(k)
    t0 = ton_inf_mixed(m["kP"], m["kd1"], m["kd2"], b5.C0, D=1.0, kdR=0.0, fX=m["fX"])
    for D in Ds:
        rows.append(dict(set=lab, D=float(D),
                         gain=ton_inf_mixed(m["kP"], m["kd1"], m["kd2"], b5.C0, D=D, kdR=m["kdR"], fX=m["fX"]) / t0,
                         gain_nondecaying=ton_inf_mixed(m["kP"], m["kd1"], m["kd2"], b5.C0, D=D, kdR=0.0, fX=m["fX"]) / t0))
wcsv("b6_gain_vs_depth.csv", rows)
print("b6 exports written")
