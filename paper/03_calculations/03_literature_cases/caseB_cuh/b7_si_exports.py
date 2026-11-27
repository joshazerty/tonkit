"""B7 (P4, 2026-10-13): curves for the SI figures of Case B. Same models and constants as B1-B3; nothing is refitted.

  out/b7_ds{1..5}_data.csv, out/b7_ds{1..5}_model.csv   cyclopentene DS1-5: raw Tables S25-S29, published Tables S7-S11
  out/b7_s38.csv                                        230 K LCuH decay, 3 datasets, with the B1 fit X0/(1 + a X0 t)
  out/b7_s33.csv                                        R decay (Table S14 -> S33), data + model (+ nuisance offset, as in the SI)
  out/b7_hexene.csv                                     trans-3-hexene S12 -> S30, data + model
  out/b7_s13.csv                                        S13 racemic / enantiopure: data, printed constants (drawn network), refit (B3)
"""
import csv, json, os
import numpy as np
from cuh_model import (read_param_table, read_timecourse, read_multi_timecourse, build, table_k, table_init, run, HERE)

OUT = os.path.join(HERE, "out")


def wcsv(name, rows):
    with open(os.path.join(OUT, name), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys())); w.writeheader(); w.writerows(rows)


COLS = {"cyclopentene": "CP", "(cyclopentyl)Bpin": "P", "LCu(cyclopentyl)": "LCuCp", "LCu(H2Bpin)": "R"}
for j, (tab, dat) in enumerate([(7, 25), (8, 26), (9, 27), (10, 28), (11, 29)], 1):
    p = read_param_table(tab); d = read_timecourse(dat)
    wcsv(f"b7_ds{j}_data.csv", [dict(t_s=float(d["t"][i]), **{k: float(d[k][i]) for k in COLS}) for i in range(len(d["t"]))])
    tt = np.linspace(0, float(d["t"].max()), 500)
    s = run(build(table_k(p), **table_init(p)), tt, rtol=1e-9)
    wcsv(f"b7_ds{j}_model.csv", [dict(t_s=float(tt[i]), **{v: float(s[v][i]) for v in ("CP", "P", "LCuCp", "R", "LCuH", "HBpin")})
                                  for i in range(len(tt))])

b1 = json.load(open(os.path.join(OUT, "b1_factor2.json")))
rows = []
for i, (t, c) in enumerate(read_multi_timecourse(38)):
    X0, a = b1["fits"][i]["X0"], b1["fits"][i]["a"]
    for tt_, cc in zip(t, c):
        rows.append(dict(dataset=i + 1, t_s=float(tt_), LCuH=float(cc), fit=float(X0 / (1 + a * X0 * tt_)), a=a, X0=X0))
wcsv("b7_s38.csv", rows)

rows = []
for i, (p, (t, c)) in enumerate(zip([read_param_table(14, column=k) for k in range(3)], read_multi_timecourse(33)), 1):
    net = build(dict(kins=0.0, ktm=0.0, k1=p["k1"], km1=p["k-1"], kdim=p["kdim"], kdiss1=p["kdiss1"], kdiss2=0.0, kBHE=0.0),
                R0=p["[LCuH2Bpin]0"], HBpin0=p["[HBpin]0"], CP0=0.0)
    s = run(net, t)
    for tt_, cc, mm in zip(t, c, s["R"] + p["[LCuH2Bpin] nuisance parameter"]):
        rows.append(dict(dataset=i, t_s=float(tt_), R=float(cc), model=float(mm)))
wcsv("b7_s33.csv", rows)

HX = {"trans-3-hexene": "CP", "(hexan-3-yl)Bpin": "P", "LCu(H2Bpin)": "R"}
p = read_param_table(12); d = read_timecourse(30)
ini = table_init(p, alkene_key="[trans-3-hexene]0")
s = run(build(table_k(p), **ini), d["t"])
wcsv("b7_hexene.csv", [dict(t_s=float(d["t"][i]), **{k: float(d[k][i]) for k in HX},
                            **{f"model_{v}": float(s[v][i]) for v in HX.values()}) for i in range(len(d["t"]))])

b3 = json.load(open(os.path.join(OUT, "b3_global_fit.json")))["table_S13"]
ref = b3["refit"]
rows = []
for j, (col, dat, lab) in enumerate([(0, 31, "racemic"), (1, 32, "enantiopure")]):
    p = read_param_table(13, column=col); d = read_timecourse(dat)
    ini = table_init(p, alkene_key="[trans-3-hexene]0")
    s_pub = run(build(table_k(p), **ini, diss2_from="LCuH"), d["t"], rtol=1e-7)
    k = dict(table_k(p)); k.update({n: ref[n] for n in ("kins", "kBHE", "ktm", "k1", "km1", "kdiss1", "kdiss2")})
    k["kdim"] = ref["kdim_racemic" if j == 0 else "kdim_enantiopure"]
    ini2 = dict(ini); ini2["R0"] = ref["R0_rac" if j == 0 else "R0_enant"]; ini2["HBpin0"] = ref["HBpin0_rac" if j == 0 else "HBpin0_enant"]
    s_ref = run(build(k, **ini2, diss2_from="LCuH"), d["t"], rtol=1e-7)
    for i in range(len(d["t"])):
        rows.append(dict(run=lab, t_s=float(d["t"][i]), **{k_: float(d[k_][i]) for k_ in HX},
                         **{f"printed_{v}": float(s_pub[v][i]) for v in HX.values()},
                         **{f"refit_{v}": float(s_ref[v][i]) for v in HX.values()}))
wcsv("b7_s13.csv", rows)
print("b7 exports written")
