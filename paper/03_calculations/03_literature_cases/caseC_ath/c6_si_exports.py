"""C6 (P4, 2026-10-13): model curves for the Case C SI figure. No refitting: the C4 model functions are loaded
by executing c4_judge_base_effect.py up to (not including) its fitting loop, and the fitted parameters are
read from out/c4_judge.json.

  out/c6_curves.csv   for the best-by-AIC model and M0: conversion (Fig. 9 runs) and [3] (Fig. 10 runs) vs time
"""
import csv, json, os
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
src = open(os.path.join(HERE, "c4_judge_base_effect.py")).read()
head = src.split("\nfits = {}")[0]
ns = {"__file__": os.path.join(HERE, "c4_judge_base_effect.py"), "__name__": "c4_head"}
exec(compile(head, "c4_head", "exec"), ns)
run, BASE, MODELS, F9, F10, AP0 = ns["run"], ns["BASE"], ns["MODELS"], ns["F9"], ns["F10"], ns["AP0"]
c4 = json.load(open(os.path.join(HERE, "out", "c4_judge.json")))
rows = []
for name in (c4["best_by_AIC"], "M0 fast pure reservoir"):
    p = dict(BASE); p.update(c4["fits"][name]["params"])
    for e in sorted(F9):
        tt = np.linspace(0.05, 120, 241) * 60
        y = run(p, e, tt)
        rows += [dict(model=name, panel="fig9", equiv=e, t_min=float(t / 60), value=float(100 * y[9][i] / AP0)) for i, t in enumerate(tt)]
    for e in sorted(F10):
        tt = np.linspace(1.5, 123, 241) * 60
        y = run(p, e, tt)
        rows += [dict(model=name, panel="fig10", equiv=e, t_min=float(t / 60), value=float(1e3 * y[2][i])) for i, t in enumerate(tt)]
with open(os.path.join(HERE, "out", "c6_curves.csv"), "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=list(rows[0].keys())); w.writeheader(); w.writerows(rows)
rows = [dict(panel="fig9", equiv=e, t_min=float(a), value=float(b)) for e in sorted(F9) for a, b in F9[e]]
rows += [dict(panel="fig10", equiv=e, t_min=float(a), value=float(b)) for e in sorted(F10) for a, b in F10[e]]
with open(os.path.join(HERE, "out", "c6_data_as_fitted.csv"), "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=list(rows[0].keys())); w.writeheader(); w.writerows(rows)
print("c6 exports written:", c4["best_by_AIC"])
