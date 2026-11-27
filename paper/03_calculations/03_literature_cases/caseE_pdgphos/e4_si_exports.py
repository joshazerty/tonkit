"""E4 (P4, 2026-10-13): model curves for the Case E SI panel. The E3 model function is loaded by executing
e3_judge_fig2a.py up to (not including) its scoring loop; constants are the published M2 / M9 sets.

  out/e4_curves.csv   [3a] vs time for M2 and M9 at 0.9 and 0.45 mol % (dense grid)
"""
import csv, os
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
src = open(os.path.join(HERE, "e3_judge_fig2a.py")).read()
head = src.split("\nout = {}")[0]
ns = {"__file__": os.path.join(HERE, "e3_judge_fig2a.py"), "__name__": "e3_head"}
exec(compile(head, "e3_head", "exec"), ns)
run, M2, M9 = ns["run"], ns["M2"], ns["M9"]
rows = []
tt = np.linspace(0, 180, 361) * 60
for name, k in (("M2", M2), ("M9", M9)):
    for mol in (0.9, 0.45):
        y = run(k, mol, tt)
        rows += [dict(model=name, mol_pct=mol, t_min=float(t / 60), P_M=float(y[9][i])) for i, t in enumerate(tt)]
with open(os.path.join(HERE, "out", "e4_curves.csv"), "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=list(rows[0].keys())); w.writeheader(); w.writerows(rows)
print("e4 exports written")
