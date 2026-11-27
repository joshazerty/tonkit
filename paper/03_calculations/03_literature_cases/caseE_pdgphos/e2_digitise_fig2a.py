"""E2a: digitise Reichert 2024 main-text Fig. 2A ([3a] vs time at 0.9 and 0.45 mol % P1, in situ IR) by colour.

Source: page 3 of the published PDF rendered at 600 dpi (pdftoppm); the panel is vector art. Blue = standard
conditions (0.9 mol %), grey = 0.45 mol %. Each pixel column of a trace gives one point (median row of the
trace colour); thinned to one point per minute. Axis calibration: y-axis line (t = 0) at column 442, x-axis
end (t = 180 min) at column 1337; y labels 0 / 0.1 / 0.2 / 0.3 M centred at rows 741.5 / 595.5 / 450.5 / 304.5.
Trace thickness (~25 px) limits the reading to about +-0.004 M. Writes digitised/fig2a.csv.
"""
import csv, os
import numpy as np
from PIL import Image
HERE = os.path.dirname(os.path.abspath(__file__))
PROJ = os.path.abspath(os.path.join(HERE, "..", "..", ".."))
PDF = os.path.join(PROJ, "01_literature", "pdfs", "Reichert2024_PdAminationOffCycle.pdf")
png = os.path.join(HERE, "digitised", "page3_600dpi-03.png")
if not os.path.exists(png):
    os.system(f"pdftoppm -r 600 -f 3 -l 3 -png '{PDF}' '{os.path.join(HERE, 'digitised', 'page3_600dpi')}'")
im = Image.open(png); w, h = im.size
a = np.asarray(im.crop((int(0.5 * w), int(0.43 * h), int(0.78 * w), int(0.57 * h))).convert("RGB")).astype(int)
tx = lambda x: (x - 442.0) * 180.0 / (1337.0 - 442.0)
ty = lambda y: (741.5 - y) / ((741.5 - 304.5) / 0.3)
rows = []
for lab, rgb, tol in [("0.9 mol%", (68, 114, 196), 45), ("0.45 mol%", (165, 165, 165), 22)]:
    m = np.sqrt(((a - np.array(rgb)) ** 2).sum(axis=2)) < tol
    m[:, :450] = False; m[:200, :] = False; m[760:, :] = False
    pts = {}
    for x in range(450, 1350):
        ys = np.where(m[:, x])[0]
        if len(ys) >= 6:
            t = tx(x); pts.setdefault(int(round(t)), []).append(ty(np.median(ys)))
    for t in sorted(pts):
        rows.append(dict(series=lab, t_min=t, P_M=round(float(np.median(pts[t])), 4)))
with open(os.path.join(HERE, "digitised", "fig2a.csv"), "w", newline="") as f:
    wr = csv.DictWriter(f, fieldnames=["series", "t_min", "P_M"]); wr.writeheader(); wr.writerows(rows)
for lab in ("0.9 mol%", "0.45 mol%"):
    s = {r["t_min"]: r["P_M"] for r in rows if r["series"] == lab}
    print(lab, len(s), {t: s.get(t) for t in (10, 30, 60, 90, 120, 150, 179)})
