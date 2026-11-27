"""C3: dense colour-based digitisation of Hall 2019 Figs. 9 and 10 (main text), from the embedded 300 ppi
rasters of the published PDF (pdfimages; page 6 image 1 = Fig. 9, page 7 image 2 = Fig. 10).

Each series is a distinct marker colour. Pixels within a colour tolerance are grouped into connected
components; component centroids are the data points. Axis calibration from the tick marks found in the
raster (positions printed below). The inset and the legend of Fig. 9 and the legend of Fig. 10 are masked.
Reading precision: about +-0.3 % conversion and +-0.01 mM (one pixel ~0.13 % and ~0.007 mM).
Writes digitised/fig9_conversion.csv and digitised/fig10_hydride.csv. Needs the two PNGs extracted with
`pdfimages -png -f 6 -l 7 <Hall2019 pdf> emb` (paths below; regenerate with that command if missing).
"""
import csv, os, sys
import numpy as np
from PIL import Image
from scipy import ndimage

HERE = os.path.dirname(os.path.abspath(__file__))
PROJ = os.path.abspath(os.path.join(HERE, "..", "..", ".."))
SRC = os.path.join(HERE, "digitised")
os.makedirs(SRC, exist_ok=True)
PDF = os.path.join(PROJ, "01_literature", "pdfs", "Hall2019_ATHDeactivationFlowNMR.pdf")
if not os.path.exists(os.path.join(SRC, "emb-001.png")):
    os.system(f"pdfimages -png -f 6 -l 7 '{PDF}' '{os.path.join(SRC, 'emb')}'")


def blobs(img, rgb, tol, region, min_px, max_px):
    a = img.astype(int)
    d = np.sqrt(((a - np.array(rgb)) ** 2).sum(axis=2))
    m = d < tol
    y0, y1, x0, x1 = region
    mask = np.zeros_like(m); mask[y0:y1, x0:x1] = True
    m &= mask
    lab, n = ndimage.label(m)
    out = []
    for i in range(1, n + 1):
        ys, xs = np.where(lab == i)
        if min_px <= len(ys) <= max_px:
            out.append((xs.mean(), ys.mean(), len(ys)))
    return out


# ------------------------------------------------------------------ Fig. 9 (conversion, 1-40 equiv KOH)
img = np.asarray(Image.open(os.path.join(SRC, "emb-001.png")).convert("RGB"))
X0, X120 = 121.5, 1049.0          # tick columns of t = 0 and 120 min
Y0, Y100 = 759.0, 13.5            # tick rows of 0 and 100 %
tx = lambda x: (x - X0) * 120.0 / (X120 - X0)
ty = lambda y: (Y0 - y) * 100.0 / (Y0 - Y100)
SER9 = {1: (0, 0, 0), 2.5: (255, 0, 0), 5: (0, 255, 0), 10: (0, 0, 255), 20: (0, 255, 255), 40: (255, 0, 255)}
rows9 = []
for eq, rgb in SER9.items():
    pts = blobs(img, rgb, 120 if eq != 1 else 90, (0, 757, 125, 1052), 6, 80)
    keep = []
    for (x, y, n) in pts:
        inset = (540 <= x <= 990 and 380 <= y <= 760)        # inset axes + labels
        legend = (x >= 1000 and 290 <= y <= 600)
        text = (330 <= x <= 470 and 440 <= y <= 620)         # 'Increasing [KOH]' and arrow (black)
        if inset or legend or (eq == 1 and text):
            continue
        keep.append((tx(x), ty(y)))
    keep.sort()
    for t, c in keep:
        rows9.append(dict(equiv=eq, t_min=round(t, 3), conv_pct=round(c, 3)))
with open(os.path.join(SRC, "fig9_conversion.csv"), "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=["equiv", "t_min", "conv_pct"]); w.writeheader(); w.writerows(rows9)

# ------------------------------------------------------------------ Fig. 10 (hydride 3, 1-40 equiv KOH)
img = np.asarray(Image.open(os.path.join(SRC, "emb-002.png")).convert("RGB"))
XT0, XT150 = 102.0, 938.0        # tick columns of t = 0 and 150 min
YC0, YC3 = 779.0, 117.5           # tick rows of 0 and 3.0 mM
tx = lambda x: (x - XT0) * 150.0 / (XT150 - XT0)
ty = lambda y: (YC0 - y) * 3.0 / (YC0 - YC3)
SER10 = {1: (0, 0, 0), 10: (255, 0, 0), 20: (0, 128, 0), 40: (0, 0, 255)}
rows10 = []
for eq, rgb in SER10.items():
    # post-acetophenone window only (t > 29 min, below 1.6 mM); black also above 0.8 mM (text and arrow below)
    ymin = YC0 - 1.6 * (YC0 - YC3) / 3.0
    ymax = YC0 - (0.8 if eq == 1 else 0.3) * (YC0 - YC3) / 3.0
    xmin = XT0 + 29.0 * (XT150 - XT0) / 150.0
    pts = blobs(img, rgb, 110, (int(ymin), int(ymax), int(xmin), 945), 4, 80)
    for (x, y, n) in sorted(pts):
        rows10.append(dict(equiv=eq, t_min=round(tx(x), 3), hydride_mM=round(ty(y), 4)))
with open(os.path.join(SRC, "fig10_hydride.csv"), "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=["equiv", "t_min", "hydride_mM"]); w.writeheader(); w.writerows(rows10)
print("Fig. 9 points per series:", {e: sum(r["equiv"] == e for r in rows9) for e in SER9})
print("Fig. 10 points per series:", {e: sum(r["equiv"] == e for r in rows10) for e in SER10})
