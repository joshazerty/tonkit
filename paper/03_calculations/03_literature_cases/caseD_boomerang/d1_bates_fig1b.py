"""D1: Case D, Hoveyda-Grubbs boomerang (Bates et al., ACS Catal. 2014, 4, 2387), Fig. 1b right panel:
CM of trans-anethole 3 with methyl acrylate, 0.05 mol % HII, 70 C, with and without 1 equiv (per Ru) of the
styrenyl ether A (the release-return reservoir). The run without A stops at incomplete conversion, so its
TON is catalyst-limited: the panel is a direct experimental test of the no-go (T1).

Read from the embedded 300 ppi raster (pdfimages, page 3 image 0) by pixel: plot box 0 % at row 994, 100 % at
row 747; t = 0 at column 558.5, 1 h per 62.2 px (ticks at 620, 682, 744, 807). Red = no A (filled circles,
colour mask); black = added A (open diamonds: top outline in the marker column + half the diamond height).
Reading precision about +-1 % of 3. Writes out/d1_bates.json.
"""
import json, os
import numpy as np
from PIL import Image
HERE = os.path.dirname(os.path.abspath(__file__))
a = np.asarray(Image.open(os.path.join(HERE, "digitised", "bates2014_fig1_p3img0.png")).convert("RGB")).astype(int)
Y0, Y100, X0, PXH = 994.0, 747.0, 558.5, 62.2
pct = lambda y: (Y0 - y) * 100.0 / (Y0 - Y100)
times = [0.29, 1.0, 2.0, 3.0, 4.0]
red = (a[:, :, 0] > 200) & (a[:, :, 1] < 80) & (a[:, :, 2] < 80)
neutral_dark = (a.sum(axis=2) < 300) & ((a.max(axis=2) - a.min(axis=2)) < 60)   # black, not the red markers
H_DIAMOND = 9.0     # outline-to-outline height of the open diamonds where both outlines are visible (1-3 h)
rows = []
for t in times:
    x = int(round(X0 + t * PXH))
    cols = slice(max(x - 2, 0), x + 3)
    yr = np.where(red[750:990, cols].any(axis=1))[0] + 750
    yb = np.where(neutral_dark[750:990, x])[0] + 750
    yb = yb[(yb < 760) | (yb > 822) | (x < 612)]          # skip the panel text ('0.05 mol % HII', '70 C')
    yb_c = yb[0] + H_DIAMOND / 2                          # centre = top outline + half height (bottom can hide under red)
    rows.append(dict(t_h=t, pct3_noA=round(pct(np.median(yr)), 1), pct3_withA=round(pct(yb_c), 1)))
for r in rows:
    print(r)
noA, withA = rows[-1]["pct3_noA"], rows[-1]["pct3_withA"]
conv_noA, conv_A = 100 - noA, 100 - withA
# time stretch: time at which the A run reaches the no-A conversion at 1 h, by linear interpolation
c_noA_1h = 100 - rows[1]["pct3_noA"]
tA = np.array([r["t_h"] for r in rows]); cA = np.array([100 - r["pct3_withA"] for r in rows])
t_match = float(np.interp(c_noA_1h, cA, tA))
out = dict(source="Bates 2014 Fig. 1b (0.05 mol % HII, 70 C, DCE, anethole + 6 methyl acrylate)", points=rows,
           conversion_4h=dict(no_A=conv_noA, with_A=conv_A), TON_4h=dict(no_A=conv_noA / 100 / 5e-4, with_A=conv_A / 100 / 5e-4),
           TON_ratio_4h=conv_A / conv_noA, with_A_still_converging_pct_per_h=(rows[-2]["pct3_withA"] - withA),
           time_stretch_at_noA_1h_conversion=t_match / 1.0,
           reading="pixel read of the published raster, +-1 % of 3; TON per anethole, 2000 = cap at 0.05 mol %")
json.dump(out, open(os.path.join(HERE, "out", "d1_bates.json"), "w"), indent=1)
print(f"4 h: conversion {conv_noA:.1f} % (no A) vs {conv_A:.1f} % (A, still rising {out['with_A_still_converging_pct_per_h']:.1f} %/h); "
      f"TON {out['TON_4h']['no_A']:.0f} vs {out['TON_4h']['with_A']:.0f}, ratio {out['TON_ratio_4h']:.3f}; "
      f"time stretch ~{t_match:.1f}x at the 1 h no-A conversion")
