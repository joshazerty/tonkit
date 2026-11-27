"""F2 (2026-10-14): check of the Case F inputs against the Nascimento & Fogg 2019 SI PDF (now on disk:
01_literature/si/Nascimento2019_CAACProductivity_SI.pdf, section S1.2 and Table S1, p. S4).

Confirmed against the PDF:
  Table S1 TON (x1e3): nG 19.6 (50 ppm), 19.3 (1 ppm); nG(C1) 6.5 (50 ppm), 27.8 (1 ppm)  -> as used in f1_loading.py
  Conditions: styrene self-metathesis, 0.400 mmol styrene + dodecane (GC standard) in C6H6, 200 mM styrene,
              50 C, 24 h, KTp quench, GC-FID                                                  -> as used
  ppm: mol Ru per mol styrene (50 ppm = 0.020 umol Ru per 0.400 mmol styrene)                     -> as used
  TON: not defined in words; per styrene consumed follows from nG at 50 ppm (19.6e3 = 98 % of the 20 000 cap per
       styrene; per stilbene the cap would be 10 000).                                          -> as used
Not available from the paper: time courses (24 h end point only), so whether the 1-ppm run had stopped by 24 h
cannot be checked; f1 treats both TONs as end-of-life values after the cap correction.

Below: the effect of using the exact charges of the procedure instead of the nominal 50 / 1 ppm
(14.0 uL of 1.0 mg/mL nG(C1), M = 684.7 g/mol; 0.394 nmol at 1 ppm; a 50 uL t0 aliquot is removed before the catalyst).
Output: out/f2_si_check.json
"""
import json, os
import numpy as np
from scipy.optimize import brentq

HERE = os.path.dirname(os.path.abspath(__file__))
MW = 319.5 + 193.2 + 101.07 + 70.90          # RuCl2(C1)(=CH-C6H3(NO2)OiPr); C1 = C23H29N
n50 = 14.0e-3 / MW                           # mmol
n1 = 0.394e-6                                # mmol, as printed
phi = lambda u: np.log1p(u) / u


def fit(ppm50, ppm1):
    cap = lambda p: 1e6 / p
    tinf = lambda ton, p: -cap(p) * np.log1p(-ton / cap(p))
    t50, t1 = tinf(6.5e3, ppm50), tinf(27.8e3, ppm1)
    r = ppm50 / ppm1
    lu = brentq(lambda lu: phi(r * np.exp(lu)) / phi(np.exp(lu)) - t50 / t1, np.log(1e-8), np.log(1e6))
    u50 = r * np.exp(lu)
    return dict(ppm50=ppm50, ppm1=ppm1, u50=u50, gain_D10_at_50ppm=phi(u50 / 10) / phi(u50),
                gain_D100_at_50ppm=phi(u50 / 100) / phi(u50), ceiling_50ppm=u50 / np.log1p(u50))


sty = 0.400 * (1 - 0.050 / 1.987)
out = dict(nominal=fit(50.0, 1.0), exact=fit(n50 / sty * 1e6, n1 / sty * 1e6),
           nG_C1_charge_50ppm_umol=n50 * 1e3, nG_C1_MW=MW,
           confirmed=["Table S1 TONs", "200 mM styrene, C6H6, 50 C, 24 h, GC-FID", "ppm = mol Ru / mol styrene",
                      "TON per styrene (from the 98 % cap fraction of nG at 50 ppm)"],
           not_checkable=["time courses / whether the 1-ppm run had ended at 24 h"])
out["relative_change_gain_D10"] = out["exact"]["gain_D10_at_50ppm"] / out["nominal"]["gain_D10_at_50ppm"] - 1
json.dump(out, open(os.path.join(HERE, "out", "f2_si_check.json"), "w"), indent=1)
print(json.dumps({k: out[k] for k in ("nominal", "exact", "relative_change_gain_D10")}, indent=1))
