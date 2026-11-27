"""D2 (P6 revision): what the boomerang experiment can and cannot resolve.

The control stops at 76.9 % conversion (TON 1538, cap 2000). Read with the cap correction of the Ru-CAAC case
(turnover first order in anethole, first-order death in a closed batch): TON_cap = cap [1 - exp(-TON_inf / cap)].
If a share rho of the deactivation were second order, a fast reservoir of depth D = 3.1 on the decomposing species would raise
TON_inf by G = D ln(1 + rho/D) / ln(1 + rho) (main text eq mixedmain). The observed (capped) ratio is then at most 1.30 (= cap/1538).
Writes out/d2_resolution.json.
"""
import json, math, os
HERE = os.path.dirname(os.path.abspath(__file__))
cap, conv_ctrl, D = 2000.0, 0.769, 3.1
ton_obs = conv_ctrl*cap
ton_inf = -cap*math.log(1 - conv_ctrl)
rows = []
for rho in (0.0, 0.1, 0.25, 0.5, 1.0, 2.0, 5.0, 20.0):
    G = 1.0 if rho == 0 else D*math.log(1 + rho/D)/math.log(1 + rho)
    obs = cap*(1 - math.exp(-ton_inf*G/cap))
    rows.append(dict(rho=rho, G_inf=G, TON_cap_with_A=obs, observed_ratio=obs/ton_obs, conversion_with_A=obs/cap))
out = dict(control_TON_obs=ton_obs, control_TON_inf_capcorrected=ton_inf, max_observable_ratio=cap/ton_obs, D=D, rows=rows,
           A_run_4h=dict(conversion=0.739, still_rising_pct_per_h=2.4, control_equivalent_hours=4/D))
json.dump(out, open(os.path.join(HERE, "out", "d2_resolution.json"), "w"), indent=1)
print(f"control TON {ton_obs:.0f}, cap-corrected TON_inf {ton_inf:.0f}; max observable ratio {cap/ton_obs:.2f}")
for r in rows:
    print(f"rho {r['rho']:5.2f}: G_inf {r['G_inf']:.3f} -> observed ratio {r['observed_ratio']:.3f} (conversion {100*r['conversion_with_A']:.1f} %)")
