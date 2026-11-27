"""B5: vary the HBpin reservoir of (DTBM-SEGPHOS)CuH and compare with the theory (T3/T4/T8).

Parameter ensemble: the five published per-dataset fits (Tables S7-S11), the S1 consensus set and the
B3 global refit. For each set:
  (a) catalyst-limited TON_inf (CP and HBpin held at the DS1 values) against depth D = 1 + K h fX,
      varying K = k1/k-1 at fixed k-1 (fast exchange), engine vs the closed form ton_inf_mixed
      (decaying reservoir: kdR = kdiss1; first-order death of the alkyl mapped onto X; kd2 = 2 kdim);
  (b) optimum depth D* (closed form) and the gain at the operating depth;
  (c) loading slope s = dlnTON_inf/dln c0 at the operating point (engine and closed form);
  (d) counterfactuals in the real batch (DS1 conditions, HBpin limiting): no reservoir (k1 = 0),
      non-decaying reservoir (kdiss1 = 0), and deeper/shallower K; conversion at 10 h and final TON;
  (e) loading scan in the real batch: TON_cap and HBpin conversion at 10 h vs loading, K x {0, 1, 10}.
Writes out/b5_*.csv|json and figs/b5_*.png.
"""
import csv, json, os
import numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from tonkit import ton_inf
from tonkit.closed_forms import ton_inf_mixed, D_opt_decaying, loading_slope_mixed
from cuh_model import read_param_table, build, table_k, table_init, run, HERE

DS1 = table_init(read_param_table(7))
CP, HB, C0 = DS1["CP0"], DS1["HBpin0"], DS1["R0"] + DS1["LCuCp0"]
glob = json.load(open(os.path.join(HERE, "out", "b3_global_fit.json")))
SETS = {f"S{t}": table_k(read_param_table(t)) for t in (7, 8, 9, 10, 11)}
SETS["S1 consensus"] = dict(SETS["S7"], kins=1.86, kdim=17.4, k1=1.89e3 * SETS["S7"]["km1"])
SETS["global refit"] = dict(glob["global_fit"])


def mapping(k, a=CP, h=HB):
    """Map the network onto the T3 closed form (on-cycle pool = LCuH + LCuCp)."""
    back = k["ktm"] * h + k.get("kBHE", 0.0)
    fX = 1.0 / (1.0 + k["kins"] * a / back)          # fraction of the pool as LCuH
    fA = 1.0 - fX
    kP = k["ktm"] * h * fA                           # product per on-cycle Cu per s
    kd1_on_X = k.get("kdiss2", 0.0) * fA / fX        # alkyl death written as an X-death for the closed form
    K = k["k1"] / k["km1"]
    D = 1.0 + K * h * fX
    return dict(fX=fX, kP=kP, kd1=kd1_on_X, kd2=2.0 * k["kdim"], kdR=k.get("kdiss1", 0.0), K=K, D=D)


def engine_ton_inf(k, c0=C0, a=CP, h=HB):
    # start in the reservoir (as in the experiments); with no reservoir (k1 = 0) start as free LCuH
    if k.get("k1", 0) > 0:
        net = build(k, R0=c0, CP0=a, HBpin0=h, fixed_substrates=True)
    else:
        net = build(k, LCuH0=c0, CP0=a, HBpin0=h, fixed_substrates=True)
    r = ton_inf(net, t_max=1e13, live_tol=1e-9, half_time=False, rtol=1e-9, scale="auto", atol_scaled=1e-13)
    return r.TON


rows_a, rows_b = [], []
for lab, k in SETS.items():
    m = mapping(k)
    ton0 = ton_inf_mixed(m["kP"], m["kd1"], m["kd2"], C0, D=1.0, kdR=m["kdR"], fX=m["fX"])
    Dstar = D_opt_decaying(m["kP"], m["kd1"], m["kd2"], C0, m["kdR"], fX=m["fX"])
    ton_op = ton_inf_mixed(m["kP"], m["kd1"], m["kd2"], C0, D=m["D"], kdR=m["kdR"], fX=m["fX"])
    ton_star = ton_inf_mixed(m["kP"], m["kd1"], m["kd2"], C0, D=Dstar, kdR=m["kdR"], fX=m["fX"])
    rho = m["kd2"] * m["fX"] * C0 / (m["kd1"] * m["fX"]) if m["kd1"] > 0 else np.inf
    # engine at a few depths (scale K)
    for fK in [0.0, 1e-3, 1e-2, 0.1, 0.3, 1.0, 3.0, 10.0, 100.0]:
        kk = dict(k, k1=k["k1"] * fK) if fK > 0 else dict(k, k1=0.0)
        mm = mapping(kk) if fK > 0 else dict(m, D=1.0)
        D = mm["D"] if fK > 0 else 1.0
        te = engine_ton_inf(kk)
        tc = ton_inf_mixed(m["kP"], m["kd1"], m["kd2"], C0, D=D, kdR=m["kdR"] if fK > 0 else 0.0, fX=m["fX"])
        rows_a.append(dict(set=lab, K_scale=fK, D=D, TON_engine=te, TON_closed=tc, dev=te / tc - 1))
    s_eng = (np.log(engine_ton_inf(k, c0=C0 * 1.05)) - np.log(engine_ton_inf(k, c0=C0 / 1.05))) / (2 * np.log(1.05))
    s_cf = loading_slope_mixed(m["kP"], m["kd1"], m["kd2"], C0, D=m["D"], kdR=m["kdR"], fX=m["fX"])
    s_cf0 = loading_slope_mixed(m["kP"], m["kd1"], m["kd2"], C0, D=1.0, kdR=0.0, fX=m["fX"])
    rows_b.append(dict(set=lab, fX=m["fX"], kP=m["kP"], kd2=m["kd2"], kd1_on_X=m["kd1"], kdR=m["kdR"], K=m["K"],
                       D_operating=m["D"], D_star=Dstar, TON_noRes=ton0, TON_operating=ton_op, TON_at_Dstar=ton_star,
                       gain_operating=ton_op / ton0, gain_max=ton_star / ton0, eff_operating=ton_op / ton_star,
                       rho=rho, slope_engine=s_eng, slope_closed=s_cf, slope_noRes=s_cf0,
                       death_share_dimer_noRes=None))
    print(f"{lab:14s} fX={m['fX']:.4f} D={m['D']:7.1f} D*={Dstar:7.1f} gain_op={ton_op/ton0:7.2f} gain_max={ton_star/ton0:7.2f} "
          f"eff={ton_op/ton_star:.3f} TON0={ton0:8.1f} TONop={ton_op:8.1f} s_eng={s_eng:+.3f} s_cf={s_cf:+.3f} s_noRes={s_cf0:+.3f}")


def wcsv(name, rows):
    with open(os.path.join(HERE, "out", name), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys())); w.writeheader(); w.writerows(rows)


wcsv("b5a_ton_inf_vs_depth.csv", rows_a); wcsv("b5b_operating_point.csv", rows_b)
print("max |engine/closed - 1| over (a):", max(abs(r["dev"]) for r in rows_a))

# ---------------------------------------------------------------- curves for the figure (closed form, all sets)
fig, axs = plt.subplots(1, 3, figsize=(16, 4.6))
Ds = np.geomspace(1, 1e5, 200)
for lab, k in SETS.items():
    m = mapping(k)
    t0 = ton_inf_mixed(m["kP"], m["kd1"], m["kd2"], C0, D=1.0, kdR=0.0, fX=m["fX"])
    g = [ton_inf_mixed(m["kP"], m["kd1"], m["kd2"], C0, D=D, kdR=m["kdR"], fX=m["fX"]) / t0 for D in Ds]
    l, = axs[0].loglog(Ds, g, lw=1.5, label=lab)
    axs[0].plot(m["D"], ton_inf_mixed(m["kP"], m["kd1"], m["kd2"], C0, D=m["D"], kdR=m["kdR"], fX=m["fX"]) / t0, "o", color=l.get_color())
    ra = [r for r in rows_a if r["set"] == lab]
    axs[0].plot([r["D"] for r in ra], [r["TON_engine"] / ra[0]["TON_engine"] for r in ra], "x", color=l.get_color(), ms=5)
axs[0].plot(Ds, Ds, "k:", lw=0.8, label="order rule D^(n_d-n_p), n_d-n_p = 1")
axs[0].set_xlabel("depth D = 1 + K[HBpin]f_X"); axs[0].set_ylabel("TON_inf gain over D = 1")
axs[0].set_title("(a) decaying reservoir: lines closed form, x engine, o operating point"); axs[0].legend(fontsize=7)
axs[0].set_ylim(0.5, 1e3)

# ---------------------------------------------------------------- (d) counterfactual batches at DS1 conditions
rows_d = []
tt = np.linspace(0, 36000, 361)
for lab, k in SETS.items():
    for case, mod in [("published", {}), ("no reservoir (k1 = 0)", dict(k1=0.0)), ("non-decaying reservoir (kdiss1 = 0)", dict(kdiss1=0.0)),
                      ("K x 0.1", dict(k1=k["k1"] * 0.1)), ("K x 10", dict(k1=k["k1"] * 10)), ("no first-order death", dict(kdiss1=0.0, kdiss2=0.0))]:
        kk = dict(k); kk.update(mod)
        ini = dict(DS1)
        if kk["k1"] == 0:      # no reservoir: the charged Cu starts as free LCuH (and its HBpin as free HBpin)
            ini.update(LCuH0=DS1["R0"], R0=0.0, HBpin0=DS1["HBpin0"] + DS1["R0"])
        s = run(build(kk, **ini), tt, rtol=1e-8)
        live = s["LCuH"] + s["R"] + s["LCuCp"]
        P = s["P"] - DS1["P0"]
        hb_tot = DS1["HBpin0"] + DS1["R0"]
        i90 = np.argmax(P >= 0.9 * hb_tot) if np.any(P >= 0.9 * hb_tot) else None
        rows_d.append(dict(set=lab, case=case, conv10h=P[-1] / hb_tot, TON10h=P[-1] / C0, live_frac_10h=live[-1] / C0,
                           t90_h=tt[i90] / 3600 if i90 is not None else np.nan,
                           dead_dimer=2 * s["Dim"][-1] / C0, dead_R=s["CluR"][-1] / C0, dead_alkyl=s["CluA"][-1] / C0))
        if lab == "S7":
            axs[1].plot(tt / 3600, P / hb_tot, label=case)
wcsv("b5d_counterfactual_batch.csv", rows_d)
axs[1].set_xlabel("t / h"); axs[1].set_ylabel("conversion of HBpin"); axs[1].set_title("(d) DS1 batch, Table S7 constants"); axs[1].legend(fontsize=7)

# ---------------------------------------------------------------- (e) loading scan in the real batch (S7 constants)
rows_e = []
loads = np.geomspace(1e-5, 1e-2, 13)
k = SETS["S7"]
for fK in [0.0, 1.0, 10.0]:
    tons = []
    for c in loads:
        kk = dict(k, k1=k["k1"] * fK)
        ini = dict(DS1, R0=c if fK > 0 else 0.0, LCuH0=0.0 if fK > 0 else c, LCuCp0=0.0)
        s = run(build(kk, **ini), np.array([36000.0, 3.6e6]), rtol=1e-8)
        P10, Pend = s["P"][0] - DS1["P0"], s["P"][1] - DS1["P0"]
        rows_e.append(dict(K_scale=fK, c0=c, mol_pct=100 * c / (DS1["HBpin0"]), TON10h=P10 / c, TONend=Pend / c,
                           conv10h=P10 / (DS1["HBpin0"] + (c if fK > 0 else 0)), cap=(DS1["HBpin0"]) / c))
        tons.append(Pend / c)
    axs[2].loglog(loads * 1e3, tons, "o-", ms=3, label=f"K x {fK:g}")
axs[2].loglog(loads * 1e3, DS1["HBpin0"] / loads, "k:", lw=0.8, label="cap [HBpin]0/c0")
axs[2].set_xlabel("c0 / mM"); axs[2].set_ylabel("final TON (1000 h)"); axs[2].set_title("(e) DS1 substrates, S7 constants"); axs[2].legend(fontsize=7)
wcsv("b5e_loading_scan.csv", rows_e)
fig.tight_layout(); fig.savefig(os.path.join(HERE, "figs", "b5_reservoir.png"), dpi=130); plt.close(fig)
for r in rows_d:
    if r["set"] in ("S7", "global refit", "S1 consensus"):
        print(f"{r['set']:13s} {r['case']:36s} conv10h={r['conv10h']:.3f} TON10h={r['TON10h']:6.1f} live10h={r['live_frac_10h']:.3f} t90={r['t90_h']:.2f} h dimer={r['dead_dimer']:.3f} R={r['dead_R']:.3f} alkyl={r['dead_alkyl']:.3f}")

# ---------------------------------------------------------------- (f) crossover loading, non-decaying reference, death timing
from scipy.optimize import brentq
rows_f = []
for lab, k in SETS.items():
    m = mapping(k)
    g = lambda lc: np.log(ton_inf_mixed(m["kP"], m["kd1"], m["kd2"], np.exp(lc), D=m["D"], kdR=m["kdR"], fX=m["fX"]) /
                          ton_inf_mixed(m["kP"], m["kd1"], m["kd2"], np.exp(lc), D=1.0, kdR=0.0, fX=m["fX"]))
    try:
        cx = float(np.exp(brentq(g, np.log(1e-8), np.log(1.0))))
    except ValueError:
        cx = np.nan
    # first-order floor with the reservoir: TON -> kP/(kdR (D-1) + kd1 fX) at low loading
    floor = m["kP"] / (m["kdR"] * (m["D"] - 1) + m["kd1"] * m["fX"])
    # death timing in the DS1 batch: Cu lost before / after 99 % HBpin conversion
    tt2 = np.linspace(0, 36000, 3601)
    s = run(build(k, **DS1), tt2, rtol=1e-8)
    dead = (2 * s["Dim"] + s["CluR"] + s["CluA"]) / C0
    P = s["P"] - DS1["P0"]; hb_tot = DS1["HBpin0"] + DS1["R0"]
    i99 = int(np.argmax(P >= 0.99 * hb_tot)); i50 = int(np.argmax(P >= 0.5 * hb_tot)); i90 = int(np.argmax(P >= 0.9 * hb_tot))
    rows_f.append(dict(set=lab, c_cross_mM=1e3 * cx, mol_pct_cross=100 * cx / DS1["HBpin0"], TON_floor_lowload=floor,
                       dead_at_50pct=float(dead[i50]), dead_at_90pct=float(dead[i90]), dead_at_99pct=float(dead[i99]), dead_at_10h=float(dead[-1]), t99_h=tt2[i99] / 3600))
    print(f"{lab:13s} reservoir helps above c0 = {1e3*cx:6.2f} mM ({100*cx/DS1['HBpin0']:.2f} mol% of HBpin); low-loading TON floor {floor:6.1f}; "
          f"Cu dead at 50/90/99% conv {dead[i50]:.2f}/{dead[i90]:.2f}/{dead[i99]:.2f}, at 10 h {dead[-1]:.3f}")
wcsv("b5f_crossover_death_timing.csv", rows_f)

# non-decaying reference curve (S7): gain follows D up to the first-order ceiling
k = SETS["S7"]; m = mapping(k)
fig, ax = plt.subplots(figsize=(5.5, 4.2))
t0 = ton_inf_mixed(m["kP"], m["kd1"], m["kd2"], C0, D=1.0, kdR=0.0, fX=m["fX"])
for kdR, lab in [(m["kdR"], "published (kdiss1 from R)"), (0.0, "same, kdiss1 = 0"), (m["kdR"] / 10, "kdiss1 / 10")]:
    ax.loglog(Ds, [ton_inf_mixed(m["kP"], m["kd1"], m["kd2"], C0, D=D, kdR=kdR, fX=m["fX"]) / t0 for D in Ds], label=lab)
ax.loglog(Ds, Ds, "k:", lw=0.8, label="D (order rule)")
ax.axvline(m["D"], color="0.5", lw=0.8, ls="--"); ax.text(m["D"] * 1.1, 0.7, "operating D", fontsize=7)
ax.set_ylim(0.5, 1e5); ax.set_xlabel("D"); ax.set_ylabel("TON_inf gain"); ax.set_title("Case B (S7): order rule and its decaying-reservoir cap", fontsize=9)
ax.legend(fontsize=7); fig.tight_layout(); fig.savefig(os.path.join(HERE, "figs", "b5_order_rule_S7.png"), dpi=130); plt.close(fig)
