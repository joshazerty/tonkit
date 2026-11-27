"""Case C: Noyori ATH (Hall et al., ACS Catal. 2019, 9, 2079), the COPASI model of SI p. 15, rebuilt in tonkit.

    1 + KOH        -> 2              k1   = 1000  M^-1 s^-1   (activation)
    2 + IPA       <-> 3 + Ac         k2   = 0.032, k-2 = 1 M^-1 s^-1  (SI prints k2 = 1, k-2 = 0.032: swapped, see HALL)
    3 + AP        <-> 2 + PE         k3   = 1, k-3 = 0.168 M^-1 s^-1
    2 + KOH       <-> 4              k4   = 1 M^-1 s^-1, k-4 = 0.1 s^-1   (base adduct = the reservoir, on 2)
    3              -> 5              k5   = 1e-4 s^-1                     (first-order deactivation, from 3)
(mL/(mmol s) = M^-1 s^-1.) Events: catalyst added at 600 s, acetophenone at 1200 s (SI); the FlowNMR
runs of Figs. 9-10 pre-incubate about 17 min (Fig. 10: catalyst at ~10 min, acetophenone at ~27 min).
The authors state the constants were chosen to fit trends and are not intrinsic.
"""
from __future__ import annotations
import numpy as np
from tonkit import Network
from tonkit.ode import simulate

# As printed in the SI (p. 15). Rebuilt with these, the model does NOT give the authors' Figs. 8b/11a
# (equilibrium conversion 99.98 % instead of 86 %; [2] ~ 0 instead of [2] ~ [3]).
HALL_PRINTED = dict(k1=1000.0, k2=1.0, km2=0.032, k3=1.0, km3=0.168, k4=1.0, km4=0.1, k5=1e-4)
# k2 and k-2 swapped: reproduces Figs. 8b/11a to the reading precision (c1_reproduce.py), the initial 1:1 [2]:[3]
# ratio and Kcat -> 0.88 stated in the text, and the 86-87 % equilibrium conversion of Figs. 2-3, 11b.
HALL = dict(HALL_PRINTED, k2=0.032, km2=1.0)
IPA0 = 12.64


def build(k=None, Ru=0.002, KOH=0.02, AP=0.0, IPA=IPA0, n_KOH=1.0, state=None, fixed=False):
    """state: dict of concentrations overriding the defaults (to chain event phases).
    n_KOH: rate-law order in KOH of the adduct step (1 = SI model; Scheme 3 hints at 1/4).
    fixed: hold AP, IPA, Ac, PE, KOH (catalyst-limited TON at fixed composition)."""
    kk = dict(HALL); kk.update(k or {})
    net = Network("hall2019_ath")
    s = dict(C1=Ru, C2=0.0, C3=0.0, C4=0.0, C5=0.0, KOH=KOH, IPA=IPA, Ac=0.0, AP=AP, PE=0.0)
    if state:
        s.update({kk_: v for kk_, v in state.items() if kk_ in s})
    net.add_species("C1", catalyst=True, conc0=s["C1"])
    net.add_species("C2", catalyst=True, conc0=s["C2"])
    net.add_species("C3", catalyst=True, conc0=s["C3"])
    net.add_species("C4", catalyst=True, conc0=s["C4"])
    net.add_species("C5", dead=True, conc0=s["C5"])
    for sp in ("KOH", "IPA", "Ac", "AP", "PE"):
        net.add_species(sp, conc0=s[sp], fixed=fixed and sp != "PE")
    net.objective = {"type": "species", "name": "PE"}
    net.add_reaction("C1 + KOH -> C2", k=kk["k1"], id="act")
    net.add_reaction("C2 + IPA <-> C3 + Ac", k=kk["k2"], k_rev=kk["km2"], id="r2")
    net.add_reaction("C3 + AP <-> C2 + PE", k=kk["k3"], k_rev=kk["km3"], id="r3")
    if kk["k4"] > 0:
        if n_KOH == 1.0:      # SI model: mass action, KOH consumed by the adduct
            net.add_reaction("C2 + KOH <-> C4", k=kk["k4"], k_rev=kk["km4"], id="r4")
        else:                 # Scheme 3 variant: K_R = (k4/k-4) [KOH_excess]^n, excess taken as constant
            kex = max(Ru_excess_default(state, KOH, Ru), 0.0)
            if kex > 0:
                net.add_reaction("C2 -> C4", k=kk["k4"] * kex ** n_KOH, id="r4")
                net.add_reaction("C4 -> C2", k=kk["km4"], id="r4_rev")
    net.add_reaction("C3 -> C5", k=kk["k5"], id="d5")
    return net


def Ru_excess_default(state, KOH, Ru):
    """Free KOH after activation (KOH0 - Ru), from the phase-1 inputs or a carried state."""
    if state is not None and "KOH_excess" in state:
        return state["KOH_excess"]
    return KOH - Ru


NAMES = ["C1", "C2", "C3", "C4", "C5", "KOH", "IPA", "Ac", "AP", "PE"]


def run_events(k=None, Ru=0.002, KOH=0.02, AP0=0.4, t_pre=600.0, t_after=10000.0, t_eval=None, n_KOH=1.0,
               rtol=1e-9):
    """Phase 1: catalyst + KOH in IPA for t_pre. Phase 2: add acetophenone, run t_after.
    Returns dict of arrays on t_eval (times measured from acetophenone addition; negative = pre-incubation)."""
    net1 = build(k, Ru=Ru, KOH=KOH, AP=0.0, n_KOH=n_KOH)
    t1 = np.linspace(0, t_pre, 61)
    r1, _ = simulate(net1, t_pre, t_eval=t1, rtol=rtol, scale="auto")
    st = {n: r1.y[i, -1] for i, n in enumerate(r1.names)}
    st["AP"] = AP0
    st["KOH_excess"] = KOH - Ru
    net2 = build(k, state=st, n_KOH=n_KOH)
    if t_eval is None:
        t_eval = np.linspace(0, t_after, 1001)
    r2, _ = simulate(net2, float(t_eval[-1]) * 1.0000001, t_eval=t_eval, rtol=rtol, scale="auto")
    out = {n: r2.y[i] for i, n in enumerate(r2.names)}
    out["t"] = r2.t
    out["pre"] = {n: r1.y[i] for i, n in enumerate(r1.names)} | {"t": r1.t - t_pre}
    out["conv"] = out["PE"] / AP0
    return out
