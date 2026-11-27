"""Case B (CuH, Ryan et al. 2026, Angew. Chem. Novit. 2, e70025): the published COPASI models,
rebuilt in tonkit, plus the raw time courses of SI Tables S20-S38.

Mechanism of SI Fig. S62A / main-text Fig. 10A (L = DTBM-SEGPHOS), species names used here:
    LCuH + CP      -> LCuCp                 kins        (on cycle; CP = cyclopentene or other alkene)
    LCuCp          -> LCuH + CP             kBHE        (beta-H elimination)
    LCuCp + HBpin  -> LCuH + P              ktm         (transmetalation; P = alkyl-Bpin)
    LCuH + HBpin  <-> R                     k1, k-1     (R = LCu(mu-H)2Bpin, the off-cycle reservoir)
    2 LCuH         -> Dim                   kdim        (COPASI mass action: event convention, d[LCuH]/dt = -2 kdim [LCuH]^2)
    R              -> CluR + L + HBpin      kdiss1      (unimolecular ligand loss -> clusters; reservoir decays)
    LCuCp          -> CluA + L + CP         kdiss2      (same from the alkyl; Figs. S62-S66)
    LCuH           -> CluA + L              kdiss2      (Fig. S68 / Table S13 only: kdiss2 acts on LCuH)
Dead metal: Dim (2 Cu), CluR, CluA (1 Cu each). COPASI writes 'LCuH + LCuH -> L2Cu2H2' with mass action
v = k[LCuH]^2 and stoichiometry 2, hence the event convention (checked against Table S17 in b1_factor2.py).
"""
from __future__ import annotations

import csv
import os
import re
from dataclasses import dataclass, field

import numpy as np

from tonkit import Network
from tonkit.ode import simulate

HERE = os.path.dirname(os.path.abspath(__file__))
PROJ = os.path.abspath(os.path.join(HERE, "..", "..", ".."))
DOCX = os.path.join(PROJ, "03_calculations", "00_literature_data", "ryan2026", "docx_tables")

# ----------------------------------------------------------------------------------------- parsing
_SUP = str.maketrans({"–": "-", "−": "-", "—": "-"})


def parse_value(s: str) -> float:
    """'7.83 × 103 M–1s–1' -> 7830.0; '0.118 M' -> 0.118; '2.55 × 10–3 s–1' -> 2.55e-3.
    The docx export flattens superscripts, so 'x 10–3' means 10^-3 (exponent digits follow '10')."""
    s = s.translate(_SUP).strip()
    m = re.match(r"^\s*(-?[0-9.]+)\s*(?:×|x)\s*10\s*(-?\d+)", s)
    if m:
        return float(m.group(1)) * 10.0 ** int(m.group(2))
    m = re.match(r"^\s*(-?[0-9.]+(?:[eE][-+]?\d+)?)", s)
    if m:
        return float(m.group(1))
    raise ValueError(f"cannot parse {s!r}")


def read_param_table(n: int, column: int = 0) -> dict:
    """SI Table Sn (best-fit parameters) -> {name: value}. column picks a dataset column."""
    out = {}
    with open(os.path.join(DOCX, f"table_S{n}.csv"), encoding="utf8") as f:
        rows = list(csv.reader(f))
    for r in rows[1:]:
        name = r[0].replace("–", "-").strip()
        name = name.rstrip("a") if name.startswith("kdim") else name
        try:
            out[name] = parse_value(r[1 + column])
        except (ValueError, IndexError):
            pass
    return out


def read_timecourse(n: int) -> dict:
    """SI Table Sn (raw time course) -> {'t': array, column_name: array}; '–' -> nan."""
    with open(os.path.join(DOCX, f"table_S{n}.csv"), encoding="utf8") as f:
        rows = list(csv.reader(f))
    head = rows[0]
    data = []
    for r in rows[1:]:
        if not r or not r[0].strip():
            continue
        vals = []
        for x in r:
            x = x.strip().translate(_SUP)
            try:
                vals.append(float(x))
            except ValueError:
                vals.append(np.nan)
        data.append(vals)
    a = np.array(data, dtype=float)
    out = {"t": a[:, 0]}
    for j, h in enumerate(head[1:], start=1):
        key = h.split("/")[0].strip().strip("[]").strip()
        key = key.replace("[", "").replace("]", "")
        out[key] = a[:, j]
    return out


def read_multi_timecourse(n: int) -> list:
    """Tables S33/S38: three (time, conc) column pairs under a 'Dataset k' header row."""
    with open(os.path.join(DOCX, f"table_S{n}.csv"), encoding="utf8") as f:
        rows = list(csv.reader(f))
    sets = []
    ncol = len(rows[0])
    for j in range(0, ncol, 2):
        t, c = [], []
        for r in rows[2:]:
            try:
                tt = float(r[j].translate(_SUP)); cc = float(r[j + 1].translate(_SUP))
            except (ValueError, IndexError):
                continue
            t.append(tt); c.append(cc)
        sets.append((np.array(t), np.array(c)))
    return sets


# ----------------------------------------------------------------------------------------- model
DEFAULT_K = dict(kins=1.86, kBHE=2.6e-3, ktm=7.83e3, k1=6.33e5, km1=3.05e2, kdim=17.4,
                 kdiss1=3.0e-5, kdiss2=4.0e-5)


def build(k: dict, LCuH0=0.0, R0=0.0, LCuCp0=0.0, CP0=0.12, HBpin0=0.09, P0=0.0,
          fixed_substrates=False, name="ryan2026_cuh", diss2_from="LCuCp") -> Network:
    """The Fig. 10A network with event-convention kdim (COPASI). Missing keys default to 0
    (a step with k = 0 is dropped). fixed_substrates holds CP and HBpin constant (TON_inf)."""
    kk = dict(DEFAULT_K); kk.update({kx: v for kx, v in k.items() if v is not None})
    net = Network(name)
    net.add_species("LCuH", catalyst=True, conc0=LCuH0, role="X (free CuH, dimerises)")
    net.add_species("R", catalyst=True, conc0=R0, role="reservoir LCu(H2Bpin)")
    net.add_species("LCuCp", catalyst=True, conc0=LCuCp0, role="on-cycle alkyl")
    net.add_species("Dim", dead=True, metal=2, role="L2Cu2H2 -> clusters")
    net.add_species("CluR", dead=True, role="clusters from R")
    net.add_species("CluA", dead=True, role="clusters from LCuCp")
    net.add_species("CP", conc0=CP0, fixed=fixed_substrates)
    net.add_species("HBpin", conc0=HBpin0, fixed=fixed_substrates)
    net.add_species("P", conc0=P0)
    net.add_species("L")
    net.add_reaction("LCuH + CP -> LCuCp", k=kk["kins"], id="ins")
    if kk.get("kBHE", 0) > 0:
        net.add_reaction("LCuCp -> LCuH + CP", k=kk["kBHE"], id="bhe")
    net.add_reaction("LCuCp + HBpin -> LCuH + P", k=kk["ktm"], id="tm")
    if kk.get("k1", 0) > 0:
        net.add_reaction("LCuH + HBpin -> R", k=kk["k1"], id="ads")
        net.add_reaction("R -> LCuH + HBpin", k=kk["km1"], id="des")
    if kk.get("kdim", 0) > 0:
        net.add_reaction("2 LCuH -> Dim", k=kk["kdim"], id="dim", convention="event")
    if kk.get("kdiss1", 0) > 0 and kk.get("k1", 0) > 0:
        net.add_reaction("R -> CluR + L + HBpin", k=kk["kdiss1"], id="diss1")
    if kk.get("kdiss2", 0) > 0:
        if diss2_from == "LCuCp":      # Fig. S62-S66 (cyclopentene): from the alkyl, releasing the alkene
            net.add_reaction("LCuCp -> CluA + L + CP", k=kk["kdiss2"], id="diss2")
        elif diss2_from == "LCuH":     # Fig. S68 (trans-3-hexene, Table S13): from LCuH itself
            net.add_reaction("LCuH -> CluA + L", k=kk["kdiss2"], id="diss2")
        else:
            raise ValueError(diss2_from)
    return net


def table_k(tab: dict) -> dict:
    """Map SI table names to model keys."""
    m = {"kins": "kins", "kBHE": "kBHE", "ktm": "ktm", "k1": "k1", "k-1": "km1", "kdim": "kdim",
         "kdiss1": "kdiss1", "kdiss2": "kdiss2"}
    out = {v: tab[kx] for kx, v in m.items() if kx in tab}
    # a table without kdiss2 means the step is absent from that fit
    out.setdefault("kdiss2", 0.0)
    out.setdefault("kBHE", 0.0)
    return out


def table_init(tab: dict, alkene_key="[cyclopentene]0") -> dict:
    g = lambda key, d=0.0: tab.get(key, d)
    return dict(R0=g("[LCuH2Bpin]0"), LCuCp0=g("[LCu(cyclopentyl)]0"), CP0=g(alkene_key),
                HBpin0=g("[HBpin]0"), P0=g("[(cyclopentyl)Bpin]0"), LCuH0=g("[LCuH]0"))


def run(net: Network, t_eval, rtol=1e-9):
    t_eval = np.asarray(t_eval, dtype=float)
    res, _ = simulate(net, float(t_eval[-1]) * 1.0000001, t_eval=t_eval, rtol=rtol, scale="auto",
                      atol_scaled=1e-12)
    return {n: res.y[i] for i, n in enumerate(res.names)} | {"t": res.t}


# ----------------------------------------------------------------------------------------- metrics
@dataclass
class Fit:
    name: str
    species: dict = field(default_factory=dict)     # name -> dict(rmse, nrmse, r2, n)

    def row(self):
        return {s: v for s, v in self.species.items()}


def metrics(obs, sim):
    m = np.isfinite(obs)
    o, s = obs[m], sim[m]
    if len(o) < 2:
        return dict(n=int(len(o)), rmse=np.nan, nrmse=np.nan, r2=np.nan, bias=np.nan)
    res = s - o
    rmse = float(np.sqrt(np.mean(res**2)))
    rng = float(np.nanmax(o) - np.nanmin(o))
    ss_tot = float(np.sum((o - o.mean())**2))
    r2 = 1 - float(np.sum(res**2)) / ss_tot if ss_tot > 0 else np.nan
    return dict(n=int(len(o)), rmse=rmse, nrmse=rmse / rng if rng > 0 else np.nan, r2=r2,
                bias=float(np.mean(res)))


def noise_floor(t, y):
    """Point-to-point noise estimate: std of second differences / sqrt(6) (smooth signal assumed)."""
    m = np.isfinite(y)
    y = y[m]
    if len(y) < 5:
        return np.nan
    d2 = y[2:] - 2 * y[1:-1] + y[:-2]
    return float(np.std(d2) / np.sqrt(6))
