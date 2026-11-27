"""Shared settings for the P2 sweeps (project 22). All numbers come from the tonkit engine
(06_scripts/tonkit); closed forms are the P1/T1-T8 results as ported in tonkit.closed_forms."""
import os
import sys
import warnings

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "..", "..", "06_scripts", "tonkit"))
warnings.filterwarnings("ignore", message="lsoda")

from tonkit import ton_inf, ton_T, simulate          # noqa: E402,F401
from tonkit import networks as nw                     # noqa: E402,F401
from tonkit import closed_forms as cf                 # noqa: E402,F401
from tonkit.sweep import grid, pmap, write_csv        # noqa: E402,F401

OUT = os.path.join(HERE, "outputs")
FIGS = os.path.join(HERE, "figs")
NPROC = int(os.environ.get("TONKIT_NPROC", "2"))

# integration settings
TOY = dict()                                           # toy networks: engine defaults (LSODA, rtol 1e-8)
SPAN = dict(rtol=1e-6, scale="auto", atol_scaled=1e-11)   # energetic-span networks (see tonkit.profile, README)
LIVE_TOL_SPAN = 1e-9


KON_MAX = 1e7     # s^-1: association-limited k_on; k_off = k_on / K_R, so deep reservoirs exchange more slowly


def koff_for(K, koff0=1e4):
    """Exchange rate k_off for depth K: koff0 for shallow reservoirs, k_on capped at KON_MAX for deep ones."""
    return min(koff0, KON_MAX / max(K, 1.0))


def ton_inf_r(net, **kw):
    """ton_inf with a fallback to scaled variables if LSODA gives up on a very stiff network."""
    try:
        return ton_inf(net, **kw)
    except RuntimeError:
        kw = dict(kw); kw.setdefault("scale", "auto"); kw.setdefault("atol_scaled", 1e-12); kw.setdefault("live_tol", 1e-9)
        return ton_inf(net, **kw)


def ton_T_r(net, T, **kw):
    try:
        return ton_T(net, T, **kw)
    except RuntimeError:
        return ton_T(net, T, scale="auto", atol_scaled=1e-12, **kw)


def logspace_k(lo, hi, n):
    return np.logspace(lo, hi, n)


def rel(a, b):
    return float(a / b - 1.0)


class Log:
    """Print to stdout and keep lines for the .txt output file."""
    def __init__(self, path):
        self.path, self.lines = path, []

    def __call__(self, *a):
        s = " ".join(str(x) for x in a)
        print(s, flush=True)
        self.lines.append(s)

    def close(self):
        with open(self.path, "w") as fh:
            fh.write("\n".join(self.lines) + "\n")
