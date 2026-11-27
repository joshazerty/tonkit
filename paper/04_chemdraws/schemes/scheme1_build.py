"""Scheme 1 - reservoirs and deactivation channels in the case systems (P4; chemistry checked 2026-10-14; revised P6 2026-10-15).

ACS Document 1996 style, CDXML written with the chemdraw-figures toolkit and rendered in ChemDraw.
Species are labelled formulae taken from the source papers; each line was checked against them on 2026-10-14
(log: 02_history/2026-10-14_scheme1_chemistry_check.md).
P6 revision (2026-10-15, referee review): tiles in the order of the main text and without case letters; regime tags as
established in the revised text: boomerang "order not established" (the capped measurement cannot resolve it);
CuH "second order + decaying reservoir" (the source: at low [LCuH] the unimolecular route dominates); ATH "first order
(model)"; Fe-TAML "mostly first order (published constants)".
  Boomerang  Bates 2014 (ACS Catal.): A = o-isopropoxystyrene recaptures Ru-1 and re-forms HII; decomposition in the
             anethole CM not assigned; TON not lowered by A (ratio >= 0.96, capped).
  ATH        Hall 2019 (ACS Catal.): 1 = RuCl[(R,R)-TsDPEN](mesitylene); 4 = base adducts of 2 (OH- or iPrO-; structure not
             established); 3 -> 5 by rate-limiting mesitylene loss to hydride-bridged dimers, then Ru nanoparticles (Scheme 6).
  Pd-GPhos   Raguram 2024 (JACS): 1a = 4-bromothiazole, ring-opened by NaOTMS to 1a-dec; 1a-dec displaces GPhos from Pd
             (model M2); branch point at Pd(0) I assumed by the authors; resting state III = GPhosPd(Ar)(OTMS).
  CuH        Ryan 2026 (Angew. Chem. Novit.): LCu(mu-H)2Bpin adduct; LCuH dimerisation to L2Cu2H2, then ligand loss to
             L2Cu3H3 / L2Cu4H4 clusters (X-ray); both resting states decompose to clusters (Table 1, Fig. 9A, S68).
  Ru-CAAC    Nascimento & Fogg 2019 (JACS): bimolecular coupling of RuCl2(CAAC)(=CH2) releases C2H4; beta-H elimination of the
             ruthenacyclobutane (propene) is 2 % for nG(C1); no reservoir in the paper.
  Fe-TAML    Ma 2024 (ACS Sustainable Chem. Eng.): RC + H2O2 <=> AC; AC -> IC (k_i), 2 AC -> 2 IC (k_2i), AC + H2O2 -> IC (k_oi).
Run: python3 scheme1_build.py <toolkit dir> <out.cdxml>
Markup in the strings: _{..} subscript, ^{..} superscript, ~..~ italic (the asterisk is literal: L*).
"""
import re
import sys

sys.path.insert(0, sys.argv[1])
from cdxml_build import Page  # noqa: E402
import acs_style as A  # noqa: E402

P, I, SUB, SUP, BOLD = A.PLAIN, A.ITALIC, A.SUB, A.SUPER, A.BOLD
BLACK, GREY = A.BLACK, A.GREY
XL = 196.0              # reactants right-justified here
AW = 44.0               # arrow length
XR = XL + 9 + AW + 6    # products start here
RIGHT = 504.0           # double column
FS, FN = 9.0, 8.0       # reaction text, notes


def parse(s, base=P):
    """mini-markup -> (text, face) runs"""
    out = []
    for tok in re.split(r"(_\{[^}]*\}|\^\{[^}]*\}|~[^~]+~)", s):
        if not tok:
            continue
        if tok.startswith("_{"):
            out.append((tok[2:-1], SUB))
        elif tok.startswith("^{"):
            out.append((tok[2:-1], SUP))
        elif tok.startswith("~"):
            out.append((tok[1:-1], I))
        else:
            out.append((tok, base))
    return out


def width(s, size):
    plain = re.sub(r"[_^]\{([^}]*)\}", r"\1", s).replace("~", "")
    return 0.50 * size * len(plain)


class Scheme:
    def __init__(self):
        self.p, self.y = Page(RIGHT, 800), 14.0

    def tile(self, title, ref, regime, notes, lines):
        p = self.p
        p.runs(4, self.y, parse(title, BOLD), just="Left", size=9.5)
        xref = 4 + 1.15 * width(title, 9.5) + 20
        if xref + width(ref + "   " + regime, FN) > RIGHT + 6:
            raise ValueError(f"header does not fit: {title!r}")
        p.runs(xref, self.y, parse(ref, P) + [("   " + regime, BOLD)], just="Left", size=FN, color=GREY)
        self.y += 18
        for left, right, rev, label, note in lines:
            p.runs(XL, self.y, parse(left), just="Right", size=FS)
            a0, a1 = XL + 9, XL + 9 + AW
            if rev:
                p.straight_arrow(a0, self.y - 5.0, a1, self.y - 5.0)
                p.straight_arrow(a1, self.y - 1.5, a0, self.y - 1.5)
            else:
                p.straight_arrow(a0, self.y - 3.3, a1, self.y - 3.3)
            if label:
                p.runs((a0 + a1) / 2, self.y - 7.5, parse(label), size=7.5, color=GREY)
            p.runs(XR, self.y, parse(right), just="Left", size=FS)
            if note:
                xn = XR + 1.12 * width(right, FS) + 10
                if xn + width(note, FN) > RIGHT + 6:
                    raise ValueError(f"note does not fit: {note!r} (needs {xn + width(note, FN):.0f} pt)")
                p.runs(xn, self.y, parse(note, I), just="Left", size=FN, color=GREY)
            self.y += 16
        if notes:
            p.runs(XR, self.y - 3, parse(notes, I), just="Left", size=FN, color=GREY)
            self.y += 13
        self.y += 9


s = Scheme()
s.tile("Hoveyda–Grubbs boomerang", "Bates et al. 2014; A = ~o~-isopropoxystyrene", "order not established", None, [
    ("Ru-1 ([Ru]=CHR) + A", "HII (chelate re-formed)", True, None, "reservoir"),
    ("Ru-1", "decomposed Ru", False, None, "pathway not assigned; TON not lowered by A"),
])
s.tile("Noyori ATH with KOH", "Hall et al. 2019; 1 = RuCl[(~R~,~R~)-TsDPEN](mesitylene)", "first order (model)",
       "rate-limiting step of 3 → 5: loss of mesitylene", [
    ("Ru amide 2 + OH^{−} or ~i~PrO^{−}", "base adduct 4", True, None, "reservoir; structure not established"),
    ("Ru hydride 3", "hydride-bridged Ru dimers 5  →  Ru nanoparticles", False, "~k~_{5}", None),
])
s.tile("Pd–GPhos C–N coupling", "Raguram et al. 2024, model M2; resting state III = GPhosPd(Ar)(OTMS)",
       "external clock", "branch point at Pd(0) I chosen by the authors; I–IV fit equally well", [
    ("4-bromothiazole 1a + NaOTMS", "1a-dec", False, None, "ring-opened; no Pd involved"),
    ("GPhosPd(0) I + 1a-dec", "Pd(1a-dec) + GPhos", False, None, "GPhos displaced"),
])
s.tile("CuH hydroboration", "Ryan et al. 2026; L* = (~R~)-DTBM-SEGPHOS", "second order + decaying reservoir", None, [
    ("L*CuH + HBpin", "L*Cu(μ-H)_{2}Bpin", True, None, "reservoir R"),
    ("2 L*CuH", "L*_{2}Cu_{2}H_{2}  →  L*_{2}Cu_{3}H_{3}, L*_{2}Cu_{4}H_{4} + L*", False, "~k~_{dim}", None),
    ("R", "CuH clusters + L* + HBpin", False, "~k~_{dR}", "dominates at low [L*CuH]"),
    ("L*Cu(cyclopentyl)", "CuH clusters + L* + cyclopentene", False, None, None),
])
s.tile("Ru–CAAC metathesis", "Nascimento & Fogg 2019; nG(C1)", "second order (from loading)",
       "no reservoir in the paper: the reservoir is a prediction of this work", [
    ("2 RuCl_{2}(CAAC)(=CH_{2})", "C_{2}H_{4} + decomposed Ru", False, None, "bimolecular coupling"),
    ("ruthenacyclobutane", "propene + decomposed Ru", False, None, "β-H elimination, 2 % for nG(C1)"),
])
s.tile("Fe-TAML / H_{2}O_{2}", "Ma et al. 2024; NT7", "mostly first order (published constants)", None, [
    ("RC + H_{2}O_{2}", "AC", True, None, "resting and active catalyst"),
    ("AC", "IC", False, "~k~_{i}", "also AC + H_{2}O_{2} → IC (~k~_{oi})"),
    ("2 AC", "2 IC", False, "~k~_{2i}", "≤ 30 % of the death at 10–100 nM"),
])
s.p.h = s.y
print(s.p.write(sys.argv[2]))
