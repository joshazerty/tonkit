#!/usr/bin/env python3
"""Phase 3 / step 1: literature constants and models, one JSON per case.

Every constant carries source file, locator and (where the source is text) a verbatim
quote. This script re-checks each quote against the text extract in
01_literature/notes/txt and reports the page. Ryan 2026 values are pulled from the
verified SI table JSON (not retyped) and re-checked against the docx CSVs.
Figure-read values are tagged source_type='figure' and are not machine-verified.
Convention: project notation.md consumption convention, d[X]/dt = -k_d2 [X]^2.
Run:  python3 -I 06_scripts/analysis/build_literature_cases.py
"""
import json, csv, sys, math, unicodedata, pathlib

ROOT = pathlib.Path(__file__).resolve().parents[2]
TXT = ROOT / '01_literature/notes/txt'
OUT = ROOT / '03_calculations/00_literature_data'
R2 = OUT / 'ryan2026'
RKCAL = 1.98720e-3   # kcal / mol / K
KB_H = 2.083661912e10  # kB/h in s^-1 K^-1

def norm(s):
    s = unicodedata.normalize('NFKC', s)
    for ch in '−–—':
        s = s.replace(ch, '-')
    return ' '.join(s.split())

_cache = {}
def txt_lines(fname):
    if fname not in _cache:
        raw = (TXT / fname).read_text(encoding='utf-8', errors='replace')
        pages, lines = 1, []
        for ln in raw.split('\n'):
            pages_here = pages
            if '\f' in ln:
                pages += ln.count('\f')
                ln = ln.replace('\f', '')
            lines.append((pages_here if '\f' not in ln else pages_here, norm(ln)))
        _cache[fname] = lines
    return _cache[fname]

def find_quote(fname, quote):
    q = norm(quote)
    for i, (pg, ln) in enumerate(txt_lines(fname)):
        if q in ln:
            return {'found': True, 'txt_line': i + 1, 'pdf_page_of_txt': pg}
    return {'found': False}

def E(id, sym, value, unit, desc, src, quote=None, cond='', unc=None, stype='text',
      note='', conv='', file=None, loc=''):
    return dict(id=id, symbol=sym, value=value, unit=unit, definition=desc, source=src,
                source_file=file, locator=loc, source_type=stype, quote=quote,
                conditions=cond, uncertainty=unc, note=note, convention_note=conv)

# ---------------------------------------------------------------- Ryan 2026 (from JSON)
R26 = json.load(open(R2 / 'ryan2026_si_tables.json'))
def _csv_text(tab):
    return norm(open(R2 / 'docx_tables' / f'table_S{tab}.csv', encoding='utf-8').read())
def UNIT(u):
    u = norm(u)
    return {'M-1s-1': 'M^-1 s^-1', 's-1': 's^-1', 'M': 'M', 'M-1': 'M^-1'}.get(u, u)

def r26(id, sym, tab, param, desc, col=0, sub=None, unit_override=None, note='', conv='', cond=''):
    t = R26[str(tab)]['params'][param]
    rec = t[sub] if sub else t[col]
    ent = E(id, sym, rec['value'], unit_override or UNIT(rec['unit']), desc,
            'Ryan 2026 SI', quote=rec['text'], cond=cond, stype='SI table',
            note=note, conv=conv, file='Ryan2026_DTBMSEGPHOSCuHMonomer_SI.docx',
            loc=f"Table S{tab}, row '{param}'" + (f", col {col}" if not sub else ''))
    ent['qualifier'] = rec.get('qualifier', '')
    ent['_csv_check'] = (tab, rec['text'])
    return ent

COPASI = ("COPASI mass action (event convention): for 2 LCuH -> L2Cu2H2 with v = kdim[LCuH]^2 the LCuH consumption "
          "is d[LCuH]/dt = -2 kdim [LCuH]^2, so k_d2(project) = 2 kdim. RESOLVED in P3 (2026-10-13, "
          "03_literature_cases/caseB_cuh/b1_factor2.py): the raw 230 K decay of Table S38 dataset 1 gives "
          "1/[LCuH] slope a = 0.2508 M^-1 s^-1 = 2 x 0.1254 with [LCuH]0 = 8.74e-3 M, i.e. Table S17 kdim = 0.125 "
          "is the event constant; the consumption reading misfits by 46x in RMSE.")

caseB = dict(
  case='B', title='CuH hydroboration, (DTBM-SEGPHOS)CuH, cyclopentene/HBpin',
  system='(DTBM-SEGPHOS)CuH + alkene + HBpin; LCuH monomer on-cycle; HBpin adduct LCu(H2Bpin) = reservoir',
  papers=['Ryan 2026 (+SI)', 'Ryan 2025 (+SI)'],
  classification=('Mixed order: first/second-order insertion vs second-order LCuH dimerisation (deactivation). '
                  'Reservoir = HBpin adduct on LCuH (pendant, K ~ 1.9e3 M^-1); drains and decomposes. '
                  'Best quantitative case: full fitted mechanism, raw time courses (S20-S38), SI tables S1-S19.'),
  entries=[
   r26('B01', 'k_ins(cyclopentene)', 1, 'LCuH + cyclopentene → LCu(cyclopentyl)', 'LCuH + cyclopentene -> LCu(cyclopentyl)', sub='k', cond='Table S1; barrier DG(298 K) = 17.1 (14.6 at 230 K)'),
   r26('B02', 'k_dim', 1, 'LCuH + LCuH → L2Cu2H2', 'LCuH dimerisation (deactivation entry step)', sub='k', cond='Table S1 header ties DG to 298 K; DG(230 K) = 14.3 in brackets', conv=COPASI),
   r26('B03', 'K_HBpin', 1, 'LCuH + HBpin ⇌ LCu(H2Bpin)', 'Association constant, LCuH + HBpin <=> adduct', sub='Keq',
       unit_override='M^-1', note='SI Table S1 prints the unit as "M"; association requires M^-1. Confirmed by Table S18 k1/k-1 = 1.89e9/1.00e6 = 1.89e3 M^-1 and DG(298 K) = -4.5 kcal/mol (-RT ln K = -4.48).'),
   r26('B04', 'k_ins', 7, 'kins', 'Insertion LCuH + cyclopentene, full-model fit', cond='Table S7 (Fig. S62 fit)'),
   r26('B05', 'k_BHE', 7, 'kBHE', 'beta-H elimination from LCu(cyclopentyl) (reverse of insertion)', cond='Table S7'),
   r26('B06', 'k_tm', 7, 'ktm', 'Transmetalation LCu(cyclopentyl) + HBpin -> LCuH + product', cond='Table S7'),
   r26('B07', 'k_1', 7, 'k1', 'HBpin binding to LCuH (adduct formation)', cond='Table S7'),
   r26('B08', 'k_-1', 7, 'k–1', 'Adduct dissociation', cond='Table S7'),
   r26('B09', 'k_dim', 7, 'kdim', 'LCuH dimerisation, full-model fit', cond='Table S7', conv=COPASI),
   r26('B10', 'k_diss1', 7, 'kdiss1', 'LCu(H2Bpin) -> CuH clusters + L + HBpin (decay of the reservoir itself; SI Fig. S62A)', cond='Table S7'),
   r26('B11', 'k_diss2', 7, 'kdiss2', 'LCu(cyclopentyl) -> CuH clusters + L + cyclopentene (SI Fig. S62A); in the trans-3-hexene model of Fig. S68 kdiss2 acts on LCuH instead', cond='Table S7'),
   r26('B12', 'k_1', 18, 'k1', 'HBpin binding, kinetic simulations of main-text Fig. 9B (Table S18 caption says Fig. 11B: the S18/S19 captions are swapped)', cond='Table S18: simulation parameters, not a fit'),
   r26('B13', 'k_-1', 18, 'k–1', 'Adduct dissociation, Fig. 9B simulations (caption says 11B)', cond='Table S18'),
   r26('B14', 'k_dim', 18, 'kdim', 'LCuH dimerisation, Fig. 9B simulations (caption says 11B)', cond='Table S18', conv=COPASI),
   r26('B15', 'k_diss1', 18, 'kdiss1', 'Fig. 9B simulations (caption says 11B)', cond='Table S18'),
   r26('B16', 'k_dim(low T)', 17, 'kdim', 'LCuH second-order depletion, NMR at -43 C (230 K)', cond='Table S17; main text says kdim = 0.13 M^-1 s^-1, DG(230 K) = 14.3 kcal/mol', conv=COPASI),
   E('B17', 'k_dim(230 K, main text)', 0.13, 'M^-1 s^-1', 'LCuH dimerisation at -43 C', 'Ryan 2026 main text',
     quote='constant kdim = 0.13 M-1 s-1 (DG‡ dim (230 K) = 14.3 kcal mol-1 )'.replace('DG', 'ΔG'),
     cond='-43 C, no HBpin', file='Ryan2026_DTBMSEGPHOSCuHMonomer.txt', conv=COPASI, loc='Section 2.2'),
   E('B18', 'k_dim(298 K) (IPr*CPh3)CuH, Ryan 2025', 2.3e-3, 'M^-1 s^-1', 'LCuH dimerisation, (IPr*CPh3)CuH (NHC; HBpin adduct not favoured), the no-reservoir contrast. Was mislabelled SEGPHOS before P3.', 'Ryan 2025 main text',
     quote='order rate constant of kdim = 2.3 × 10−3 M−1s−1 (std dev. =', unc='std dev 1.7e-4 M^-1 s^-1; DG(298 K) = 21.0 kcal/mol',
     cond='298 K', file='Ryan2025_CuHAggregation.txt', conv='Same COPASI-vs-slope caveat as B02.'),
   E('B19', 'k_ins range, Ryan 2025 fits (min)', 1.83e-2, 'M^-1 s^-1', 'kins over the dataset fits in SI (min of 7 listed)', 'Ryan 2025 SI', quote='kins 1.83 × 10–2 M–1s–1', stype='SI table', file='Ryan2025_CuHAggregation_SI.txt', note='Catalyst/substrate of each table not individually checked.'),
   E('B20', 'k_ins range, Ryan 2025 fits (max)', 2.19e-2, 'M^-1 s^-1', 'max of the same series', 'Ryan 2025 SI', quote='kins 2.19 × 10–2 M–1s–1', stype='SI table', file='Ryan2025_CuHAggregation_SI.txt'),
  ],
  derived=[], flags=[
   'Raw time courses are in 00_literature_data/ryan2026/docx_tables (S20-S38), authoritative; text-parse copies in raw_timecourses/ are partly misaligned (S24, S29, S33, S38).',
   'COPASI factor-of-2: resolved in P3, event convention, k_d2(project) = 2 kdim (see B02).',
   'P3: Table S13 (trans-3-hexene, racemic/enantiopure, Fig. S68) as printed does not reproduce Fig. S68 even with the Fig. S68 network (kdiss2 on LCuH; R2 0.79-0.89); a refit reproduces it (R2 >= 0.9995) with constants 0.45-1.5x the printed ones (03_literature_cases/caseB_cuh/b3_global_fit.py). Audit: with kdiss2 on the alkyl (as in Figs. S62-S67) the printed constants come close (R2 0.97-0.99, HBpin conversion 0.99/0.86 vs reported 97/87 %), so the Fig. S68 drawing or the COPASI file may differ from the table; the homochiral/heterochiral kdim ratio survives the refit (0.77 vs printed 0.75).',
   'P3: captions of SI Tables S18 and S19 are swapped (S18 = Fig. 9B deactivation map; S19 = Fig. 11B conversion vs dG_ins).',
   'P3: Ryan 2025 is (IPr*CPh3)CuH and the (NHC)CuH series (not SEGPHOS); most NHC congeners have a reversible dimer-monomer equilibrium (a dimeric reservoir), so they are not a no-reservoir contrast without remodelling.',
   'Temperature of the Table S7 fits is not recorded here; kdim = 17.5 matches the 298 K value in Table S1.',
   'Several fitted kdiss values differ by 10x between datasets; one fit has 8.8e-4 s^-1 (see S8-S11, S13).',
  ])

# derived checks for B
def eyring_dG(k, T): return RKCAL * T * math.log(KB_H * T / k)
S7 = {e['symbol'] + '_' + e['id']: e for e in caseB['entries']}
k1 = R26['7']['params']['k1'][0]['value']; km1 = R26['7']['params']['k–1'][0]['value']
hb0 = R26['7']['params']['[HBpin]0'][0]['value']
Kfit = k1 / km1
caseB['derived'] = [
  dict(id='Bd1', symbol='K_HBpin(S7 fit)', value=Kfit, unit='M^-1', formula='k1/k-1, Table S7', note='cf. DFT-derived 1.89e3 (Table S1)'),
  dict(id='Bd2', symbol='K_R(t=0), S7', value=Kfit * hb0, unit='dimensionless', formula='K_HBpin x [HBpin]0 = %.3g x %.3g' % (Kfit, hb0), note='Initial pool-to-active ratio; HBpin is consumed so K_R falls during the run. Depth = 1 + K_R.'),
  dict(id='Bd3', symbol='DG(298 K) from K=1.89e3', value=-RKCAL * 298.15 * math.log(1890.0), unit='kcal/mol', formula='-RT ln K', note='SI: -4.5'),
  dict(id='Bd4', symbol='DG_dim(298 K) from k=17.4', value=eyring_dG(17.4, 298.15), unit='kcal/mol', formula='Eyring', note='SI: 15.8'),
  dict(id='Bd5', symbol='DG_dim(230 K) from k=0.13', value=eyring_dG(0.13, 230.0), unit='kcal/mol', formula='Eyring', note='SI/main: 14.3'),
  dict(id='Bd6', symbol='DG_dim(298 K) from k=2.3e-3 (Ryan 2025)', value=eyring_dG(2.3e-3, 298.15), unit='kcal/mol', formula='Eyring', note='paper: 21.0'),
]

# ---------------------------------------------------------------- other cases
MA = 'Ma2024_TAMLTracePharmaceuticals.txt'
SO = 'Somasundar2018_TAMLSubstrateInhibition.txt'
caseA = dict(
  case='A', title='Fe-TAML / H2O2 (NewTAML NT7, ultradilute)',
  system='Fe-TAML activator; adduct reservoir (substrate/TAML) on resting catalyst; AC deactivated by first-order, second-order and H2O2-oxidative paths',
  papers=['Ma 2024 (+SI)', 'Somasundar 2018 (+SI)', 'Chakraborty 2026 (read, no constants taken)'],
  classification=('Mixed first/second order deactivation from the active catalyst (AC): -d[AC]/dt = ki[AC] + k2i[AC]^2 + koi[H2O2][AC]. '
                  'Reservoir (substrate-TAML adduct) sits on the resting catalyst (RC), deactivation on AC.'),
  entries=[
   E('A01', 'k_i', 2.7e-4, 's^-1', 'first-order inactivation of AC', 'Ma 2024', quote='× 10−4 s−1, 4.1 × 103 M−1 s−1, and 0.73 M−1 s−1, respectively', file=MA, cond='NT7/H2O2, ultradilute pharmaceutical oxidation (Section 3.1)', conv='Rate law, eq 5: ki[AC] + k2i[AC]^2 + koi[H2O2][AC] = loss of AC: k2i = k_d2 on the consumption convention (no factor 2), assuming that rate is -d[AC]/dt.'),
   E('A02', 'k_2i', 4.1e3, 'M^-1 s^-1', 'second-order inactivation of AC (bimolecular AC + AC)', 'Ma 2024', quote='× 10−4 s−1, 4.1 × 103 M−1 s−1, and 0.73 M−1 s−1, respectively', file=MA, cond='as A01'),
   E('A03', 'k_oi', 0.73, 'M^-1 s^-1', 'oxidative inactivation AC + H2O2 -> IC', 'Ma 2024', quote='× 10−4 s−1, 4.1 × 103 M−1 s−1, and 0.73 M−1 s−1, respectively', file=MA, cond='as A01'),
   E('A04', 'bimolecular share', 0.164, 'fraction', 'quoted contribution of k2i pathway to catalyst deactivation', 'Ma 2024', quote='that the k2i pathway contributes 16.4% to the catalyst', file=MA, cond='[NT7] = 100 nM; H2O2 concentration of that condition not recovered (see flags)'),
   E('A05', 'K (substrate-TAML)', '0.6-6.0e5', 'M^-1', 'substrate-TAML adduct equilibrium constants, propranolol on TAMLs 1a-2b', 'Somasundar 2018', quote='Table 1 (see Table S2, SI) to lie in the range of (0.6-6.0) ×', file=SO, note='Extract prints unit as "M"; dG = -(6.5-7.9) kcal/mol requires M^-1.', cond='25 C, pH 7/9 phosphate'),
   E('A06', 'k_I(1a, pH 7)', 2.0, 'M^-1 s^-1', 'rate constant of FeIII -> AC oxidation by H2O2, propranolol runs', 'Somasundar 2018', quote='1a 7.0 2.0 ± 0.1 0.7 ± 0.2', unc='±0.1', stype='table', file=SO, loc='Table 1', cond='25 C, pH 7'),
   E('A07', 'k_II(1a, pH 7)', 70, 'M^-1 s^-1', 'AC + propranolol (table lists 10^-2 x kII = 0.7 ± 0.2)', 'Somasundar 2018', quote='1a 7.0 2.0 ± 0.1 0.7 ± 0.2', unc='±20', stype='table', file=SO, loc='Table 1', cond='25 C, pH 7'),
   E('A08', 'k_I(1b, pH 7)', 5.0, 'M^-1 s^-1', 'as A06', 'Somasundar 2018', quote='1b 7.0 5.0 ± 0.2 1.4 ± 0.2', unc='±0.2', stype='table', file=SO, loc='Table 1', cond='25 C, pH 7'),
   E('A09', 'k_II(1b, pH 7)', 140, 'M^-1 s^-1', 'as A07', 'Somasundar 2018', quote='1b 7.0 5.0 ± 0.2 1.4 ± 0.2', unc='±20', stype='table', file=SO, loc='Table 1', cond='25 C, pH 7'),
   E('A10', 'k_I(1c, pH 7)', 90, 'M^-1 s^-1', 'as A06', 'Somasundar 2018', quote='1c 7.0 90 ± 10 146 ± 2', unc='±10', stype='table', file=SO, loc='Table 1', cond='25 C, pH 7'),
   E('A11', 'k_II(1c, pH 7)', 14600, 'M^-1 s^-1', 'as A07', 'Somasundar 2018', quote='1c 7.0 90 ± 10 146 ± 2', unc='±200', stype='table', file=SO, loc='Table 1', cond='25 C, pH 7'),
   E('A12', 'k_I(2b, pH 7)', 200, 'M^-1 s^-1', 'as A06', 'Somasundar 2018', quote='2b 7.0 200 ± 10 53 ± 24', unc='±10', stype='table', file=SO, loc='Table 1', cond='25 C, pH 7'),
   E('A13', 'k_II(2b, pH 7)', 5300, 'M^-1 s^-1', 'as A07', 'Somasundar 2018', quote='2b 7.0 200 ± 10 53 ± 24', unc='±2400', stype='table', file=SO, loc='Table 1', cond='25 C, pH 7'),
  ],
  derived=[], flags=[
   'SYSTEM MISMATCH: K and kI/kII are for propranolol on TAMLs 1a-2b (Somasundar); ki/k2i/koi are for NT7 (Ma). No source gives all constants for one system. NT7 kI and kII are not in Ma 2024.',
   'K[S] inhibition is negligible at ultradilute substrate, so the reservoir is shallow in the Ma regime; Case A cannot test reservoir depth quantitatively.',
   'P3: the 16.4 % bimolecular share at 100 nM is reproduced as the integrated fraction of NT7 dying by the k2i path during a full decay at 1 mM H2O2 (Fig. 6a/b conditions): 16.2 % from the rounded constants (Ad3). The instantaneous ratio needs 2.5 mM H2O2 (Ad1). Not decidable from the text which one the authors used.',
   'P3: the Fig. 6a TON pair (1245 at 10 nM, 195 at 100 nM) is explained by substrate capping alone (catalyst-limited ratio 0.86 vs reported 0.16); a reservoir could raise TON by at most 1.02x (10 nM) / 1.19x (100 nM). Case A stays qualitative.',
  ])
def share(AC, H2O2, ki=2.7e-4, k2i=4.1e3, koi=0.73):
    a = ki; b = k2i * AC; c = koi * H2O2
    return b / (a + b + c)
H_needed = ((4.1e3 * 1e-7) / 0.164 - 2.7e-4 - 4.1e3 * 1e-7) / 0.73
caseA['derived'] = [
  dict(id='Ad1', symbol='H2O2 needed for 16.4 % share at [AC]=100 nM', value=H_needed, unit='M', formula='solve k2i[AC]/(ki + k2i[AC] + koi[H2O2]) = 0.164', note='Assumes [AC] = 100 nM (total NT7); AC fraction <1 would raise it further.'),
  dict(id='Ad2', symbol='share at [H2O2]=3.5 mM, [AC]=100 nM', value=share(1e-7, 3.5e-3), unit='fraction', formula='same expression', note='3.5 mM = the Fig. 6c condition (caption checked in P3).'),
  dict(id='Ad3', symbol='integrated k2i fraction, 100 nM, 1 mM H2O2', value=1 - math.log1p(4.1e3 * 1e-7 / (2.7e-4 + 0.73e-3)) / (4.1e3 * 1e-7 / (2.7e-4 + 0.73e-3)), unit='fraction', formula='1 - ln(1+rho)/rho, rho = k2i c0/(ki + koi[H2O2])', note='P3: matches the quoted 16.4 % (rounded constants).'),
]

HALL = 'Hall2019_ATHDeactivationFlowNMR_SI.txt'
def hall(id, sym, v, u, d, q): return E(id, sym, v, u, d, 'Hall 2019 SI', quote=q, file=HALL, stype='SI table', cond='Kinetic-model parameter list (COPASI/LSODA), 10000 s', note='Chosen to fit; "do not necessarily represent intrinsic reaction rates".', loc='SI p. 15, Kinetic parameters')
caseC = dict(
  case='C', title='Noyori-type ATH, flow NMR (Hall 2019)',
  system='Ru precatalyst 1 + KOH -> 2; 2 <=> 3 (isopropanol/acetone); 3 + PhCOMe <=> 2 + PhCH(OH)Me; 2 + KOH <=> 4 (off-cycle KOH adduct); 3 -> 5 (first-order decomposition)',
  papers=['Hall 2019 (+SI)'],
  classification='First-order deactivation (k5) with a KOH adduct pool (k4/k-4): a pure no-go case. Reaction is reversible and conversion-limited (cap 200).',
  entries=[
   hall('C01', 'k1', 1000, 'M^-1 s^-1', '1 + KOH -> 2 (irreversible activation); SI unit mL/(mmol s) = L/(mol s)', 'k1 1000 mL/(mmol*s)'),
   hall('C02', 'k2', 1, 'M^-1 s^-1', '2 + iPrOH -> 3 + acetone', 'k2 1 mL/(mmol*s)'),
   hall('C03', 'k-2', 0.032, 'M^-1 s^-1', 'reverse of step 2', 'k-2 0.032 mL/(mmol*s)'),
   hall('C04', 'k3', 1, 'M^-1 s^-1', '3 + acetophenone -> 2 + alcohol', 'k3 1 mL/(mmol*s)'),
   hall('C05', 'k-3', 0.168, 'M^-1 s^-1', 'reverse of step 3', 'k-3 0.168 mL/(mmol*s)'),
   hall('C06', 'k4', 1, 'M^-1 s^-1', '2 + KOH -> 4 (reservoir formation)', 'k4 1 mL/(mmol*s)'),
   hall('C07', 'k-4', 0.1, 's^-1', 'reservoir 4 -> 2 + KOH', 'k-4 0.1 1/s'),
   hall('C08', 'k5', 1e-4, 's^-1', '3 -> 5 (first-order deactivation)', 'k5 0.0001 1/s'),
   E('C09', '[acetophenone]0', 0.4, 'M', 'substrate', 'Hall 2019 SI', quote='Acetophenone 0.4', file=HALL, stype='SI table', note='unit mmol/mL = M'),
   E('C10', '[KOH]0', 0.02, 'M', 'base', 'Hall 2019 SI', quote='KOH 0.02', file=HALL, stype='SI table'),
  ],
  derived=[
   dict(id='Cd1', symbol='K_R = (k4/k-4)[KOH]0', value=(1.0 / 0.1) * 0.02, unit='dimensionless', formula='10 M^-1 x 0.02 M', note='Shallow reservoir, depth 1.2.'),
   dict(id='Cd2', symbol='S0/c0', value=0.4 / 0.002, unit='dimensionless', formula='0.4 M / 2 mM (catalyst 1: 0.002 mmol/mL, from the same SI table)', note='Conversion cap 200; reaction reversible so equilibrium conversion also limits TON.'),
  ],
  flags=['Constants are qualitative fit values, not intrinsic (SI says so). Use only for the order-rule demonstration.',
         'P3: k2 and k-2 are swapped in the SI list. As printed, the model gives 99.98 % equilibrium conversion and [2] ~ 0; with k2 = 0.032, k-2 = 1 it reproduces the authors\' Figs. 8b/11a speciation and the 86-87 % equilibrium conversion to reading precision (03_literature_cases/caseC_ath/c1_reproduce.py).',
         'P3: against 26 hand-read points of Figs. 9-10 the published constants are qualitative (RMSE 13.8 % conversion); a refit of K4, the KOH order n (0.59), k5, k3, k-3 gives 2.2 % / 0.03 mM on those points.',
         'P3 audit: on 703 colour-digitised points (caseC_ath/c3-c5) every refit is semi-quantitative (RMSE 2.5 % / 0.11 mM, systematic residuals); k5 is not identified (9e-6 to 1e-4 s^-1 across fits). The base effect is close to a pure clock change but the effective clock factor drifts 10-35 % within runs at 5-40 equiv, and the data allow 0-74 % TON loss at 40 equiv: the runs (2 h, equilibrium-capped) do not test TON invariance.'])

caseD = dict(
  case='D', title='Hoveyda-Grubbs boomerang (Bates 2014)',
  system='Ru alkylidene; styrenyl-ether reservoir by catalyst release-recapture',
  papers=['Bates 2014'],
  classification='No-go demonstration (first-order). Experimental; no kinetic constants extracted, none to fit.',
  entries=[
   E('D01', 'TON vs added styrenyl ether', 'unchanged', 'qualitative', 'TON (CM of anethole + methyl acrylate) unaffected by added reservoir ligand A; turnover frequency reduced', 'Bates 2014',
     quote='turnover number (TON) was unaffected by added A', file='Bates2014_BoomerangMechanism.txt', stype='text'),
   E('D02', 'TON(HII), anethole + methyl acrylate CM', 1500, 'turnovers', 'HII reference TON', 'Bates 2014', quote='(TON) of 1500 was obtained for HII', file='Bates2014_BoomerangMechanism.txt', stype='text', note='Loading not captured here; check against the 50% cap before use.'),
  ],
  derived=[], flags=['Decomposition is substrate-specific in this system (caveat noted in the prior-work scan). No fit.',
                     'P3 audit: Fig. 1b (0.05 mol % HII, 70 C), pixel-read: without A conversion stops at 77 % (catalyst-limited, TON 1540); with 1 equiv A 74 % at 4 h and still rising 2 %/h (TON ratio >= 0.96) while the clock runs ~3x slower. Direct experimental support for the no-go (03_literature_cases/caseD_boomerang/d1_bates_fig1b.py). D02 (TON 1500) is this run.'])

RE_SI = 'Reichert2024_PdAminationOffCycle_SI.txt'
def rei(id, sym, v, rng, q):
    return E(id, sym, v, 'not stated', ROLE[id], 'Reichert 2024 SI',
             quote=q, unc='16th-83rd percentile ' + rng, stype='SI table', file=RE_SI, loc='Modeled rate constants for all mechanisms tested (SI p. S38-S39)',
             note='Units not stated in the table; SI methods bound rate parameters to 1e-6-1e4 "M/s".')
ROLE = {'E01': 'M2 k1: I + 1a -> II (oxidative addition)', 'E02': 'M2 k2: II + NaOTMS -> III + NaBr',
        'E03': 'M2 k3: III + 2a -> IV + TMSOH', 'E04': 'M2 k4: IV -> I + 3a (reductive elimination)',
        'E05': 'M2 kb: 1a + NaOTMS -> 1a-dec (Pd-independent)', 'E06': 'M2 kd2: I + 1a-dec -> deactivated Pd (first order in Pd)'}
caseE = dict(
  case='E', title='Pd-GPhos amination (Reichert 2024), time-dependent branching',
  system='Pd/GPhos; deactivation by ligand displacement of complex I by the aryl bromide decomposition product 1a-dec (model M2)',
  papers=['Reichert 2024 (+SI)'],
  classification='Time-dependent branching (T2): the deactivating species (1a-dec) is generated from substrate during the run, so a reservoir should HURT. Tests T2, not the order rule.',
  entries=[
   rei('E01', 'M2 k1', 100.0, '1.3-6.4e3', 'M2 k1 1.00E+02 (1.3E+00;6.4E+03) k2 1.30E+00 (3.4E-01;1.6E+00)'),
   rei('E02', 'M2 k2', 1.30, '0.34-1.6', 'M2 k1 1.00E+02 (1.3E+00;6.4E+03) k2 1.30E+00 (3.4E-01;1.6E+00)'),
   rei('E03', 'M2 k3', 0.200, '0.17-0.22', 'k3 2.00E-01 (1.7E-01;2.2E-01) k4 5.70E+01 (8.5E-02;9.8E+07)'),
   rei('E04', 'M2 k4', 57.0, '0.085-9.8e7', 'k3 2.00E-01 (1.7E-01;2.2E-01) k4 5.70E+01 (8.5E-02;9.8E+07)'),
   rei('E05', 'M2 kb', 5.7e-6, '4.5e-6-9.5e-6', 'kb 5.70E-06 (4.5E-06;9.5E-06) kd2 2.10E+03 (5.6E+01;8.3E+04)'),
   rei('E06', 'M2 kd2', 2100.0, '56-8.3e4', 'kb 5.70E-06 (4.5E-06;9.5E-06) kd2 2.10E+03 (5.6E+01;8.3E+04)'),
   E('E07', 'M2 identity', 'ligand displacement', 'qualitative', 'M2 = catalyst deactivation by ligand displacement of complex I by 1a-dec', 'Reichert 2024', quote='Ligand displacement by 1a-dec (M2) is the most likely catalyst', file='Reichert2024_PdAminationOffCycle.txt'),
  ],
  derived=[], flags=[
   'Only k3 and kb are tightly constrained; k1, k4 and kd2 span 3-9 orders of magnitude.',
   'P3: steps transcribed from SI Fig. S35 (E01-E06; checked against the scheme in the audit). Units not printed; per second gives an initial rate 1.8x the measured one (Fig. 2B) and a stall at half loading, per minute is 30x too slow. Audit against Fig. 2A (digitised): the printed M2 (and M9) constants run 1.5-2x fast and stall at 56 % instead of 37 % at 0.45 mol % (RMSE 0.06-0.07 M): qualitative only. M9 (best overall in the paper) adds a reversible off-cycle complex V (K_A = 0.14).',
   'P3: 1a-dec is made by the base independently of Pd, so the Pd hazard grows with real time (external clock, T2): a reservoir lowers TON as D^-1/2 at trace Pd, faster at 3.2 mM Pd where dying Pd titrates the 1a-dec.',
  ])

BA = 'Bailey2018_BimolecularCouplingMetathesis.txt'
N19 = 'Nascimento2019_CAACProductivity.txt'
N21 = 'Nascimento2021_BimolecularCouplingCAAC.txt'
MK = 'Makol2026_BimolecularDecompositionRu.txt'
def fig(id, sym, v, unit, desc, src, cond, note='', unc=None):
    return E(id, sym, v, unit, desc, src, stype='figure', cond=cond, note=note, unc=unc)
caseF = dict(
  case='F', title='Ru metathesis, methylidene bimolecular coupling (Fogg/Plenio)',
  system='Ru methylidene RuCl2(L)(=CH2): second-order coupling; ligand (py, dianiline) adducts = reservoirs (transiently stabilised)',
  papers=['Bailey 2018', 'Nascimento 2019', 'Nascimento 2021', 'Makol & Plenio 2026'],
  classification=('Second-order deactivation with ligand-adduct reservoirs; loading-dependent TON (nG(C1): 27,800 at 1 ppm to 6,500 at 50 ppm). '
                  'Bailey: coupling second-order at 20 mM, but first order at 1 mM (adduct loses ligand first), a change of mechanism with [Ru]. '
                  'Makol & Plenio vary local [Ru] (mono vs binuclear), not a reservoir: a proxy for the bimolecular-order rule only.'),
  entries=[
   E('F01', 'k_obs(Ru-6, 20 mM)', 0.12, 'M^-1 s^-1', 'second-order decomposition of dianiline adduct Ru-6', 'Bailey 2018', quote='concentration (kobs = 0.12 ± 0.02 M−1 s−1, based on two trials).', unc='±0.02 (two trials)', file=BA, cond='CD2Cl2, ca. 20 mM; temperature not located in the excerpt read (SI/Exp.)', conv='Linear in [Ru-6]^-1: slope of 1/[Ru] vs t = k_d2 on the consumption convention (assumed from "linear dependence on [Ru-6]-1"; confirm in Fig. S9).'),
   E('F02', 'k_obs(Ru-6, 1 mM)', 1.9e-4, 's^-1', 'first-order decomposition at low [Ru]', 'Bailey 2018', quote='(kobs = (1.9 ± 0.3) × 10−4 s−1, based on two', unc='±0.3e-4 (two trials)', file=BA, cond='CD2Cl2, 1 mM, +10 C'),
   E('F03', 'dianiline inhibition at 1 mM', '5% -> 21% Ru-6 remaining', 'fraction after 1 h', 'control vs 4 equiv o-dianiline', 'Bailey 2018', quote='With 4 equiv of o-dianiline: 21% Ru-6', file=BA, cond='RT, 1 mM'),
   fig('F04', 'k_obs 1-H2IMes', 0.118, 'M^-1 s^-1', 'bimolecular decomposition at -10 C, CDCl3 (Fig. 1 table)', 'Nascimento 2021', '-10 C, CDCl3, average of two trials; read from 300 dpi render'),
   fig('F05', 'k_obs 1-C1Ph(I2)', 0.498, 'M^-1 s^-1', 'iodide analogue', 'Nascimento 2021', '-10 C', note='Footnote b: 0.444 M^-1 s^-1 in C7D8 (text quote F10).'),
   fig('F06', 'k_obs 1-C1Ph', 18.7, 'M^-1 s^-1', 'CAAC C1Ph', 'Nascimento 2021', '-10 C, CDCl3'),
   fig('F07', 'k_obs 1-C3Ph', 32.5, 'M^-1 s^-1', 'CAAC C3Ph', 'Nascimento 2021', '-10 C, CDCl3'),
   fig('F08', 'k_obs 1-C1Me', 140.0, 'M^-1 s^-1', 'CAAC C1Me', 'Nascimento 2021', '-10 C, CDCl3'),
   fig('F09', 'k_obs 1-C2Me', '>140', 'M^-1 s^-1', 'lower limit set by 1-C1Me; too fast to isolate', 'Nascimento 2021', '-10 C'),
   E('F10', 'k_obs 1-C1Ph(I2) in C7D8', 0.444, 'M^-1 s^-1', 'solvent check', 'Nascimento 2021', quote='similar rate (0.444 M−1 s−1) was observed in C7D8', file=N21),
   E('F11', 'TON nG, 1 ppm', 19300, 'turnovers', 'styrene self-metathesis, 50 C', 'Nascimento 2019', quote='(from 19 300 to 19 600)', file=N19, cond='styrene 0.2 M, C6H6, 50 C, 24 h; 1 ppm = 0.2 uM Ru (SI Table S1)'),
   E('F12', 'TON nG, 50 ppm', 19600, 'turnovers', 'same', 'Nascimento 2019', quote='(from 19 300 to 19 600)', file=N19, cond='50 ppm', note='Equals 98% of S0/c0 = 20,000 if ppm is mol/mol of styrene: conversion-capped, the "slight increase" is uninformative.'),
   E('F13', 'TON nG(C1), 1 ppm', 27800, 'turnovers', 'same', 'Nascimento 2019', quote='decline 4-fold (from 27 800 at 1', file=N19, cond='1 ppm'),
   E('F14', 'TON nG(C1), 50 ppm', 6500, 'turnovers', 'same', 'Nascimento 2019', quote='ppm to 6 500 at 50 ppm)', file=N19, cond='50 ppm'),
   E('F15', 'TON(15M)', 54, 'turnovers', 'ethenolysis of methyl oleate, mononuclear NHC-Ru', 'Makol 2026', quote='TON = 54, while its binuclear analogue 15B showed a complete', file=MK, cond='0.4 mol %, 40 C, cRu 0.4 mM, c(methyl oleate) 0.1 M; 28% conversion', note='Nominal loading x conversion gives 70, not 54.'),
   fig('F16', 'TON(15B)', '<1', 'turnovers', 'binuclear analogue', 'Makol 2026', 'as F15, Fig. 2a'),
   fig('F17', 'TON(18M)', 70, 'turnovers', 'backbone-linked NHC mono', 'Makol 2026', '0.6 mol %, 40 C, cRu 0.4 mM, c 0.067 M, Fig. 2b; conv. ca. 42%'),
   fig('F18', 'TON(18B)', 7, 'turnovers', 'binuclear', 'Makol 2026', 'as F17'),
   fig('F19', 'TON(7M)', 237, 'turnovers', 'Et-CAAC mono', 'Makol 2026', '0.4 mol %, 50 C, cRu 0.4 mM, c 0.1 M, Fig. 2c; conv. ca. 90%', note='95% of cap: conversion-capped, not usable as TON infinity.'),
   fig('F20', 'TON(7Bc)', 122, 'turnovers', 'binuclear C12 linker, cRu 31 mM', 'Makol 2026', 'as F19; conv. ca. 42%'),
   fig('F21', 'TON(7Bb)', 85, 'turnovers', 'binuclear C10 linker, cRu 40 mM', 'Makol 2026', 'as F19; conv. ca. 33%'),
   fig('F22', 'TON(7Ba)', 50, 'turnovers', 'binuclear C8 linker, cRu 53 mM', 'Makol 2026', 'as F19; conv. ca. 18%'),
   fig('F23', 'TON(8M)', 97, 'turnovers', 'iPr-CAAC mono', 'Makol 2026', '0.6 mol %, 50 C, cRu 0.4 mM, c 0.067 M, Fig. 2d; conv. ca. 67%', note='58% of cap: above the 50% rule.'),
   fig('F24', 'TON(8B)', 41, 'turnovers', 'binuclear', 'Makol 2026', 'as F23; conv. ca. 22%'),
   fig('F25', 'initiation k, 7M / 7Ba / 7Bb / 7Bc', '26.4 / 26.6 / 26.4 / 27.2 (x1e-4)', 'L mol^-1 s^-1', 'precatalyst initiation with BuVE, 50 C', 'Makol 2026', 'Fig. 1a, cRu 0.06 mM, toluene'),
   fig('F26', 'initiation k, 8M / 8B', '0.36 / 0.30 (x1e-4)', 'L mol^-1 s^-1', 'iPr-CAAC', 'Makol 2026', 'Fig. 1b, 50 C'),
   fig('F27', 'initiation k, 15M / 15B / 18M / 18B', '471.6 / 470.7 / 734.4 / 714.9 (x1e-4)', 'L mol^-1 s^-1', 'NHC pairs', 'Makol 2026', 'Fig. 1c,d, 30 C'),
  ],
  derived=[], flags=[
   'P3: Nascimento 2019 SI (S1.2, Table S1) read 2026-10-13: styrene 200 mM in C6H6, 50 C, 24 h, GC-FID; ppm = mol Ru per mol styrene (0.005 mol % = 50 ppm). TON is per styrene converted (inferred: nG 19 600 at 50 ppm is 98 % of the 20 000 cap; a per-stilbene TON would exceed its cap). nG at 50 ppm is capped; nG(C1) is usable at both loadings (2.8 % and 32.5 % of cap). Cap-corrected slope -0.33.',
   'Makol & Plenio never add a reservoir: mono vs binuclear changes local [Ru], so it tests second-order sensitivity only.',
   'Makol TONs: several do not equal nominal loading x plotted conversion (15M 54 vs 70; 8M 97 vs ca. 112; 7Bc 122 vs ca. 105). Conversions are read off plots.',
   'Bailey: temperature of the 20 mM run not located; 1 mM run is at +10 C.',
  ])
# derived for F
mk_load = {'15M': (0.4, 54, 0.28), '18M': (0.6, 70, 0.42), '7M': (0.4, 237, 0.90), '7Bc': (0.4, 122, 0.42),
           '7Bb': (0.4, 85, 0.33), '7Ba': (0.4, 50, 0.18), '8M': (0.6, 97, 0.67), '8B': (0.6, 41, 0.22), '18B': (0.6, 7, 0.04)}
for k, (mol, ton, conv) in mk_load.items():
    cap = 100.0 / mol
    caseF['derived'].append(dict(id='Fd_' + k, symbol=f'Makol {k}: TON/cap', value=ton / cap, unit='fraction of S0/c0',
        formula=f'TON {ton} / (100/{mol} mol %) = {ton}/{cap:.0f}', note=f'conv x cap = {conv*cap:.0f} (conv read off plot); usable only if < 0.5'))
caseF['derived'] += [
  dict(id='Fd_n19a', symbol='nG 1 ppm TON/cap', value=19300 / 1e6, unit='fraction', formula='19300/1e6', note='usable'),
  dict(id='Fd_n19b', symbol='nG 50 ppm TON/cap', value=19600 / 2e4, unit='fraction', formula='19600/2e4', note='capped (>0.5)'),
  dict(id='Fd_n19c', symbol='nG(C1) 1 ppm TON/cap', value=27800 / 1e6, unit='fraction', formula='27800/1e6', note='usable'),
  dict(id='Fd_n19d', symbol='nG(C1) 50 ppm TON/cap', value=6500 / 2e4, unit='fraction', formula='6500/2e4', note='0.33, usable'),
  dict(id='Fd_n19e', symbol='loading slope nG(C1)', value=math.log(6500 / 27800) / math.log(50), unit='d ln TON / d ln loading', formula='ln(6500/27800)/ln 50', note='cf. order rule slope -(n_d - n_p) = -1 for pure 2nd-order deactivation, first-order propagation'),
  dict(id='Fd_n21', symbol='krel check 18.7/0.118', value=18.7 / 0.118, unit='x', formula='table says 158', note='also 32.5/0.118 = %.0f (275), 140/0.118 = %.0f (1186)' % (32.5 / 0.118, 140 / 0.118)),
]

RO = 'Rosner2001_PalladacycleDimerKinetics.txt'
def ros(id, sym, v, u, d, q): return E(id, sym, v, u, d, 'Rosner 2001 (JACS 123, 1848), Table 1', quote=q, file=RO, stype='table', cond='Heck: p-bromobenzaldehyde 0.2 M + butyl acrylate 0.28 M, palladacycle 4; global fit of eq 4', note='Authors: absolute value of at least one constant should be verified independently; relative values and groupings are accurate.', loc='Table 1')
caseG = dict(
  case='G', title='Heck, palladacycle dimer reservoir (Rosner 2001) [candidate, new]',
  system='Pd monomer cycle; inactive dimeric Pd, R*, in pre-equilibrium with the oxidative-addition product [1*] (K_R)',
  papers=['Rosner 2001, JACS 123, 1848'],
  classification='Explicit dimer reservoir; the model has NO deactivation step, so it is a rate (TOF) model, not a TON model: tests reservoir depth vs loading (>99 % of Pd diverted to dimer), not the order rule.',
  entries=[
   ros('G01', 'k1', 363, 'L mol^-1 h^-1', 'olefin binding to [1*], rate-limiting', 'k1 (L/mol/h) 363'),
   ros('G02', 'k2', 34.2, 'L mol^-1 h^-1', 'step 2 (see Scheme 2)', 'k2 (L/mol/h) 34.2'),
   ros('G03', 'k-2', 114, 'h^-1', 'reverse of step 2', 'k-2 (/h) 114'),
   ros('G04', 'k3', 374, 'h^-1', 'product-forming step', 'k3 (/h) 374'),
   ros('G05', 'K_R', 9990, 'L mol^-1', 'dimer formation equilibrium constant', 'KR (L/mol) 9990'),
   E('G06', 'Pd diverted to dimer', '>99%', 'fraction', 'model prediction at the fitted conditions', 'Rosner 2001', quote='The model predicts that more than 99% of the Pd is diverted', file=RO),
  ],
  derived=[], flags=[
   'K_R has units L/mol, so it multiplies a concentration; project K_R is dimensionless = K_R(L/mol) x [1*]. Stoichiometry (2 x [1*] <=> R*) and the exact species in the product to be confirmed from eq 4-5.',
   'No deactivation constant is in the model; cannot be used for TON. Reaction is run in calorimetry; TOF at 50% conversion vs [Pd] is the observable (Fig. 5).',
   'Proposed here; I have not seen Joshua approve it as a case.',
   'P3 recommendation: rate-only, no deactivation step: keep as a Discussion/introduction example of a dimeric reservoir (rate half-order in Pd), not as a TON case.',
  ])

CASES = [caseA, caseB, caseC, caseD, caseE, caseF, caseG]
FNAMES = dict(A='caseA_feTAML', B='caseB_CuH', C='caseC_ATH', D='caseD_boomerang', E='caseE_PdGPhos', F='caseF_metathesis', G='caseG_HeckDimer')

# ---------------------------------------------------------------- verification
bad = 0; nq = 0; nfig = 0; ncsv = 0
for c in CASES:
    for e in c['entries']:
        e.pop('_csv_check_done', None)
        chk = e.pop('_csv_check', None)
        if chk:
            tab, text = chk
            ok = norm(text) in _csv_text(tab)
            e['verified'] = {'method': 'docx CSV', 'ok': ok}
            ncsv += 1
            if not ok: bad += 1; print('CSV MISMATCH', c['case'], e['id'], text)
        elif e['source_type'] == 'figure':
            e['verified'] = {'method': 'figure reading, not machine-verified', 'ok': None}
            nfig += 1
        elif e.get('quote') and e.get('source_file'):
            r = find_quote(e['source_file'], e['quote'])
            e['verified'] = {'method': 'quote in txt', **r, 'ok': r['found']}
            nq += 1
            if not r['found']: bad += 1; print('QUOTE NOT FOUND', c['case'], e['id'], e['quote'])
        else:
            e['verified'] = {'method': 'none', 'ok': None}

# self-consistency of derived numbers against the papers
def close(a, b, tol): return abs(a - b) <= tol
chk = [('K dG', close(caseB['derived'][2]['value'], -4.5, 0.1)),
       ('dim298', close(caseB['derived'][3]['value'], 15.8, 0.1)),
       ('dim230', close(caseB['derived'][4]['value'], 14.3, 0.1)),
       ('dim25', close(caseB['derived'][5]['value'], 21.0, 0.1)),
       ('K S7 vs S1', close(Kfit, 1890.0, 400.0)),
       ('krel', close(18.7 / 0.118, 158, 1) and close(32.5 / 0.118, 275, 1) and close(140 / 0.118, 1186, 2))]
for n, ok in chk:
    print('self-check', n, 'OK' if ok else 'FAIL'); bad += (not ok)

OUT.mkdir(parents=True, exist_ok=True)
rows = []
for c in CASES:
    json.dump(c, open(OUT / (FNAMES[c['case']] + '.json'), 'w'), indent=1, ensure_ascii=False)
    for e in c['entries']:
        rows.append([c['case'], e['id'], e['symbol'], e['value'], e['unit'], e['source'], e['source_type'],
                     e['verified']['ok'], e['verified'].get('pdf_page_of_txt', ''), e['conditions'], e['definition']])
with open(OUT / 'all_constants.csv', 'w', newline='', encoding='utf-8') as f:
    w = csv.writer(f); w.writerow(['case', 'id', 'symbol', 'value', 'unit', 'source', 'source_type', 'verified', 'txt_page', 'conditions', 'definition']); w.writerows(rows)
print(f'entries {len(rows)}; quotes checked {nq}; docx-csv checked {ncsv}; figure-read {nfig}; failures {bad}')
sys.exit(1 if bad else 0)
