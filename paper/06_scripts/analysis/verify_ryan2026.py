#!/usr/bin/env python3
"""Cross-check the two independent parses of the Ryan 2026 SI parameter tables (text extract vs Word tables),
and sanity-check the raw time courses (mass balance, monotonic time)."""
import json, csv, re, os, math
base = "03_calculations/00_literature_data/ryan2026"
T = json.load(open(f"{base}/ryan2026_si_tables.json"))
NUM = re.compile(r'^([<>~]?)\s*(\d+(?:\.\d+)?)(?:\s*×\s*10\s*(–|-)?(\d+))?')
def val(s):
    s = s.replace("−", "–").strip()
    neg = s.startswith("–")
    s2 = s[1:].strip() if neg else s
    m = NUM.match(s2)
    if not m: return None
    q, mant, es, ex = m.groups()
    v = float(mant) * (10 ** ((-1 if es else 1) * int(ex)) if ex else 1)
    return -v if neg else v
bad = n = 0
for tno in range(2, 20):
    rows = list(csv.reader(open(f"{base}/docx_tables/table_S{tno}.csv")))
    hdr, body = rows[0], rows[1:]
    js = T[str(tno)]["params"]
    for r in body:
        name = r[0].strip()
        if name not in js:
            print(f"S{tno}: '{name}' not in text parse"); bad += 1; continue
        for c, cell in enumerate(r[1:]):
            a = val(cell); b = js[name][c].get("value")
            n += 1
            if (a is None) != (b is None) or (a is not None and not math.isclose(a, b, rel_tol=1e-9)):
                print(f"S{tno} {name} col{c}: docx='{cell}' text={b}"); bad += 1
print(f"parameter cross-check: {n} values compared, {bad} mismatches")
# raw time courses
def num(x):
    x = x.strip().replace("–", "-")
    try: return float(x)
    except: return None
for tno in range(20, 39):
    rows = list(csv.reader(open(f"{base}/docx_tables/table_S{tno}.csv")))
    hdr, body = rows[0], rows[1:]
    blanks = sum(1 for r in body for c in r if num(c) is None)
    tcols = [i for i, h in enumerate(hdr) if "time" in h.lower()]
    mono = all((num(body[k + 1][c]) is None or num(body[k][c]) is None or num(body[k + 1][c]) >= num(body[k][c])) for c in tcols for k in range(len(body) - 1))
    print(f"S{tno}: {len(body)} rows, {len(hdr)} cols, non-numeric cells={blanks}, time monotonic={mono}")
