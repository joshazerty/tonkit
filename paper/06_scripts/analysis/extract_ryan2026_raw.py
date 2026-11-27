#!/usr/bin/env python3
"""Extract the raw time-course tables S20-S38 of the SI of Ryan et al. (Angew. Chem. Novit. 2026, 2, e70025)
from the SI text extract into one CSV per table. Usage: python3 -I extract_ryan2026_raw.py <si.txt> <outdir>"""
import re, sys, csv, os
src, outdir = sys.argv[1], sys.argv[2]
os.makedirs(outdir, exist_ok=True)
L = [l.strip() for l in open(src, encoding="utf-8")]
HDR = re.compile(r'^Table S SEQ Table \\\* ARABIC (\d+)\.\s*(.*)$')
FLOAT = re.compile(r'^[–-]?\d+(?:\.\d+)?(?:[Ee][+–-]?\d+)?$')
def f(s):
    return float(s.replace("–", "-"))
starts = [(i, int(m.group(1)), m.group(2)) for i, l in enumerate(L) if (m := HDR.match(l)) and int(m.group(1)) >= 20]
for k, (i, tno, title) in enumerate(starts):
    end = starts[k + 1][0] if k + 1 < len(starts) else len(L)
    j = i + 1
    cols = []
    while j < end and not FLOAT.match(L[j]):
        if L[j] and not re.match(r'^Dataset \d$', L[j]):
            cols.append(L[j])
        j += 1
    nums = []
    while j < end and FLOAT.match(L[j]):
        nums.append(f(L[j])); j += 1
    n = len(cols)
    ok = n > 0 and len(nums) % n == 0
    rows = [nums[r * n:(r + 1) * n] for r in range(len(nums) // n)] if n else []
    name = f"S{tno}_" + re.sub(r'[^A-Za-z0-9]+', '_', title).strip("_")[:50] + ".csv"
    with open(os.path.join(outdir, name), "w", newline="") as fh:
        w = csv.writer(fh); w.writerow(cols); w.writerows(rows)
    tcols = [c for c in range(n) if "time" in cols[c].lower()]
    mono = all(all(rows[r + 1][c] >= rows[r][c] for r in range(len(rows) - 1)) for c in tcols) if rows else False
    print(f"S{tno}: {title[:55]:55s} cols={n} rows={len(rows)} divisible={ok} time_monotonic={mono}")
