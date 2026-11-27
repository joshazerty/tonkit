#!/usr/bin/env python3
"""Parse the model-parameter tables S1-S19 of the SI of Ryan et al., Angew. Chem. Novit. 2026, 2, e70025,
from the text extract of the SI (01_literature/notes/txt/Ryan2026_DTBMSEGPHOSCuHMonomer_SI.txt).
Every number is taken from the extract; none is typed by hand. Raw time courses (S20+) are in extract_ryan2026_raw.py.
Usage: python3 -I extract_ryan2026_tables.py <si.txt> <out_prefix>
"""
import re, sys, json, csv

src, out_prefix = sys.argv[1], sys.argv[2]
L = [l.strip() for l in open(src, encoding="utf-8")]

NUM = re.compile(r'^([<>~]?)\s*(\d+(?:\.\d+)?)(?:\s*×\s*10\s*(–|-)?(\d+))?\s*(.*)$')

def parse_val(s):
    neg = bool(re.match(r'^[–-]\s*\d', s))
    if neg:
        s = s[1:].strip()
    m = NUM.match(s)
    if not m:
        return None
    q, mant, es, ex, unit = m.groups()
    v = float(mant)
    if ex is not None:
        v *= 10 ** ((-1 if es else 1) * int(ex))
    return {"qualifier": q, "value": -v if neg else v, "unit": unit.strip(), "text": s}

HDR = re.compile(r'^Table S SEQ Table \\\* ARABIC (\d+)\.\s*(.*)$')
starts = {}
for i, l in enumerate(L):
    m = HDR.match(l)
    if m and int(m.group(1)) <= 19:
        starts[int(m.group(1))] = (i, m.group(2))

def is_param(name):
    return name.startswith("k") or name.startswith("[")

tables = {}
for tno, (i, title) in sorted(starts.items()):
    fig = re.findall(r'(Figure S\s?\d+|Figure \d+[A-Z]?)', title)
    j = i + 1
    t = {"table": f"S{tno}", "title": title[:150], "figure": fig, "params": {}}
    if tno == 1:
        # block 1: header (3 lines), then triples (step, k, dG) until 'Reaction stepc'; block 2: header (3 lines) + one triple
        j += 3
        while L[j] != "Reaction stepc":
            t["params"][L[j]] = {"k": parse_val(L[j + 1]) or L[j + 1], "dG_barrier_kcal": L[j + 2]}
            j += 3
        j += 3
        t["params"][L[j]] = {"Keq": parse_val(L[j + 1]) or L[j + 1], "dG_kcal": L[j + 2]}
        t["columns"] = ["k_or_Keq", "dG"]
        tables[tno] = t
        continue
    if L[j] == "Parameter":
        j += 1
    cols = []
    while not is_param(L[j]):
        cols.append(L[j]); j += 1
    t["columns"] = cols
    n = len(cols)
    while j < len(L) and is_param(L[j]):
        name = L[j]
        vals = [parse_val(L[j + 1 + c]) or {"raw": L[j + 1 + c]} for c in range(n)]
        t["params"][name] = vals
        j += 1 + n
    tables[tno] = t

json.dump(tables, open(out_prefix + ".json", "w"), indent=1, ensure_ascii=False)
rows = []
for tno, t in tables.items():
    for p, v in t["params"].items():
        if isinstance(v, dict):
            rows.append([t["table"], "", p, v.get("k", v.get("Keq"))["qualifier"] if isinstance(v.get("k", v.get("Keq")), dict) else "",
                         f'{(v.get("k", v.get("Keq")) or {}).get("value", ""):.6g}' if isinstance(v.get("k", v.get("Keq")), dict) else "",
                         (v.get("k", v.get("Keq")) or {}).get("unit", "") if isinstance(v.get("k", v.get("Keq")), dict) else "",
                         v.get("dG_barrier_kcal", v.get("dG_kcal"))])
        else:
            for c, x in zip(t["columns"], v):
                if "value" in x:
                    rows.append([t["table"], c, p, x["qualifier"], f'{x["value"]:.6g}', x["unit"], ""])
                else:
                    rows.append([t["table"], c, p, "", "", x["raw"], ""])
with open(out_prefix + ".csv", "w", newline="") as f:
    w = csv.writer(f)
    w.writerow(["table", "dataset", "parameter", "qualifier", "value", "unit", "dG_kcal_per_mol"])
    w.writerows(rows)
print(len(tables), "tables,", len(rows), "rows")
for tno, t in tables.items():
    print(t["table"], t["columns"], len(t["params"]))
