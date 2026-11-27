#!/usr/bin/env python3
"""Dump every table of a .docx SI to CSV, keyed by the nearest preceding 'Table S<n>' caption.
Used for Ryan 2026 SI (raw time courses S20-S38 have blank cells that the text extract cannot align).
Usage: python3 -I extract_docx_tables.py <si.docx> <outdir>"""
import sys, os, re, csv
from docx import Document
from docx.table import Table
from docx.text.paragraph import Paragraph
src, outdir = sys.argv[1], sys.argv[2]
os.makedirs(outdir, exist_ok=True)
doc = Document(src)
body = doc.element.body
last_cap, counter = None, 0
CAP = re.compile(r'^Table\s*S?\s*(\d+)[\.\s:]?\s*(.*)$')
seq = 0   # captions in this SI are Word SEQ fields: the number is not in the paragraph text, so count them
out = []
for child in body.iterchildren():
    tag = child.tag.split('}')[1]
    if tag == 'p':
        p = Paragraph(child, doc)
        txt = p.text.strip()
        xml = child.xml if len(txt) < 400 else ''
        if 'SEQ Table' in xml or re.match(r'^Table\s*S', txt):
            seq += 1
            last_cap = (seq, txt)
    elif tag == 'tbl':
        t = Table(child, doc)
        cells = [[c.text.strip() for c in r.cells] for r in t.rows]
        # prefer the caption that directly precedes; fall back to counter
        cap = last_cap[1] if last_cap else ''
        mm = re.match(r'^Table\s*S\s*(\d+)\.', cap)
        n = int(mm.group(1)) if mm else None
        out.append((n, cap, cells))
        last_cap = None
for n, cap, cells in out:
    name = f"table_S{n}.csv" if n else f"table_unnamed_{len(os.listdir(outdir))}.csv"
    with open(os.path.join(outdir, name), 'w', newline='') as fh:
        csv.writer(fh).writerows(cells)
    print(f"S{n}: {len(cells)} rows x {len(cells[0]) if cells else 0} cols | {cap[:70]}")
