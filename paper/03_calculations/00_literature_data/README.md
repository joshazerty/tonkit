# 00_literature_data

Constants and models extracted from the papers and SI (Phase 3, step 1, 2026-10-13).

- `case{A..G}_*.json`: one file per case. Each entry has value, unit, definition, source, locator, conditions,
  uncertainty, a verbatim `quote` and a `verified` block. `derived` holds computed checks; `flags` holds caveats.
- `all_constants.csv`: flat view of every entry (85).
- `ryan2026/`: Ryan 2026 SI Tables S1-S38. `docx_tables/` is authoritative; `ryan2026_si_tables.json/.csv` are the parsed
  parameter tables S1-S19; `raw_timecourses/` is a partly misaligned text parse (S24, S29, S33, S38), do not use.
- Rebuild and re-check everything: `python3 -I 06_scripts/analysis/build_literature_cases.py`
  (exit 1 if any quote or self-check fails).

Conventions: consumption form d[X]/dt = -k_d2 [X]^2 (notation.md). Where a source's definition leaves a factor of 2 open
(Ryan kdim under COPASI mass action) the entry says so; nothing is converted silently. `source_type = figure` values were
read from page renders and are not machine-verified.

Summary, flags and next step: `02_history/2026-10-13_phase3_constants_models.md` (also in the Project as
`claude/phase3_constants_models_2026-10-13.md`).
