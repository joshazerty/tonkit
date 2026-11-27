# P3 step 1: literature constants, validation (2026-10-13)

Script: `06_scripts/analysis/build_literature_cases.py` (exit code 0 at time of writing).

- Quotes found verbatim in text extracts: 51/51. Negative control (wrong value, Hall k5 0.001) correctly fails.
- Ryan 2026 SI values re-found in docx CSVs: 16/16. Earlier text-vs-docx parse of S1-S19: 214 values, 0 mismatches.
- Figure-read, not machine-verified: 18 (Makol Figs 1-2; Nascimento 2021 Fig. 1 table; krel column reproduced).
- Thermodynamic/Eyring cross-checks of the published energies against the published constants: all within 0.1 kcal/mol.
- Known unverified items: Ma Fig. 6 H2O2 condition (derived Ad2), temperature of Bailey 20 mM run, Ryan S7 temperature,
  COPASI factor of 2 in kdim, Reichert M2 step assignment (SI Fig. S35 image).
