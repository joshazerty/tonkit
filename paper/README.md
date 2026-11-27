# Paper files: "When Can an Off-Cycle Reservoir Raise a Catalyst's Turnover Number?"

Joshua M. Sims, Department of Chemistry, KU Leuven. ACS Catalysis (revised manuscript, cs-2026-08596v).

This folder holds the input files for every case study and the scripts for every figure and scheme of the paper. The `tonkit` package one level up computes every number. Saved outputs (CSV, JSON, NPZ) are included, so the figures can be redrawn without rerunning the calculations.

Release 0.1.0 is archived on Zenodo: https://doi.org/10.5281/zenodo.24593582

## Install and redraw

```bash
python3 -m pip install -e "..[fast,test,plots]"   # from this folder; NumPy, SciPy, Matplotlib, Numba, pytest
cd .. && python3 -m pytest -q && cd paper          # 105 tests, about 30 s
bash 05_reports/figures/scripts/make_figures.sh    # run from this folder; about 2 min
```

Run every script from this folder (`paper/`), which plays the role of the project root. Python 3.10 or later.

## Layout

| Folder | Contents |
|---|---|
| `03_calculations/00_literature_data/` | Constants extracted from the case-study papers, one JSON file per case (value, unit, definition, source, locator, conditions, verbatim quote); `all_constants.csv` is a flat view. |
| `03_calculations/01_analytic_derivations/` | Checks of the proofs and closed forms (SI Sections S2 and S3), including separately written second checks (`p1_theory/independent_check/`). |
| `03_calculations/02_toy_network_sweeps/` | Parameter sweeps S1–S5 and stochastic simulations (SI Section S4). |
| `03_calculations/03_literature_cases/` | One folder per case study: rebuilt model, reproduction of the published results, reservoir variation; digitized data as CSV in `digitised/` or `out/`. |
| `03_calculations/04_validation/` | Separately written checks of the case-study numbers, and the trace of every number from the scripts to the manuscript. |
| `04_chemdraws/schemes/` | Scheme 1 as ChemDraw CDXML, and the script that writes it (needs the `chemdraw-figures` toolkit). |
| `05_reports/figures/scripts/` | Scripts that draw every figure, Scheme 2 and the TOC graphic (`make_figures.sh`). Each writes a PDF, a 600-dpi PNG and a `*_numbers.json` file with every number quoted in the caption. |
| `06_scripts/analysis/` | Extraction and verification of literature constants: `build_literature_cases.py` finds every verbatim quote again in the source text; `extract_docx_tables.py` reads the tables of an SI .docx. |

## Case studies

The folder letters come from the working draft.

| Paper | Case folder | Constants |
|---|---|---|
| (DTBM-SEGPHOS)CuH hydroboration, Ryan et al. 2026 (SI S5.1, Figure 4) | `caseB_cuh/` | `caseB_CuH.json` |
| Noyori transfer hydrogenation with KOH, Hall et al. 2019 (SI S5.2, Figure 3c) | `caseC_ath/` | `caseC_ATH.json` |
| Hoveyda–Grubbs styrenyl-ether reservoir, Bates et al. 2014 (SI S5.3, Figure 3a,b) | `caseD_boomerang/` | `caseD_boomerang.json` |
| Pd-GPhos amination, Raguram et al. 2024 (SI S5.4, Figure 3d) | `caseE_pdgphos/` | `caseE_PdGPhos.json` |
| Ru-CAAC metathesis, Nascimento and Fogg 2019 (SI S5.5, Figure 5b) | `caseF_metathesis/` | `caseF_metathesis.json` |
| Fe-TAML, Ma et al. 2024 (SI S5.6, Figure 5a) | `caseA_feTAML/` | `caseA_feTAML.json` |

`caseG_HeckDimer.json` was extracted but is not used in the paper. `run_p3_cases.sh` reruns every case.

## Figures

The script names keep the working-draft numbering.

| Paper | Script |
|---|---|
| Figure 1 | `fig1_concept.py` |
| Figure 2 | `fig3_order_rule.py` |
| Figure 3 | `fig6_no_gain.py` |
| Figure 4 | `fig7_caseB_cuh.py` (needs the Ryan et al. exports, below) |
| Figure 5 | `fig8_diagnostic.py` |
| Scheme 1 | `04_chemdraws/schemes/scheme1_reservoirs.cdxml` (`scheme1_build.py`) |
| Scheme 2 | `scheme2_decision_chart.py` |
| TOC graphic | `toc_graphic.py` |
| Figure S1 | `fig2_nogo.py` |
| Figure S2 | `fig4_optimum.py` |
| Figure S3 | `fig5_additives.py` |
| Figure S4 | `fig9_case_summary.py` |
| Figure S5 | `si_figures.py` S8 (needs the Ryan et al. exports, below) |

`si_figures.py` also draws working figures S1–S7 and S9–S12, which are not in the published SI.

## Not included: source data of other authors

The raw time courses and parameter tables of Ryan et al. (Angew. Chem. Novit. 2026, 2, e70025) are not redistributed. Until they are regenerated, `make_figures.sh` stops at Figure 4 and `si_figures.py` stops at Figure S5. To regenerate them, download that paper's Supporting Information as .docx and run

```bash
python3 -I 06_scripts/analysis/extract_docx_tables.py <Ryan2026_SI.docx> 03_calculations/00_literature_data/ryan2026/docx_tables
python3 03_calculations/03_literature_cases/caseB_cuh/b6_fig7_exports.py
python3 03_calculations/03_literature_cases/caseB_cuh/b7_si_exports.py
```

The quote check (`build_literature_cases.py`) needs plain-text extracts of the cited papers in `01_literature/notes/txt/`. The scripts that digitize published figures need the corresponding PDFs in `01_literature/pdfs/`. These are likewise not redistributed.
