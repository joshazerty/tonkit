#!/usr/bin/env bash
# Re-run every P1 (T1-T8) check and the SI working figures. Outputs: outputs/*.txt, figs/, data files here;
# figure PDFs are also copied next to the SI draft (05_reports/drafts/si_p1_figs/).
# Needs python3 with numpy, scipy, sympy, mpmath, matplotlib. Runtime about 1-2 min.
set -e
cd "$(dirname "$0")"
mkdir -p outputs
for s in t1_nogo_gillespie t2_time_dependent_branching t3_order_rule t4_optimum_depth t5_strategy_map \
         t6_selective_reservoir t7_degree_of_ton_control t8_loading_diagnostic sympy_checks; do
  echo "== $s"; python3 -u "$s.py" | tee "outputs/$s.txt"
done
python3 make_si_figures.py
SI_FIGS="../../../05_reports/drafts/si_p1_figs"
if [ -d "../../../05_reports/drafts" ]; then mkdir -p "$SI_FIGS"; cp figs/*.pdf figs/*.png "$SI_FIGS/"; fi
echo "done"
