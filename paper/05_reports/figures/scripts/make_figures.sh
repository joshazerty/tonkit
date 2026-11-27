#!/usr/bin/env bash
# Rebuild every P4 figure (main + SI) from saved outputs (about 2 min). Needs: pip install -e "06_scripts/tonkit[plots]".
# Fig. 7 reads caseB_cuh/out/b6_*.csv; regenerate those first with 03_calculations/03_literature_cases/caseB_cuh/b6_fig7_exports.py.
set -euo pipefail
cd "$(dirname "$0")"
export MPLCONFIGDIR="${MPLCONFIGDIR:-$(mktemp -d)}"
for s in fig1_concept fig2_nogo fig3_order_rule fig4_optimum fig5_additives fig6_no_gain fig7_caseB_cuh \
         fig8_diagnostic fig9_case_summary scheme2_decision_chart toc_graphic; do
  python3 "$s.py" > /dev/null 2> >(grep -v -i "findfont\|radical\|timestamp" >&2) && echo "ok  $s"
done
# SI figures S1-S12 (Case B/C/E exports: caseB_cuh/b7_si_exports.py, caseC_ath/c6_si_exports.py, caseE_pdgphos/e4_si_exports.py)
python3 si_figures.py 2> >(grep -v -i "findfont\|radical\|timestamp" >&2) | sed 's/^ok /ok  fig/'
