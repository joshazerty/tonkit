#!/usr/bin/env bash
# Rerun every Phase 3 case-study script (about 7 min on 2 cores, half of it caseC_ath/c5). Needs tonkit:
#   pip install -e "06_scripts/tonkit[fast,test,plots]"
# The digitised data (caseC_ath/digitised/*.csv, caseE_pdgphos/digitised/fig2a.csv) are kept as data;
# pass --redigitise to regenerate them from the PDFs (needs poppler: pdfimages, pdftoppm).
set -euo pipefail
cd "$(dirname "$0")"
for d in caseA_feTAML caseB_cuh caseC_ath caseD_boomerang caseE_pdgphos caseF_metathesis; do mkdir -p "$d/out" "$d/figs" "$d/digitised"; done
if [[ "${1:-}" == "--redigitise" ]]; then
  ( cd caseC_ath && python3 c3_digitise.py )
  ( cd caseE_pdgphos && python3 e2_digitise_fig2a.py )
fi
( cd caseB_cuh && python3 b1_factor2.py && python3 b2_reproduce.py && python3 b3_global_fit.py && python3 b4_trends.py && python3 b5_reservoir.py )
( cd caseC_ath && python3 c1_reproduce.py && python3 c2_reservoir.py && python3 c4_judge_base_effect.py && python3 c5_profile_ton_loss.py )
( cd caseD_boomerang && python3 d1_bates_fig1b.py )
( cd caseF_metathesis && python3 f1_loading.py )
( cd caseA_feTAML && python3 a1_checks.py )
( cd caseE_pdgphos && python3 e1_reichert_m2.py && python3 e3_judge_fig2a.py )
python3 p3_summary.py
python3 ../04_validation/2026-10-13_P3_independent_check.py
python3 ../04_validation/2026-10-13_P3_audit_check.py
