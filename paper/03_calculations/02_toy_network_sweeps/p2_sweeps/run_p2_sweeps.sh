#!/bin/bash
# Re-run every P2 sweep (about 3 min on 2 cores). Needs numpy, scipy (tonkit is imported from ../../../06_scripts/tonkit).
set -e
cd "$(dirname "$0")"
export TONKIT_NPROC=${TONKIT_NPROC:-2}
for s in s1_order_matrix s2_loading s3_horizon s4_variants s5_span; do
  echo "== $s"; python3 $s.py > /dev/null
done
python3 make_figures.py
echo done
