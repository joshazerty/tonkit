#!/usr/bin/env bash
# Independent check of P1 (T1-T8) and the Costentin 2022 method check (2026-10-12, v2 of the SI).
# Needs python3 with numpy, scipy, mpmath. Runtime ~6-8 min (c5b and c2 are the slow ones).
set -e
cd "$(dirname "$0")"
mkdir -p outputs
for s in c1_t1_exact c2_t1_dimer_gillespie c3_t2_batch_clock c4_t3 c5_t4 c5b_t4_bound_exchange c6_t5 c7_t6_t8 c8_costentin; do
  echo "== $s"; python3 -u "$s.py" 2>&1 | tee "outputs/$s.txt"
done
echo done
