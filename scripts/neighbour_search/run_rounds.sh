#!/bin/bash
# Neighbour search, in the order it was run.  Each round evaluates the untested
# single-parameter neighbours of the configurations on the envelopes left by
# the previous round; the loop stops when a round has nothing left to test.
# Records go to out_<round>/ next to this script.
set -u
cd "$(dirname "$0")"
PY=${PY:-python3}
export ADM1_PAPER_DATA=${ADM1_PAPER_DATA:-$(cd ../.. && pwd)/paper_data}
for g in pi_ext dual_ext pi_ext2 dual_ext2; do
  $PY sweep_ext.py $g out_$g
done
$PY analyze_ext.py > round_summary.txt
for r in $(seq 3 30); do
  n=$($PY sweep_ext.py ring$r out_ring$r | grep -oP "^ring$r: \K\d+")
  $PY analyze_ext.py > round_summary_ring$r.txt
  cp envelope_full_ext.csv envelope_full_ext_ring$r.csv
  cp envelope_static_ext.csv envelope_static_ext_ring$r.csv
  echo "round $r: $n configurations"
  [ "$n" = "0" ] && break
done
