#!/bin/bash
# Section 4: build the driver's summary, copy its records into the package and write the tables and RESULTS.md.
# Run once, after the queues have ended.  Everything copied is small JSON/CSV/NPZ; the 0.6 GB model payload, the
# software cache checkpoints and the run images stay in scratch and are identified by their recorded digests.
set -euo pipefail
source "$(dirname "$0")/04_env.sh"
OUT="$PKG/section4"; W="$S4/gpt2"
test ! -e "$OUT/summary" && test ! -e "$OUT/records" && test ! -e "$OUT/selftest" && test ! -e "$OUT/pilot"
test -f "$OUT/report_head.md"
mkdir "$OUT/summary" "$OUT/records" "$OUT/selftest" "$OUT/pilot"
s4 stock summary --work "$W" --model gpt2 --out "$OUT/summary" | tee "$OUT/summary/summary.log"
cp -a "$W/steps" "$W/steps_v2" "$W/plan" "$W/preflight" "$W/attempts" "$W/adapter" "$OUT/records/"
mkdir "$OUT/records/model" "$OUT/records/ref_b1" "$OUT/records/ref_b16"
cp -a "$W/model/setup.json" "$W/model/check_setup.json" "$W/model/scales.json" "$OUT/records/model/"
cp -a "$W/ref_b1/reference.json" "$OUT/records/ref_b1/"
cp -a "$W/ref_b16/reference.json" "$OUT/records/ref_b16/"
for t in tiny_v3 tiny_v3_reloc; do
    mkdir "$OUT/selftest/$t"
    for d in steps plan summary attempts; do if [ -e "$S4/$t/$d" ]; then cp -a "$S4/$t/$d" "$OUT/selftest/$t/"; fi; done
done
cp -a "$S4_PILOT/applied.diff" "$S4_PILOT/frozen_identity.json" "$OUT/pilot/"
"$PYTHON" -B "$PKG/scripts/04n_report.py" "$OUT/summary" "$OUT/records" "$OUT/logits_capture" > "$OUT/summary/tables.md"
cat "$OUT/report_head.md" "$OUT/summary/tables.md" > "$OUT/RESULTS.md"
du -sh "$OUT"; wc -l "$OUT/summary/steps.csv" "$OUT/RESULTS.md"
