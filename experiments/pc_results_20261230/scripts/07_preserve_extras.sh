#!/bin/bash
# Copy the remaining small evidence files from scratch into the package before scratch is cleaned.
# Refuses to overwrite: every target must be new.
set -euo pipefail
source "$(dirname "$0")/04_env.sh"
OUT="$PKG/section4"
# Driver self-tests under versions 1 and 2 (version 3 is copied by 05_collect_section4.sh).
for t in tiny tiny_reloc tiny_v2 tiny_v2_reloc; do
    test ! -e "$OUT/selftest/$t"; mkdir "$OUT/selftest/$t"
    for d in steps plan summary summary2 negative_control.log; do
        if [ -e "$S4/$t/$d" ]; then cp -a "$S4/$t/$d" "$OUT/selftest/$t/"; fi
    done
done
test ! -e "$OUT/selftest/tiny_v3_reloc/negative_control.log"
cp -a "$S4/tiny_v3_reloc/negative_control.log" "$OUT/selftest/tiny_v3_reloc/"
# The attention experiment's own records in the patched copy: what the self-test compares the driver with.
test ! -e "$OUT/pilot/results"; cp -a "$S4_PILOT/results" "$OUT/pilot/results"
# Step and attempt records of the logits-capture reruns.
for c in "$S4"/capture_*; do
    name=$(basename "$c"); name=${name#capture_}
    test -d "$OUT/logits_capture/$name"; test ! -e "$OUT/logits_capture/$name/run"
    mkdir "$OUT/logits_capture/$name/run"
    cp -a "$c/steps" "$c/attempts" "$OUT/logits_capture/$name/run/"
    find "$OUT/logits_capture/$name/run" -name 'difference_p*.json' -exec gzip -n -9 {} +
done
# Section 2: the quality tool's phase records and evaluation token IDs.
for f in input_ids.json phase_inputs.json phase_fp32_before_ptq.json phase_shared_scales.json phase_reference_complete.json phase_compiled.json; do
    test ! -e "$PKG/section2/quality/$f"; cp -a "$SCRATCH/quality/$f" "$PKG/section2/quality/"
done
# The task text this package answers.
test ! -e "$PKG/task_prompt.txt"; cp -a "$SCRATCH/tmp/task_prompt.txt" "$PKG/task_prompt.txt"
du -sh "$PKG"
