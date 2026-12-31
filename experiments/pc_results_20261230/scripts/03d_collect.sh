#!/bin/bash
# Copy the compact section 3 evidence from scratch into the package (no builds, dumps or histories' cache images).
set -euo pipefail
export SMALL_OUT="${SMALL_OUT:?}"
source "$(dirname "$0")/03_small_env.sh"
T="$PKG/section3/attempt2"
test ! -e "$T"; mkdir -p "$T/jobs" "$T/runners" "$T/history_json" "$T/np226"
cp "$OUT/jobs.tsv" "$T/"
test -e "$OUT/rounding.tsv" && cp "$OUT/rounding.tsv" "$T/"
cp -r "$OUT/report" "$T/report"
mkdir "$T/software" && cp "$OUT/software/results.json" "$T/software/"
for d in "$OUT"/jobs/*/; do n=$(basename "$d"); mkdir "$T/jobs/$n"; cp "$d"/*.json "$T/jobs/$n/"; done
for f in rounding.json long-all.json; do test -e "$OUT/$f" && cp "$OUT/$f" "$T/"; done
if [ -d "$OUT/np226" ]; then
    for f in rounding.json long-all.json; do test -e "$OUT/np226/$f" && cp "$OUT/np226/$f" "$T/np226/"; done
    test -e "$OUT/np226/software/results.json" && cp "$OUT/np226/software/results.json" "$T/np226/software_results.json"
fi
for fam in llama qwen2; do mkdir "$T/history_json/$fam"; cp "$OUT/history/$fam"/*.json "$T/history_json/$fam/"; done
( cd "$OUT/history" && sha256sum */* ) > "$T/history.sha256"
for v in build-0 build-1 pilot/build; do
    n=$(echo "$v" | tr / _)
    cp "$OUT/$v/run_program_synth/Vtaccel_top__verFiles.dat" "$T/runners/$n.verFiles.dat"
    sha256sum "$OUT/$v/run_program_synth/Vtaccel_top" >> "$T/runners/SHA256"
done
cp "$OUT/pilot/applied.diff" "$T/pilot_applied.diff"
du -sh "$T"; find "$T" -type f | wc -l
