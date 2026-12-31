#!/bin/bash
# Copy the compact evidence of the exp-path diagnostic (03e) and the full-batch control (03f) into the package.
set -euo pipefail
export SMALL_OUT="${SMALL_OUT:?}"
source "$(dirname "$0")/03_small_env.sh"
T="$PKG/section3/attempt2/exp_path"
test ! -e "$T"; mkdir "$T"
cp "$OUT/exp_path.tsv" "$T/"
for tag in np226_noavx2 np254_noavx2; do
    S="$OUT/exp_$tag"; mkdir "$T/$tag"
    cp "$S/rounding.json" "$S/long-all.json" "$T/$tag/"
    cp "$S/software/results.json" "$T/$tag/software_results.json"
    ( cd "$S/history" && sha256sum */* ) > "$T/$tag/history.sha256"
    if [ -d "$S/jobs" ]; then
        for d in "$S"/jobs/*/; do n=$(basename "$d"); mkdir -p "$T/$tag/full_batch_control/$n"; cp "$d"/*.json "$T/$tag/full_batch_control/$n/"; done
    fi
done
du -sh "$T"; find "$T" -type f | wc -l
