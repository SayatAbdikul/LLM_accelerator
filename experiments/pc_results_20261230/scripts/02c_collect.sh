#!/bin/bash
# Copy the compact section 2 evidence into the package (no logits archive, no data images, no dumps).
set -euo pipefail
source "$(dirname "$0")/env.sh"
T="$PKG/section2"
test ! -e "$T/quality" && test ! -e "$T/rtl-replay"
mkdir -p "$T/quality" "$T/rtl-replay"
cp "$SCRATCH/quality/report.json" "$SCRATCH/quality/scales.json" "$T/quality/"
cp "$SCRATCH/quality/rtl_export/manifest.json" "$T/quality/rtl_export_manifest.json"
cp "$SCRATCH/quality/rtl_export"/golden_00?.json "$T/quality/"
( cd "$SCRATCH/quality" && find . -type f -print0 | sort -z | xargs -0 sha256sum ) > "$T/quality/all_files.sha256"
( cd "$SCRATCH/quality" && find . -type f -printf '%s %p\n' | sort -k2 ) > "$T/quality/all_files.sizes"
for f in report.json identity.json; do cp "$SCRATCH/rtl-replay/$f" "$T/rtl-replay/"; done
cp "$SCRATCH/rtl-replay"/step_00?.result.json "$SCRATCH/rtl-replay"/step_00?.summary.json \
   "$SCRATCH/rtl-replay"/step_00?.command.json "$SCRATCH/rtl-replay"/step_00?.log "$T/rtl-replay/"
( cd "$SCRATCH/rtl-replay" && find . -type f -print0 | sort -z | xargs -0 sha256sum ) > "$T/rtl-replay/all_files.sha256"
( cd "$SCRATCH/rtl-replay" && find . -type f -printf '%s %p\n' | sort -k2 ) > "$T/rtl-replay/all_files.sizes"
du -sh "$T"; find "$T" -type f | wc -l
