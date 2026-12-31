#!/bin/bash
# Section 4: gzip the per-step difference records in the package copy (114 text files, 54 MB -> about 5 MB) and
# show that the generated tables do not change.  The scratch originals are not touched.  Lossless: `gzip -d` gives
# back the driver's file byte for byte.
set -euo pipefail
source "$(dirname "$0")/04_env.sh"
OUT="$PKG/section4"
before=$(find "$OUT/records/attempts" -name 'difference_p*.json' | wc -l)
find "$OUT/records/attempts" -name 'difference_p*.json' -exec sha256sum {} + | sed "s#$OUT/##" | sort -k2 > "$OUT/records/difference_records_uncompressed.sha256"
find "$OUT/records/attempts" -name 'difference_p*.json' -exec gzip -n -9 {} +
"$PYTHON" -B "$PKG/scripts/04n_report.py" "$OUT/summary" "$OUT/records" "$OUT/logits_capture" > "$OUT/summary/tables.check.md"
cmp "$OUT/summary/tables.check.md" "$OUT/summary/tables.md"
rm "$OUT/summary/tables.check.md"
echo "compressed $before difference records; tables unchanged"; du -sh "$OUT/records/attempts"
