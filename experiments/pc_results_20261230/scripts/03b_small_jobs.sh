#!/bin/bash
# The 32 missing synthetic comparisons, one job at a time. Each job's exit code and wall time are recorded;
# a failed job does not stop the remaining ones. Only completed results.json files enter the report.
set -uo pipefail
source "$(dirname "$0")/03_small_env.sh"
runners=(--array "$OFF" --vector "$ON" --active "$ACTIVE")
mkdir -p "$OUT/jobs"
T="$OUT/jobs.tsv"; printf 'job\texit_code\twall_seconds\n' > "$T"
run_job() {   # name, command...
    local name=$1; shift
    local s=$(date +%s.%N); "$@"; local rc=$?
    printf '%s\t%s\t%.1f\n' "$name" "$rc" "$(echo "$(date +%s.%N) - $s" | bc)" >> "$T"
    return 0
}
for family in llama qwen2; do
  for b in 2 4 8 16 32; do
    for n in 256 512 1024; do
      run_job "$family-b$b-n$n" "$PYTHON" "$E/modern.py" "${runners[@]}" --history "$HISTORY" \
        --families "$family" --batches "$b" --keys "$n" --intervals 1 --row-reference \
        --out "$OUT/jobs/$family-b$b-n$n"
    done
  done
done
for n in 256 512; do
  run_job "gpt2-b32-n$n" "$PYTHON" "$E/gpt.py" "${runners[@]}" --no-prefill --keys "$n" --batches 32 \
    --intervals 1 --out "$OUT/jobs/gpt2-b32-n$n"
done
cat "$T"
failed=$(awk -F'\t' 'NR>1 && $2!=0' "$T" | wc -l)
complete=$(ls "$OUT"/jobs/*/results.json 2>/dev/null | wc -l)
echo "jobs failed: $failed; completed results: $complete of 32"
"$PYTHON" "$E/report.py" --software "$OUT/software/results.json" --out "$OUT/report" "$OUT"/jobs/*/results.json
rc=$?
echo "report exit code: $rc"
"$PYTHON" - "$OUT/report/report.json" "$OUT/report/summary.csv" <<'PY'
import csv, json, sys
r = json.load(open(sys.argv[1])); rows = list(csv.DictReader(open(sys.argv[2])))
got = dict(groups=r["groups"], rtl_runs=r["rtl_runs"], **{k: r["audit"][k] for k in ("software_points", "matching_points", "checked_runs")})
want = dict(groups=32, rtl_runs=126, software_points=48, matching_points=30, checked_runs=120)
print("counts:", got)
keys = {(x["family"], x["phase"], x["batch"], x["live_keys"], x["capacity"], x["interval"]) for x in rows}
print("unique groups in summary.csv:", len(keys), "of", len(rows), "rows")
fallback = [x for x in rows if int(x["vector_dispatches"]) == 0]
print("groups where the vector request fell back to the array program:", len(fallback),
      sorted({(x["family"], int(x["live_keys"])) for x in fallback}))
delta = [(x["family"], int(x["batch"]), int(x["live_keys"]), int(x["stock_delta_bytes"]), int(x["stock_kv_delta_bytes"]))
         for x in rows if int(x["stock_delta_bytes"]) or int(x["stock_kv_delta_bytes"])]
print("groups with stock-vs-companion byte differences:", len(delta), delta)
sys.exit(0 if got == want and len(keys) == 32 else 1)
PY
counts=$?
echo "count check exit code: $counts"
test "$failed" = 0 && test "$complete" = 32 && test "$rc" = 0 && test "$counts" = 0
