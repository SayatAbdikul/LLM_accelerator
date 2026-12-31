#!/bin/bash
# status.sh [wait seconds]: optionally wait until a job record appears or disappears, then print queue status.
source "$(dirname "$0")/env.sh"
n0=$(ls "$PKG/runs" | wc -l); end=$(( $(date +%s) + ${1:-0} ))
while [ "$(date +%s)" -lt "$end" ] && [ "$(ls "$PKG/runs" | wc -l)" = "$n0" ]; do sleep 10; done
date +%T
for t in "$PKG"/pool/*.tsv; do q=$(basename "$t" .tsv); sed 1d "$t" | cut -f1-4 | grep -v "	ok	" | sed "s/^/$q  /"; done
echo "finished records: $(ls "$PKG/runs" | wc -l); last: $(ls -t "$PKG/runs" | head -4 | tr '\n' ' ')"
du -sb "$SCRATCH" "$PKG" 2>/dev/null | awk '{s+=$1} END{printf "counted disk %.3f GB; ", (s+5617730)/1e9}'; awk '/MemAvailable/{printf "memory available %.1f GiB\n", $2/1048576}' /proc/meminfo
