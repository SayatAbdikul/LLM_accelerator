#!/bin/bash
# Section 4: run a list of (batch, variant, block) jobs one at a time, each through sup.py with its own record.
# A schedule whose block fails is not continued (its later blocks are recorded as not run); other schedules go on.
# usage: 04h_queue.sh <queue name> <timeout seconds per job> "<batch> <variant> <block>" ...
set -uo pipefail
source "$(dirname "$0")/04_env.sh"
name=$1; timeout=$2; shift 2
T="$S4/gpt2/queue_$name.tsv"
test ! -e "$T" || { echo "queue $name already ran"; exit 1; }
printf 'job\tbatch\tvariant\tblock\tresult\twall_seconds\n' > "$T"
declare -A failed
for spec in "$@"; do
    set -- $spec; b=$1; v=$2; blk=$3
    job="04g_b${b}_${v}_blk${blk}"
    n=1; while [ -e "$PKG/runs/$job.json" ]; do n=$((n + 1)); job="04g_b${b}_${v}_blk${blk}_try$n"; done
    if [ -n "${failed[$b/$v]:-}" ]; then
        printf '%s\t%s\t%s\t%s\tnot run: earlier block of this schedule failed\t0\n' "$job" "$b" "$v" "$blk" >> "$T"; continue
    fi
    if [ -e "$S4/gpt2/STOP" ]; then
        printf '%s\t%s\t%s\t%s\tnot run: stop file present\t0\n' "$job" "$b" "$v" "$blk" >> "$T"; continue
    fi
    s=$(date +%s)
    "$PYTHON" "$PKG/scripts/sup.py" "$job" --timeout "$timeout" -- "$PKG/scripts/04g_gpt2_run.sh" "$b" "$v" "$blk"
    rc=$?
    [ $rc = 0 ] || failed[$b/$v]=1
    printf '%s\t%s\t%s\t%s\texit %s\t%s\n' "$job" "$b" "$v" "$blk" "$rc" "$(( $(date +%s) - s ))" >> "$T"
done
cat "$T"
