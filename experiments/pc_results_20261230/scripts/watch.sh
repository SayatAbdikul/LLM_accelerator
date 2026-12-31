#!/bin/bash
# Exit (one line of output) when a new job record has a nonzero exit code, when N more job records exist,
# or when no queue runner is left.  usage: watch.sh N
PKG="${TACCEL_PKG:?results package directory, a writable copy of this folder outside the repository}"
N=${1:-8}
n0=$(ls "$PKG/runs" | wc -l)
f0=$(grep -L '"exit_code": 0,' "$PKG"/runs/*.json | wc -l)
while true; do
    sleep 30
    n=$(ls "$PKG/runs" | wc -l)
    f=$(grep -L '"exit_code": 0,' "$PKG"/runs/*.json | wc -l)
    if [ "$f" -gt "$f0" ]; then echo "FAILED: $(grep -L '"exit_code": 0,' "$PKG"/runs/*.json | xargs -n1 basename | tail -n $((f - f0)) | tr '\n' ' ')"; exit 0; fi
    if [ $((n - n0)) -ge "$N" ]; then echo "$((n - n0)) more jobs finished ($n records)"; exit 0; fi
    if ! pgrep -f "scripts/pool.py" > /dev/null; then echo "no queue runner left ($n records)"; exit 0; fi
done
