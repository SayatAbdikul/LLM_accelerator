#!/bin/bash
# Stock-simulator rounding: the README's two snapshot checks under the campaign interpreter, then the software
# matrix and the same two checks again under NumPy 2.2.6 (the version the snapshot checks were recorded with).
# Every step's exit code is recorded; a failing step does not stop the others. Nothing here changes a reference.
set -uo pipefail
export SMALL_OUT="${SMALL_OUT:?}"
source "$(dirname "$0")/03_small_env.sh"
ALT="$SCRATCH/venv-torch211/bin/python"
T="$OUT/rounding.tsv"; printf 'step\texit_code\twall_seconds\n' > "$T"
step() { local name=$1; shift; echo "=== $name ==="; local s=$(date +%s.%N); "$@"; local rc=$?
         printf '%s\t%s\t%.1f\n' "$name" "$rc" "$(echo "$(date +%s.%N) - $s" | bc)" >> "$T"; return 0; }
"$PYTHON" -c "import numpy; print('campaign numpy', numpy.__version__)"
step rounding_campaign "$PYTHON" "$E/check_rounding.py" "$OFF" "$HISTORY" "$OUT/rounding.json"
step long_rounding_campaign "$PYTHON" "$E/check_long_rounding.py" --all "$OFF" "$HISTORY" \
    "$OUT/software/results.json" "$OUT/long-all.json"
N="$OUT/np226"; mkdir "$N"
"$ALT" -c "import numpy; print('alternate numpy', numpy.__version__)"
step history_np226 "$ALT" "$E/history.py" "$N/history"
step matrix_np226 "$ALT" "$E/matrix_check.py" "$N/history" "$N/software"
step rounding_np226 "$ALT" "$E/check_rounding.py" "$OFF" "$N/history" "$N/rounding.json"
step long_rounding_np226 "$ALT" "$E/check_long_rounding.py" --all "$OFF" "$N/history" \
    "$N/software/results.json" "$N/long-all.json"
echo "=== compare the two software matrices and history sets ==="
"$PYTHON" - "$OUT" "$N" <<'PY'
import hashlib, json, sys
from pathlib import Path
a, b = Path(sys.argv[1]), Path(sys.argv[2])
def digests(d): return {p.relative_to(d).as_posix(): hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(d.rglob("*")) if p.is_file()}
ha, hb = digests(a / "history"), digests(b / "history")
print("history files:", len(ha), len(hb), "identical" if ha == hb else "DIFFERENT: " + str(sorted(k for k in set(ha) | set(hb) if ha.get(k) != hb.get(k))[:20]))
out = {}
for tag, d in (("campaign", a), ("np226", b)):
    p = d / "software/results.json"
    if not p.exists(): print(tag, "matrix missing"); continue
    m = json.load(open(p))
    out[tag] = {(r["family"], r["live_keys"], r["batch"]): r for r in m["rows"]}
    diff = sorted((k, r["reference_bytes_different"]) for k, r in out[tag].items() if r["reference_bytes_different"])
    print(tag, "passed" if m.get("passed") else "NOT passed", len(m["rows"]), "points;", len(diff), "with stock-vs-companion byte differences:", diff)
if len(out) == 2:
    fields = sorted(set().union(*[set(r) for r in out["campaign"].values()]))
    changed = {}
    for k in sorted(set(out["campaign"]) | set(out["np226"])):
        x, y = out["campaign"].get(k), out["np226"].get(k)
        if x is None or y is None: changed[k] = ["missing"]; continue
        f = [n for n in fields if x.get(n) != y.get(n) and n not in ("seconds", "peak_rss_bytes", "wall_seconds", "elapsed_seconds")]
        if f: changed[k] = f
    print("points whose recorded fields differ between the two interpreters:", len(changed))
    for k, f in changed.items(): print("  ", k, f)
PY
cat "$T"
