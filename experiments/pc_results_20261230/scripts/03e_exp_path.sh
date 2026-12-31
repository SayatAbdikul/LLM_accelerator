#!/bin/bash
# Why the Mac's stock-simulator differences do not appear on this PC.
# The stock simulator's masked softmax calls numpy.exp on float32 rows. On x86 with AVX2+FMA3 NumPy uses its own
# vector exp; without them (as on the Mac's CPU, which has neither) it calls the C library's expf. This script
# repeats the software history, the software matrix and the README's two snapshot checks with NumPy's AVX2 code
# paths switched off through NumPy's documented NPY_DISABLE_CPU_FEATURES setting, under both interpreters.
# Nothing in the repository, the reference or a check is changed; only which NumPy kernels the process may use.
set -uo pipefail
export SMALL_OUT="${SMALL_OUT:?}"
source "$(dirname "$0")/03_small_env.sh"
ALT="$SCRATCH/venv-torch211/bin/python"
T="$OUT/exp_path.tsv"; printf 'step\texit_code\twall_seconds\n' > "$T"
step() { local name=$1; shift; echo "=== $name ==="; local s=$(date +%s.%N); "$@"; local rc=$?
         printf '%s\t%s\t%.1f\n' "$name" "$rc" "$(echo "$(date +%s.%N) - $s" | bc)" >> "$T"; return 0; }
run_set() {   # tag, interpreter, features to disable
    local tag=$1 py=$2 off=$3 N="$OUT/exp_$1"
    mkdir "$N" || return 1
    NPY_DISABLE_CPU_FEATURES="$off" "$py" - <<'PY'
import numpy as np
from numpy._core._multiarray_umath import __cpu_features__ as f
x = np.linspace(-20, 0, 4097, dtype=np.float32)
import hashlib
print("numpy", np.__version__, "AVX2 in use:", bool(f.get("AVX2")), "FMA3:", bool(f.get("FMA3")),
      "exp(float32) probe sha256:", hashlib.sha256(np.exp(x).tobytes()).hexdigest()[:16])
PY
    step "history_$tag" env NPY_DISABLE_CPU_FEATURES="$off" "$py" "$E/history.py" "$N/history"
    step "matrix_$tag" env NPY_DISABLE_CPU_FEATURES="$off" "$py" "$E/matrix_check.py" "$N/history" "$N/software"
    step "rounding_$tag" env NPY_DISABLE_CPU_FEATURES="$off" "$py" "$E/check_rounding.py" "$OFF" "$N/history" "$N/rounding.json"
    step "long_rounding_$tag" env NPY_DISABLE_CPU_FEATURES="$off" "$py" "$E/check_long_rounding.py" --all "$OFF" "$N/history" \
        "$N/software/results.json" "$N/long-all.json"
}
"$PYTHON" - <<'PY'
import numpy as np, hashlib
x = np.linspace(-20, 0, 4097, dtype=np.float32)
print("default kernels: numpy", np.__version__, "exp(float32) probe sha256:", hashlib.sha256(np.exp(x).tobytes()).hexdigest()[:16])
PY
run_set np226_noavx2 "$ALT" "AVX2 FMA3"
run_set np254_noavx2 "$PYTHON" "X86_V3"
echo "=== compare with the default-kernel campaign results ==="
"$PYTHON" - "$OUT" <<'PY'
import hashlib, json, sys
from pathlib import Path
out = Path(sys.argv[1])
def digests(d): return {p.relative_to(d).as_posix(): hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(d.rglob("*")) if p.is_file()}
base_h = digests(out / "history")
base = {(r["family"], r["live_keys"], r["batch"]): r for r in json.load(open(out / "software/results.json"))["rows"]}
for tag in ("np226_noavx2", "np254_noavx2"):
    d = out / f"exp_{tag}"
    h = digests(d / "history")
    print(tag, "history files:", len(h), "identical to default-kernel history" if h == base_h else
          "DIFFERENT from default-kernel history: " + str(sorted(k for k in set(h) | set(base_h) if h.get(k) != base_h.get(k))[:24]))
    p = d / "software/results.json"
    if not p.exists(): print(tag, "matrix missing"); continue
    m = json.load(open(p)); rows = {(r["family"], r["live_keys"], r["batch"]): r for r in m["rows"]}
    diff = sorted((k, r["reference_bytes_different"], r.get("reference_kv_bytes_different"), r.get("reference_logit_words_different"))
                  for k, r in rows.items() if r["reference_bytes_different"])
    print(tag, "passed" if m.get("passed") else "NOT passed", len(rows), "points;", len(diff),
          "with stock-vs-companion differences (point, bytes, cache bytes, logit words):")
    for x in diff: print("   ", x)
    same_companion = sum(rows[k]["output_data_sha256"] == base[k]["output_data_sha256"] for k in rows if k in base)
    same_stock = sum(rows[k].get("stock_data_sha256") == base[k].get("stock_data_sha256") for k in rows if k in base)
    same_input = sum(rows[k]["input_data_sha256"] == base[k]["input_data_sha256"] for k in rows if k in base)
    print(f"    inputs equal to default-kernel run at {same_input} of {len(rows)} points; companion outputs equal at {same_companion}; stock outputs equal at {same_stock}")
PY
cat "$T"
