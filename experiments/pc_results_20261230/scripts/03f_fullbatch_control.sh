#!/bin/bash
# Full-batch control for the stock-versus-companion difference (separate from the 32-group aggregate).
# Repeats the two Llama 1,024-key jobs (batches 16 and 32) with the software prefix and references computed through
# the C library's exp (NumPy's AVX2 kernels off, see 03e_exp_path.sh), where the stock simulator and the
# serial-softmax companion differ as on the Mac. --row-reference still requires the hardware to equal the companion.
set -uo pipefail
export SMALL_OUT="${SMALL_OUT:?}"
source "$(dirname "$0")/03_small_env.sh"
N="$OUT/exp_np254_noavx2"; test -d "$N/history" || exit 1
mkdir "$N/jobs" || exit 1
export NPY_DISABLE_CPU_FEATURES="X86_V3"
runners=(--array "$OFF" --vector "$ON" --active "$ACTIVE")
rc_all=0
for b in 16 32; do
    "$PYTHON" "$E/modern.py" "${runners[@]}" --history "$N/history" --families llama --batches "$b" --keys 1024 \
        --intervals 1 --row-reference --out "$N/jobs/llama-b$b-n1024"
    rc=$?; echo "llama-b$b-n1024 exit code: $rc"; test "$rc" = 0 || rc_all=1
done
"$PYTHON" - "$N" "$OUT" <<'PY'
import json, sys
from pathlib import Path
n, base = Path(sys.argv[1]), Path(sys.argv[2])
for b in (16, 32):
    p = n / f"jobs/llama-b{b}-n1024/results.json"
    if not p.exists(): print(b, "no results"); continue
    r = json.load(open(p)); d = json.load(open(base / f"jobs/llama-b{b}-n1024/results.json"))
    print(f"llama b{b} n1024: passed {r['passed']}; rows {len(r['rows'])}; reference the hardware had to equal: {r['reference']}")
    for x, y in zip(r["rows"], d["rows"]):
        print(f"   {x['mode']:7s} cycles {x['cycles']} (default-kernel run {y['cycles']}); "
              f"stock simulator vs companion: {x['reference_bytes_different']} bytes, "
              f"{x['reference_kv_bytes_different']} cache bytes, {x['reference_logit_words_different']} logit words, "
              f"top-1 changed {x['reference_top1_different']}, max logit delta {x['reference_max_logit_delta']}; "
              f"hardware output == stock simulator: {x['output_data_sha256'] == x['stock_data_sha256']}")
PY
exit $rc_all
