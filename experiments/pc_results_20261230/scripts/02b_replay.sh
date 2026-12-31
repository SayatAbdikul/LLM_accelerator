#!/bin/bash
# Section 2, three-step RTL replay. Runs only after a passed software gate and a storage check
# computed from the export manifest. Tool defaults, thresholds and the 1,200 s step timeout are untouched.
set -euo pipefail
source "$(dirname "$0")/env.sh"
cd "$SCRATCH/current"
export PYTHONPATH="$PWD/software"
test "$(git rev-parse HEAD)" = "$CURRENT_REV"
RUNNER=rtl/verilator/build/run_program_synth/Vtaccel_top
test -x "$RUNNER"; test ! -e "$SCRATCH/rtl-replay"
"$PYTHON" - "$SCRATCH/quality" "$SCRATCH" "$PKG" <<'PY'
import json, shutil, subprocess, sys
from pathlib import Path
q, scratch, pkg = map(Path, sys.argv[1:4])
r = json.load(open(q / "report.json"))
assert r["passed"] is True and r["status"] == "passed" and r["exit_code"] == 0, "software gate not passed"
m = json.load(open(q / "rtl_export/manifest.json"))
steps = m["steps_requested"]
per_step = m["required_dram_bytes"] - m["data_base"]          # static data image incl. the KV region
# Each step retains step_NNN.program.bin (that step's instructions + the full data image) and step_NNN.data.raw
# (full dump): w8a16_rtl_quality_gate.py lines 262-272. The first attempt (run 02b_replay) refused to start because
# this estimate also counted static_data.bin and the three golden cache files once per step, which the tool does
# not copy. The limit is unchanged.
programs = sum(p.stat().st_size for p in (q / "rtl_export").glob("step_*.program.bin"))
estimate = steps * (2 * per_step) + programs + 64 * 1024 * 1024
used = sum(int(subprocess.check_output(["du", "-s", "-B1", str(p)]).split()[0]) for p in (scratch, pkg)) + 5617730
free = shutil.disk_usage(scratch).free
print(f"replay estimate {estimate:,} bytes ({steps} steps, 2 x {per_step:,} each); counted now {used:,}; "
      f"after {used + estimate:,}; plan limit 8,000,000,000; filesystem free {free:,}")
assert used + estimate < 8_000_000_000, "replay would exceed the plan limit"
assert free - estimate > 8 * 1024**3, "replay would leave less than 8 GiB free"
PY
"$PYTHON" software/tools/w8a16_rtl_quality_gate.py \
  --quality "$SCRATCH/quality" --runner "$RUNNER" --out "$SCRATCH/rtl-replay"
