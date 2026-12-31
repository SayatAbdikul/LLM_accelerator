#!/bin/bash
# Section 1 for one revision (argument: stock | current): link the pinned checkpoint, build the 1 GiB runner,
# run the opt-in GPT-2 124M co-simulation test exactly as given, and require one executed pass (no skip).
set -euo pipefail
source "$(dirname "$0")/env.sh"
tree=$1
case "$tree" in stock) want=$STOCK_REV ;; current) want=$CURRENT_REV ;; *) exit 2 ;; esac
cd "$SCRATCH/$tree"
test "$(git rev-parse HEAD)" = "$want"
P="$SCRATCH/gpt2_converted_nanogpt.pt"
pin=$("$PYTHON" -c "import json,sys; print(json.load(open(sys.argv[1]))['checkpoint_sha256'])" "$D/gpt2_converted_nanogpt.pt.json")
test "$(sha256sum "$P" | cut -d' ' -f1)" = "$pin"
test ! -e "$D/gpt2_converted_nanogpt.pt"; ln -s "$P" "$D/gpt2_converted_nanogpt.pt"
test ! -e rtl/verilator/build
make -C rtl/verilator -j1 run_program_synth DRAM_SIZE_124M=1073741824
sha256sum rtl/verilator/build/run_program_synth/Vtaccel_top
mkdir -p "$PKG/section1"
O="$PKG/section1/124m_$tree.pytest.txt"; test ! -e "$O"
start=$(date +%s)
set +e
PYTEST_124M=1 "$PYTHON" -m pytest -s -rs -p no:cacheprovider -m rtl \
    software/tests/test_compare_rtl_golden.py::test_rtl_cosim_gpt2_124m_logits_metric 2>&1 | tee "$O"
rc=${PIPESTATUS[0]}
set -e
echo "pytest exit code: $rc; test wall seconds: $(( $(date +%s) - start ))"
sed -n '/==== #109 GPT-2 124M FIRST MEASUREMENT ====/,/==== paste into/p' "$O" > "$PKG/section1/124m_$tree.measurement.txt"
test "$rc" = 0
# judge only pytest's final summary line (the test prints JSON that may contain any word)
last=$(grep -E '^=+ .* in [0-9.]+s( \([0-9:]+\))? =+$' "$O" | tail -1)
echo "pytest summary line: $last"
echo "$last" | grep -Eq '^=+ 1 passed(, [0-9]+ warnings?)? in '
! echo "$last" | grep -Eqi 'skipped|deselected|xfail|xpass|failed|error'
test -z "$(git status --porcelain)"
echo "one executed pass on $tree ($want)"
