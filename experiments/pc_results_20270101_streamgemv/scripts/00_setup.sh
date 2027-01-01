#!/bin/bash
# Scratch and one detached worktree at the commit under test.  The checkout was pulled to that commit before this
# run (fast-forward); its files are not changed here.  Records what the commit changes against the tree the
# key-prefetch validation ran on.
set -euo pipefail
source "$(dirname "$0")/env.sh"
O="$PKG/setup"
cd "$REPO"
test "$(git rev-parse origin/main)" = "$REV"
test "$(git rev-parse HEAD)" = "$REV"
test -z "$(git status --porcelain)"
git merge-base --is-ancestor "$EARLIER_REV" "$REV"
test ! -e "$SRC"
git worktree add --detach "$SRC" "$REV" >/dev/null
cd "$SRC"
test "$(git rev-parse HEAD)" = "$REV"; test -z "$(git status --porcelain)"
{
echo "commit under test: $REV"
git log -1 --format='subject: %s%ncommitter date: %cI' "$REV"
echo "tree: $(git rev-parse "$REV^{tree}")"
echo "rtl tree: $(git rev-parse "$REV:rtl")   (key-prefetch validation, $EARLIER_REV: $(git rev-parse "$EARLIER_REV:rtl"))"
echo "software tree: $(git rev-parse "$REV:software")   (earlier: $(git rev-parse "$EARLIER_REV:software"))"
echo "origin/main: $(git -C "$REPO" rev-parse origin/main)"
echo "checkout: branch $(git -C "$REPO" rev-parse --abbrev-ref HEAD) at $(git -C "$REPO" rev-parse HEAD), clean"
echo
echo "files changed between the key-prefetch validation's tree and the commit under test, outside experiments/pc_results_*:"
git diff --stat=120 "$EARLIER_REV" "$REV" -- . ':(exclude)experiments/pc_results_20270101_prefetch'
echo
echo "unchanged between the two (git diff --quiet):"
for f in software/taccel/golden_model software/taccel/isa software/taccel/assembler software/taccel/runtime \
         software/taccel/golden_model/simulator.py software/taccel/golden_model/sfu.py \
         software/taccel/compiler/variable_attention.py software/taccel/compiler/w8a16_emit/packed_attn.py \
         software/tests/fixtures/generated software/tools/check_reference_manifest.py \
         software/tools/w8a16_quality_gate.py software/tools/convert_hf_gpt2_to_nanogpt.py software/tools/rtl_cosim.py \
         experiments/pc_results_20261230 experiments/attention rtl/verilator/Makefile rtl/common/src/dma_engine.sv \
         rtl/common/src/systolic rtl/common/src/gemv_controller.svh rtl/common/src/memory; do
    if [ ! -e "$f" ]; then echo "  --   $f (no such path)"; elif git diff --quiet "$EARLIER_REV" "$REV" -- "$f"; then echo "  yes  $f"; else echo "  NO   $f"; fi
done
echo
echo "driver: $(sha256sum "$SECTION4/driver/s4.py" | cut -d' ' -f1)"
echo "streams: $(sha256sum "$SECTION4/streams.json" | cut -d' ' -f1)"
echo "archived table: $(sha256sum "$SECTION4/summary/steps.csv" | cut -d' ' -f1)"
} | tee "$O/source.txt"
git -C "$REPO" worktree list | sed "s#$SCRATCH#<scratch>#g; s#$REPO#<checkout>#g"
du -s -B1 "$SCRATCH" | cut -f1
