#!/bin/bash
# Section 4: make the disposable patched source copy (experiments/attention/run.py prepare), check the patch was
# applied exactly, and check that the copy's golden simulator, ISA, assembler and runtime equal the unpatched tree's.
# GNU patch 2.7.6 rejects one hunk of pilot.patch (section3/attempt1/README.txt), so the exact stand-in is first on PATH.
set -euo pipefail
source "$(dirname "$0")/04_env.sh"
cd "$STOCK_SRC"
test "$(git rev-parse HEAD)" = "$CURRENT_REV"
test ! -e "$S4_PILOT"
PATH="$PKG/scripts/patch_shim:$PATH" "$PYTHON" -B experiments/attention/run.py prepare "$S4_PILOT"
( cd "$PILOT_SRC" && for f in $(grep '^+++ b/' "$STOCK_SRC/experiments/attention/pilot.patch" | cut -c7-); do
      diff -u "$STOCK_SRC/$f" "$f" || true; done ) > "$S4_PILOT/applied.diff"
diff <(grep '^[-+]' "$STOCK_SRC/experiments/attention/pilot.patch" | grep -v '^--- \|^+++ ') \
     <(grep '^[-+]' "$S4_PILOT/applied.diff" | grep -v '^--- \|^+++ ')
find "$S4_PILOT" -name '*.rej' -o -name '*.orig' | grep . && exit 1
echo "patch applied exactly: $(grep -c '^[-+]' "$S4_PILOT/applied.diff") changed lines incl. headers"
s4 stock frozen --work "$S4/check" > "$S4_PILOT/frozen_identity.json"; cat "$S4_PILOT/frozen_identity.json"
test -z "$(git status --porcelain)"
echo "pilot copy ready: $PILOT_SRC"
