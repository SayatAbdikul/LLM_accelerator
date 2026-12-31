#!/bin/bash
# Create the two detached worktrees and record the host, tools and versions.
set -euo pipefail
source "$(dirname "$0")/env.sh"
cd "$REPO"
git cat-file -e "$STOCK_REV^{commit}" && git cat-file -e "$CURRENT_REV^{commit}"
test -e "$SCRATCH/stock"   || git worktree add --detach "$SCRATCH/stock"   "$STOCK_REV"
test -e "$SCRATCH/current" || git worktree add --detach "$SCRATCH/current" "$CURRENT_REV"
test "$(git -C "$SCRATCH/stock" rev-parse HEAD)" = "$STOCK_REV"
test "$(git -C "$SCRATCH/current" rev-parse HEAD)" = "$CURRENT_REV"
test -z "$(git -C "$SCRATCH/stock" status --porcelain)" && test -z "$(git -C "$SCRATCH/current" status --porcelain)"
H="$PKG/host"
{ date -Is; uname -srm; . /etc/os-release; echo "$PRETTY_NAME"; lscpu | grep -E 'Model name|^CPU\(s\)|Thread|Core|Socket|max MHz'; free -b | head -3; df -B1 "$SCRATCH" "$PKG" | cat; uptime; } > "$H/host.txt" 2>&1
{ echo "verilator: $(command -v verilator)"; verilator --version; echo "make: $(make --version | head -1)"; echo "g++: $(g++ --version | head -1)"; echo "patch: $(patch --version | head -1)"; echo "git: $(git --version)"; echo "bash: $BASH_VERSION"; echo "python: $PYTHON"; "$PYTHON" - <<'PY'
import importlib, sys, platform
print("python", sys.version.replace("\n", " "), platform.machine())
for m in ("numpy", "torch", "safetensors", "tokenizers", "pytest", "scipy", "transformers"):
    try:
        print(f"{m} {importlib.import_module(m).__version__}")
    except Exception as e:
        print(f"{m} MISSING ({type(e).__name__})")
import numpy; numpy.show_config()
PY
} > "$H/tools.txt" 2>&1
{ echo "stock   $(git -C "$SCRATCH/stock" rev-parse HEAD)"; echo "current $(git -C "$SCRATCH/current" rev-parse HEAD)"; git worktree list; } > "$H/revisions.txt"
for t in sv2v sta openroad yosys iverilog docker; do printf '%s: %s\n' "$t" "$(command -v $t || echo MISSING)"; done > "$H/optional_tools.txt"
echo "setup done"
