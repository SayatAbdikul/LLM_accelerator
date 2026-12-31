#!/bin/bash
# Scratch, two detached worktrees at REV, the patch, and the first lines of the task's command block (digest check,
# apply, whitespace check).  The supplied variable-attention.patch is not on this PC: the patch applied here is the
# diff REV..UPSTREAM in the supplied patch's format, as the user chose; its digest is recorded and the pinned digest
# check is recorded as it comes out (it is expected to fail and is never edited to pass).
set -euo pipefail
source "$(dirname "$0")/env.sh"
O="$PKG/setup"; mkdir -p "$SCRATCH/patch"
cd "$REPO"
test "$(git rev-parse HEAD)" = "$REV"; test -z "$(git status --porcelain)"
test "$(git rev-parse origin/main)" = "$UPSTREAM"
git diff --quiet "$SIM_REV" "$REV" -- rtl software            # the committed harness changed neither
git worktree add --detach "$PINNED" "$REV" >/dev/null
git worktree add --detach "$PATCHED" "$REV" >/dev/null
git diff --full-index --binary "$REV" "$UPSTREAM" > "$PATCH"; chmod a-w "$PATCH"
{
echo "patch file used: diff $REV..$UPSTREAM (git diff --full-index --binary)"
echo "bytes: $(stat -c %s "$PATCH")"
echo "sha256: $(sha256sum "$PATCH" | cut -d' ' -f1)"
echo "pinned sha256 of the supplied variable-attention.patch: $PATCH_PIN"
} > "$O/patch_identity.txt"
cd "$PATCHED"
{
set +e
echo '$ test "$(git rev-parse HEAD)" = c4eb083b782fca8ddf11956154328b18c407e8ca'
test "$(git rev-parse HEAD)" = c4eb083b782fca8ddf11956154328b18c407e8ca; echo "exit $?"
echo '$ printf "%s  %s\n" 2ac7a9670ee6237d854a29dbf6f9edffed7ecdfd3fadd2d1ddca91b91d43f6c3 "$PATCH" | sha256sum -c -'
printf '%s  %s\n' 2ac7a9670ee6237d854a29dbf6f9edffed7ecdfd3fadd2d1ddca91b91d43f6c3 "$PATCH" | sha256sum -c - 2>&1 | sed "s#$SCRATCH#<scratch>#g"
echo "exit ${PIPESTATUS[1]}   (NOT VERIFIED: the supplied file is not on this PC; continuing with the diff of $UPSTREAM as the user chose)"
set -e
echo '$ git apply --check "$PATCH"'; git apply --check "$PATCH"; echo "exit 0"
echo '$ git apply "$PATCH"'; git apply "$PATCH"; echo "exit 0"
echo '$ git diff --check'; git diff --check; echo "exit 0"
echo '$ test -f software/taccel/compiler/variable_attention.py'; test -f software/taccel/compiler/variable_attention.py; echo "exit 0"
} 2>&1 | tee "$O/command_block_1.log"
# The patched tree against the upstream commit, file by file (tracked and new files), and what the patch leaves alone.
"$PYTHON" -I -B - "$PATCHED" "$REV" "$UPSTREAM" > "$O/patched_tree.json" <<'PY'
import hashlib, json, subprocess, sys
from pathlib import Path
tree, rev, up = sys.argv[1:4]
def git(*a): return subprocess.run(["git", "-C", tree, *a], capture_output=True, text=True, check=True).stdout
def blobs(commit): return {l.split("\t")[1]: l.split()[2] for l in git("ls-tree", "-r", commit).splitlines()}
old, new = blobs(rev), blobs(up)
changed = sorted(p for p in set(old) | set(new) if old.get(p) != new.get(p))
status = sorted(l[3:] for l in git("status", "--porcelain", "--untracked-files=all").splitlines())
work = {p: git("hash-object", p).strip() for p in changed}
frozen = ["rtl", "software/taccel/golden_model", "software/taccel/isa", "software/taccel/assembler",
          "software/tests/fixtures", "software/tools/check_reference_manifest.py", "experiments/pc_results_20261230",
          "experiments/simulator_124m"]
out = {"files_changed_by_upstream_commit": changed, "files_changed_in_patched_tree": status,
       "same_file_list": status == changed, "every_changed_file_equals_upstream_blob": all(work[p] == new[p] for p in changed),
       "upstream_tree": git("rev-parse", up + "^{tree}").strip(),
       "unchanged_areas": {f: subprocess.run(["git", "-C", tree, "diff", "--quiet", rev, "--", f]).returncode == 0
                           and not git("status", "--porcelain", "--", f) for f in frozen},
       "rtl_tree": git("rev-parse", rev + ":rtl").strip(), "rtl_tree_upstream": git("rev-parse", up + ":rtl").strip()}
print(json.dumps(out, indent=1))
assert out["same_file_list"] and out["every_changed_file_equals_upstream_blob"] and all(out["unchanged_areas"].values())
PY
test -z "$(git -C "$PINNED" status --porcelain)"
echo "worktrees ready; patched tree equals $UPSTREAM in all $(grep -c '^  "' "$O/patched_tree.json" || true) listed files"
git -C "$REPO" worktree list | sed "s#$SCRATCH#<scratch>#g; s#$REPO#<checkout>#g"
du -s -B1 "$SCRATCH" | cut -f1
