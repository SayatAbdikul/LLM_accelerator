#!/bin/bash
# The state left on the PC after the cleanup, written before the last report and ZIP are made: the main checkout,
# its worktrees, the scratch folder, the size of the results folder and the earlier results (no host name, user
# name or paths).
set -euo pipefail
source "$(dirname "$0")/env.sh"
cd "$REPO"
head=$(git rev-parse HEAD); branch=$(git branch --show-current); changed=$(git status --porcelain | wc -l)
trees=$(git worktree list | wc -l); upstream=$(git rev-parse origin/main)
test "$head" = "$LOCAL_MAIN" && test "$branch" = main && test "$changed" = 0 && test "$trees" = 1 && test "$upstream" = "$REV"
# env.sh creates the empty folder for temporary files again each time it is read, so count files, not folders
files=$(find "$SCRATCH" -type f 2>/dev/null | wc -l)
test "$files" = 0
size() { du -s -B1 "$@" | cut -f1; }
all=$(size --exclude='*.zip' "$PKG"); kept=$(size "$PKG/kept_replay"); work=$(size "$PKG/work"); work4=$(size "$PKG/work_i4")
zipb=$(find "$PKG" -maxdepth 1 -name '*.zip' -printf '%s\n' | paste -sd+ | bc); zipb=${zipb:-0}
ignored=$(git status --porcelain --ignored | awk '$1 == "!!" {print $2}' | xargs -r du -s -B1 -c | tail -1 | cut -f1); ignored=${ignored:-0}
total=$((all + PRIOR_BYTES))
test "$total" -lt 8000000000
# earlier evidence: every file of the two large earlier results as recorded before this run started, and the
# check sums of the other earlier packages
(cd "$VARATTN" && sha256sum -c --quiet "$PKG/host/earlier_varattn_before.sha256")
test "$(find "$VARATTN" -type f | wc -l)" = "$(wc -l < "$PKG/host/earlier_varattn_before.sha256")"
(cd "$EARLIER" && sha256sum -c --quiet "$PKG/host/earlier_prefetch_before.sha256")
test "$(find "$EARLIER" -type f | wc -l)" = "$(wc -l < "$PKG/host/earlier_prefetch_before.sha256")"
others=""
for d in "$ARCHIVE" "$(dirname "$ARCHIVE")/taccel_pc_results_20261231_sim124m" "$(dirname "$ARCHIVE")/taccel_pc_results_20261231_section5"; do
    (cd "$d" && sha256sum -c --quiet SHA256SUMS) && others="$others $(basename "$d" | sed 's/taccel_pc_results_//'):ok"
done
{
echo "main checkout: branch $branch, HEAD $head, $changed changed files, $trees worktree (the scratch worktree was removed with git worktree remove, then git worktree prune)"
echo "origin/main: $upstream (local main was fast-forwarded to it before the run; nothing was committed or pushed by this run)"
echo "ignored files in the checkout: $ignored bytes (6078464 before this run)"
echo "scratch folder of this experiment: emptied ($files files left)"
echo "results folder without the ZIP: $all bytes allocated (du -s -B1); of that the kept paired replay $kept, the record folders $work and $work4"
echo "with the $PRIOR_BYTES bytes of the earlier experiments: $total of 8000000000 (the package ZIP is written after this record and adds its own size; $zipb bytes of ZIP present now)"
echo "earlier variable-attention results: unchanged ($(wc -l < "$PKG/host/earlier_varattn_before.sha256") files, its ZIP among them)"
echo "earlier key-prefetch results: unchanged ($(wc -l < "$PKG/host/earlier_prefetch_before.sha256") files, its ZIP among them)"
echo "earlier packages, SHA256SUMS verified:$others"
} > "$PKG/host/final_state.txt"
cat "$PKG/host/final_state.txt"
