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
size() { du -s -B1 --exclude='*.zip' "$1" | cut -f1; }
all=$(size "$PKG"); work=$(size "$PKG/work")
total=$((all + PRIOR_BYTES))
test "$total" -lt 8000000000
# earlier evidence: every file of the variable-attention results as recorded before this run started, its ZIP, and
# the check sums of the other earlier packages
(cd "$EARLIER" && sha256sum -c --quiet "$PKG/host/earlier_varattn_before.sha256") && earlier="unchanged ($(wc -l < "$PKG/host/earlier_varattn_before.sha256") files)"
zip=$(sha256sum "$EARLIER/taccel_varattn_gpt2_124m_20261231.zip" | cut -d' ' -f1)
test "$zip" = cdf1ee6d9db03f66b7890f5551e988b913283ac2a85699106fb62b37e536a999
now=$(find "$EARLIER" -type f ! -name '*.zip' | wc -l)
test "$now" = "$(wc -l < "$PKG/host/earlier_varattn_before.sha256")"
others=""
for d in "$ARCHIVE" "$(dirname "$ARCHIVE")/taccel_pc_results_20261231_sim124m" "$(dirname "$ARCHIVE")/taccel_pc_results_20261231_section5"; do
    (cd "$d" && sha256sum -c --quiet SHA256SUMS) && others="$others $(basename "$d" | sed 's/taccel_pc_results_//'):ok"
done
{
echo "main checkout: branch $branch, HEAD $head, $changed changed files, $trees worktree (the scratch worktree was removed with git worktree remove, then git worktree prune)"
echo "origin/main, fetched only and not merged: $upstream"
echo "nothing committed or pushed by this run: local main is where it was before the fetch"
echo "scratch folder of this experiment: emptied ($files files left)"
echo "results folder without the ZIP: $all bytes allocated (du -s -B1); of that work $work"
echo "with the $PRIOR_BYTES bytes of the earlier experiments: $total of 8000000000"
echo "earlier variable-attention results: $earlier; its ZIP sha256 $zip as before"
echo "earlier packages, SHA256SUMS verified:$others"
} > "$PKG/host/final_state.txt"
cat "$PKG/host/final_state.txt"
