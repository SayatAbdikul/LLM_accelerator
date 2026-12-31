#!/bin/bash
# The state left on the PC after the cleanup, written before the last report and ZIP are made: the main checkout,
# its worktrees, the scratch folder and the size of the results folder (no host name, user name or paths).
set -euo pipefail
source "$(dirname "$0")/env.sh"
cd "$REPO"
head=$(git rev-parse HEAD); branch=$(git branch --show-current); changed=$(git status --porcelain | wc -l)
trees=$(git worktree list | wc -l); upstream=$(git rev-parse origin/main)
test "$head" = "$REV" && test "$branch" = main && test "$changed" = 0 && test "$trees" = 1
# env.sh creates the empty folder for temporary files again each time it is read, so count files, not folders
files=$(find "$SCRATCH" -type f 2>/dev/null | wc -l)
test "$files" = 0
scratch="emptied ($files files left)"
size() { du -s -B1 --exclude='*.zip' "$1" | cut -f1; }
all=$(size "$PKG"); kept=$(size "$PKG/kept_replay"); work=$(size "$PKG/work")
total=$((all + PRIOR_BYTES))
test "$total" -lt 8000000000
n() { printf "%d" "$1" | sed ':a;s/\B[0-9]\{3\}\>/,&/;ta'; }
{
echo "main checkout: branch $branch, HEAD $head, $changed changed files, $trees worktree (the two scratch worktrees were removed with git worktree remove --force, then git worktree prune)"
echo "origin/main, fetched only and not merged: $upstream"
echo "scratch folder of this experiment: $scratch"
echo "results folder without the ZIP: $all bytes allocated (du -s -B1); kept_replay $kept; work $work"
echo "with the $PRIOR_BYTES bytes of the earlier runs: $total of 8000000000"
echo "report: Final state: scratch emptied, both worktrees removed, the main checkout unchanged at \`${head:0:7}\` on \`$branch\` and clean (\`origin/main\` only fetched). The results folder holds $(n "$all") bytes without the ZIP (kept replay $(n "$kept"), stored outputs and records $(n "$work")); with the earlier $(n "$PRIOR_BYTES") bytes that is **$(n "$total") of 8,000,000,000**."
} > "$PKG/host/final_state.txt"
cat "$PKG/host/final_state.txt"
