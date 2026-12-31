#!/usr/bin/env python3
"""Writes COMMANDS.md: the stage scripts in the order they ran and the exact command line of every supervised job,
taken from the supervisor's run records.  usage: 81_commands.py RESULTS_FOLDER"""
import json
import shlex
import sys
from pathlib import Path

pkg = Path(sys.argv[1])
runs = sorted((json.loads(p.read_text()) for p in (pkg / "runs").glob("*.json")), key=lambda r: r["started"])
L = ["# Exact commands", "",
     "Machine paths are replaced by placeholders (`<repo>`, `<scratch>`, `<results>`, `<pinned-tree>`,",
     "`<patched-tree>`, `<pc-results-20261230>`, `<sim124m-results>`, `<python>`); `scripts/env.sh` defines them.",
     "Every heavy job ran under `scripts/sup.py`, which pins it to one idle performance core, samples memory and",
     "disk, enforces the 8,000,000,000-byte limit and writes `resources/runs/<job>.json` and",
     "`resources/logs/<job>.log`.", "",
     "## Stage scripts, in the order they ran", "",
     "| Script | What it does |", "|---|---|",
     "| `scripts/00_setup.sh` | fetch, two detached worktrees at `c4eb083`, write the patch from `c4eb083..ba01f95`, the first lines of the prescribed command block (digest check, `git apply --check`, `git apply`, `git diff --check`, file test), tree comparison with the upstream commit |",
     "| `scripts/01_weights.sh` | download the public GPT-2 124M weights, convert to the pinned checkpoint, verify its SHA-256 |",
     "| `scripts/02_build.sh` | build the 1 GiB vector runner (`GEMV_ENABLE` explicitly on, assertions, fetch buffer, synthesizable helper and SFU), one build worker |",
     "| `scripts/05_command_block.sh` | the rest of the prescribed command block: reference manifest check and the two pytest modules |",
     "| `scripts/06_selftest_tiny.sh` | wrapper and verifier end to end on the driver's small synthetic model, with a negative control |",
     "| `scripts/07_host.sh` | tool versions, revisions and identities |",
     "| `scripts/10_pinned_software.sh` | pinned, clean tree with the committed harness: quality-gate export, model setup and its check, vector plan, data address, batch-16 software history with negative control (software only) |",
     "| `scripts/20_prepare.sh` | experiment work folder: link the verified model and software history, copy the original data address record, compile the fixed, variable and stock plans through the wrapper |",
     "| `scripts/30_block.sh` | one block of one schedule on the hardware through the wrapper |",
     "| `scripts/31_verify.sh` | the driver's summary, then `wrapper/va_verify.py` |",
     "| `scripts/40_chain.sh` | the whole comparison, one job at a time: block 1, 3, 2, 0 for both schedules, stock block 0, verification |",
     "| `scripts/50_replay_kept.py` | second run of the one kept program image, directly on the runner |",
     "| `scripts/60_previous.py` | checks and summary of the earlier simulator-test reports |",
     "| `scripts/80_report.py`, `81_commands.py`, `70_package.py` | this report, this file, the package and its ZIP |",
     "", "## Supervised jobs", ""]
for r in runs:
    cmd = " ".join(shlex.quote(a) for a in r["argv"])
    L += [f"### `{r['name']}` (exit {r['exit_code']}, {r['wall_seconds']:,.1f} s, started {r['started']})", "",
          f"Working directory: `{r['cwd']}`", "", "```", cmd, "```", ""]
L += r"""## Steps outside the supervisor

Light steps and detached launches, run from the results folder after `source scripts/env.sh`. They are written
here with the variables of `scripts/env.sh`; deletions were typed with the literal paths.

```
bash scripts/00_setup.sh                       # log: setup/command_block_1.log
(setsid nohup bash scripts/10_pinned_software.sh > logs/10_pinned_software.chain.log 2>&1 &)        # jobs 03, 04
python3 -I -B scripts/60_previous.py "$PREVIOUS" previous "$(sha256sum "$RUNNER" | cut -d' ' -f1)"
bash scripts/07_host.sh
setsid nohup bash scripts/39_after_pinned.sh <pid of the pinned chain> > logs/40_chain.log 2>&1 < /dev/null &   # then scripts/40_chain.sh: jobs 11, 20 to 29
setsid nohup bash scripts/45_after_chain.sh <pid of the chain> > logs/45_after_chain.log 2>&1 < /dev/null &     # job 45
setsid nohup python3 -I -B scripts/35_simulator_memory.py "$RUNNER" "$PKG/logs/simulator_memory.jsonl" "$PKG/logs/simulator_memory.stop" > logs/35_simulator_memory.log 2>&1 < /dev/null &
touch logs/simulator_memory.stop               # after the last simulator run
```

The memory sampler was started after block 1 had run, so block 1 has the supervisor's per-job figure instead.

## After the runs

```
# the check labels of wrapper/va_verify.py were reworded as positive statements (no change of logic; the earlier
# file is wrapper_versions/va_verify.b5b88e6bbc55d175.py); verification and self-test repeated: jobs 29b, 06d
bash scripts/07_host.sh
# kept replay, stored outputs and records moved from scratch into the results folder
mkdir kept_replay work
mv "$EXP/keep/b16_variable_p63" kept_replay/b16_variable_p63
mv "$EXP/keep/b16_variable_p63_again" kept_replay/b16_variable_p63_second_run
cp -p "$RUNNER" kept_replay/Vtaccel_top
for d in plan steps attempts observed ref_b16 final final2 early_block1 summary keep_record.json; do mv "$EXP/$d" "work/$d"; done
mkdir work/model work/adapter
cp "$EXP/model/check_setup.json" "$EXP/model/scales.json" "$EXP/model/setup.json" work/model/
cp "$EXP"/adapter/*.py work/adapter/
# verifier repeated on the moved folder: job 29c (same output, byte for byte)
mkdir patch pinned_checks pinned_checks/quality pinned_checks/plan
cp -p "$PATCH" patch/variable-attention.as-applied.patch
cp -p "$PINWORK/replay_software.json" "$PINWORK/vector_software.json" pinned_checks/
cp -p "$PINWORK"/quality/*.json pinned_checks/quality/
cp -p "$PINWORK"/s4/plan/*.json pinned_checks/plan/
# cleanup of reproducible scratch
(cd "$PATCHED" && sha256sum -c --quiet "$PKG/setup/patched_files.sha256")
git -C "$REPO" worktree remove --force "$PATCHED"
git -C "$REPO" worktree remove --force "$PINNED"
git -C "$REPO" worktree prune
rm -rf "$SCRATCH"
bash scripts/90_final_state.sh                 # writes host/final_state.txt
# report, this file and the package, from the results folder
export EXP="$PKG/work" PINWORK="$PKG/pinned_checks" PATCH="$PKG/patch/variable-attention.as-applied.patch"
python3 -I -B scripts/80_report.py "$PKG" "$EXP/final2/verify" "$EXP/keep_record.json"
python3 -I -B scripts/81_commands.py "$PKG"
python3 -I -B scripts/70_package.py "$EXP/final2/verify" "$EXP/final2/summary" "$EXP/early_block1/verify"
rm -rf "$SCRATCH"                              # the staging folder of the package
```

## Repeating on the PC

From the results folder; neither needs the worktrees, the model or the checkpoint.

```
# the comparison, from the stored outputs (about 15 s, 6 GiB of memory)
<python> -I -B wrapper/va_verify.py --work work \
    --archive-table <repo>/experiments/pc_results_20261230/section4/summary/steps.csv \
    --archive-records <pc-results-20261230>/section4/records \
    --memory work/final2/simulator_memory.json --out <new folder>
# the kept program image once more on the runner (about 4 minutes, 645 MiB)
python3 -I -B scripts/50_replay_kept.py kept_replay/b16_variable_p63 kept_replay/Vtaccel_top kept_replay/rerun.json
```
""".splitlines()
(pkg / "COMMANDS.md").write_text("\n".join(L) + "\n")
print("COMMANDS.md:", len(runs), "jobs")
