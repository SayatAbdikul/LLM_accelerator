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
     "Machine paths are replaced by placeholders (`<repo>`, `<scratch>`, `<tree>` for the detached worktree of the",
     "commit under test, `<results>`, `<varattn-results>`, `<pc-results-20261230>`, `<python>`); `scripts/env.sh`",
     "defines them. Every heavy job ran under `scripts/sup.py`, one at a time: it pins the job to one idle performance",
     "core, samples memory and disk, stops the job at 8,000,000,000 bytes (all experiments on the PC counted) and",
     "writes `resources/runs/<job>.json` and `resources/logs/<job>.log`.", "",
     "## Stage scripts, in the order they ran", "",
     "| Script | What it does |", "|---|---|",
     "| `scripts/00_setup.sh` | check that the fetched `origin/main` is the commit under test, add one detached worktree at it, record trees and unchanged areas |",
     "| `scripts/01_weights.sh` | download the public GPT-2 124M weights (pinned revision), convert to the pinned checkpoint, verify its SHA-256 |",
     "| `scripts/02_build.sh` | build the 1 GiB vector simulator from the worktree (`GEMV_ENABLE` explicitly on, assertions, fetch buffer, synthesizable helper and SFU), one build worker |",
     "| `scripts/02b_runner_identity.sh` | write `setup/runner.txt` again with the complete Verilator argument list (the first listing missed the first argument; no rebuild) |",
     "| `scripts/04_replay_earlier.py` | first hardware run: the earlier validation's kept 64-key serial image directly on the new simulator |",
     "| `scripts/05_repo_tests.sh` | the commit's own vector and key-prefetch tests against this simulator, the reference manifest, the assertion scenarios and canary |",
     "| `scripts/10_model.sh`, `10b_model_check.sh` | the archived driver's model setup in the new tree, compared with the kept record; copy of the software history and the data address record |",
     "| `scripts/06_selftest_tiny.sh` | wrapper and verifier end to end on the driver's small synthetic model, with three negative controls |",
     "| `scripts/07_host.sh` | tool versions, revisions and identities |",
     "| `scripts/20_prepare.sh` | compile the serial, prefetch and stock plans through the wrapper; compare the serial and stock plans with the earlier ones |",
     "| `scripts/30_block.sh` | one block of one schedule on the hardware through the wrapper |",
     "| `scripts/31_verify.sh` | the driver's summary, then `wrapper/kp_verify.py` |",
     "| `scripts/40_chain.sh` | the whole comparison, one job at a time: blocks 1, 3 (early verification), 2, 0 for both schedules, stock block 0, verification |",
     "| `scripts/35_simulator_memory.py`, `36_memory_table.py` | simulator peak memory per run, sampled from outside, and its table |",
     "| `scripts/90_final_state.sh` | state of the checkout, scratch, storage and earlier results after the cleanup |",
     "| `scripts/80_report.py`, `81_commands.py`, `70_package.py` | this report, this file, the package and its ZIP |",
     "", "## Supervised jobs", ""]
for r in runs:
    cmd = " ".join(shlex.quote(a) for a in r["argv"])
    L += [f"### `{r['name']}` (exit {r['exit_code']}, {r['wall_seconds']:,.1f} s, started {r['started']})", "",
          f"Working directory: `{r['cwd']}`", "", "```", cmd, "```", ""]
L += r"""## Steps outside the supervisor

Light steps, run from the results folder after `source scripts/env.sh`. They are written here with the variables
of `scripts/env.sh`; deletions were typed with the literal paths.

```
git -C "$REPO" fetch origin --prune            # origin/main became the commit under test; local main was not moved
bash scripts/00_setup.sh                       # one detached worktree; writes setup/source.txt
bash scripts/02b_runner_identity.sh
bash scripts/07_host.sh                        # once before the chain and once after it
# memory sampler for the simulator runs of the chain, then the chain itself (jobs 11, 20 to 29)
python3 -I -B scripts/35_simulator_memory.py "$RUNNER" "$PKG/logs/simulator_memory.jsonl" "$SCRATCH/sampler.stop" > logs/sampler.log 2>&1 &
bash scripts/40_chain.sh > logs/40_chain.log 2>&1
touch "$SCRATCH/sampler.stop"                  # after the last simulator run
# assertion messages compiled into the simulator binary -> setup/runner_assertions.txt
strings -a "$RUNNER" | grep -c 'Assertion failed'
strings -a "$RUNNER" | grep 'Assertion failed' | grep -oE 'u_taccel_sva\.[A-Za-z0-9_]+' | sort -u
```

`10_model.sh` stopped at its own comparison on its first run (exit 1 in the job list): the comparison included the
folder the checkpoint lay in. The model it had written was not made again; `10b_model_check.sh` repeated the
comparison without that path and finished the stage.

## After the runs

```
# self-test records kept: its verification, the three rejected copies' comparisons, the driver's summary
mkdir selftest; cp -r "$SCRATCH/tinytest/verify" selftest/verify     # and negative_*/{comparison.json,verify.log}, summary, two plans
# cleanup of what can be made again
rm "$EXP/model/payload_ptq.pt"                 # rotated weights; digest in records/model/setup.json
rm -r "$EXP/tmp"
git -C "$REPO" worktree remove "$SRC"
git -C "$REPO" worktree prune
rm -rf "$SCRATCH"                              # simulator build, self-test work folder, temporary files
# job 30_reverify_from_records (above), then: cmp of its comparison.json and steps.csv with the final ones -> host/reverify.txt
rm -rf "$SCRATCH"                              # its output
bash scripts/90_final_state.sh                 # writes host/final_state.txt (run after the cleanup and again after job 30; the later one is kept)
# report, this file and the package, from the results folder
python3 -I -B scripts/80_report.py "$PKG" "$EXP/final/verify"
python3 -I -B scripts/81_commands.py "$PKG"
python3 -I -B scripts/70_package.py "$EXP/final/verify" "$EXP/final/summary" "$EXP/early_blocks_1_3"
rm -rf "$SCRATCH"                              # the staging folder of the package
```

## Repeating on the PC

From the results folder; it needs neither the worktree, the model nor the simulator. This is the command of job
`30_reverify_from_records` (18 s, 6.5 GiB of memory at its peak); its `comparison.json` and `steps.csv` were
byte-identical to the final ones.

```
<python> -I -B wrapper/kp_verify.py --work work --earlier <varattn-results>/work \
    --memory work/final/simulator_memory.json \
    --runner-sha256 276076f6a5115f7c8a88433adefa1e49e2ed611dc81c7ead72c10c780e3bf326 --out <new folder>
```

Running the model again needs the model setup (`scripts/01_weights.sh`, `10_model.sh`) and the simulator build
(`scripts/02_build.sh`) again: the rotated weights and the simulator were deleted after the runs.
""".splitlines()
(pkg / "COMMANDS.md").write_text("\n".join(L) + "\n")
print("COMMANDS.md:", len(runs), "jobs")
