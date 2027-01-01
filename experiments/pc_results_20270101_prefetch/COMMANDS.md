# Exact commands

Machine paths are replaced by placeholders (`<repo>`, `<scratch>`, `<tree>` for the detached worktree of the
commit under test, `<results>`, `<varattn-results>`, `<pc-results-20261230>`, `<python>`); `scripts/env.sh`
defines them. Every heavy job ran under `scripts/sup.py`, one at a time: it pins the job to one idle performance
core, samples memory and disk, stops the job at 8,000,000,000 bytes (all experiments on the PC counted) and
writes `resources/runs/<job>.json` and `resources/logs/<job>.log`.

## Stage scripts, in the order they ran

| Script | What it does |
|---|---|
| `scripts/00_setup.sh` | check that the fetched `origin/main` is the commit under test, add one detached worktree at it, record trees and unchanged areas |
| `scripts/01_weights.sh` | download the public GPT-2 124M weights (pinned revision), convert to the pinned checkpoint, verify its SHA-256 |
| `scripts/02_build.sh` | build the 1 GiB vector simulator from the worktree (`GEMV_ENABLE` explicitly on, assertions, fetch buffer, synthesizable helper and SFU), one build worker |
| `scripts/02b_runner_identity.sh` | write `setup/runner.txt` again with the complete Verilator argument list (the first listing missed the first argument; no rebuild) |
| `scripts/04_replay_earlier.py` | first hardware run: the earlier validation's kept 64-key serial image directly on the new simulator |
| `scripts/05_repo_tests.sh` | the commit's own vector and key-prefetch tests against this simulator, the reference manifest, the assertion scenarios and canary |
| `scripts/10_model.sh`, `10b_model_check.sh` | the archived driver's model setup in the new tree, compared with the kept record; copy of the software history and the data address record |
| `scripts/06_selftest_tiny.sh` | wrapper and verifier end to end on the driver's small synthetic model, with three negative controls |
| `scripts/07_host.sh` | tool versions, revisions and identities |
| `scripts/20_prepare.sh` | compile the serial, prefetch and stock plans through the wrapper; compare the serial and stock plans with the earlier ones |
| `scripts/30_block.sh` | one block of one schedule on the hardware through the wrapper |
| `scripts/31_verify.sh` | the driver's summary, then `wrapper/kp_verify.py` |
| `scripts/40_chain.sh` | the whole comparison, one job at a time: blocks 1, 3 (early verification), 2, 0 for both schedules, stock block 0, verification |
| `scripts/35_simulator_memory.py`, `36_memory_table.py` | simulator peak memory per run, sampled from outside, and its table |
| `scripts/90_final_state.sh` | state of the checkout, scratch, storage and earlier results after the cleanup |
| `scripts/80_report.py`, `81_commands.py`, `70_package.py` | this report, this file, the package and its ZIP |

## Supervised jobs

### `01_weights` (exit 0, 27.9 s, started 2027-01-01T15:03:20+0500)

Working directory: `<results>`

```
bash scripts/01_weights.sh
```

### `02_build` (exit 0, 62.8 s, started 2027-01-01T15:03:49+0500)

Working directory: `<results>`

```
bash scripts/02_build.sh
```

### `04_replay_earlier` (exit 0, 237.1 s, started 2027-01-01T15:05:59+0500)

Working directory: `<results>`

```
<python> -I -B scripts/04_replay_earlier.py <varattn-results>/kept_replay/b16_variable_p63 <scratch>/build/run_program_synth/Vtaccel_top <results>/replay_earlier <scratch>/replay
```

### `05_repo_tests` (exit 0, 70.9 s, started 2027-01-01T15:12:44+0500)

Working directory: `<results>`

```
bash scripts/05_repo_tests.sh
```

### `10_model` (exit 1, 12.1 s, started 2027-01-01T15:14:27+0500)

Working directory: `<results>`

```
bash scripts/10_model.sh
```

### `10b_model_check` (exit 0, 0.5 s, started 2027-01-01T15:15:04+0500)

Working directory: `<results>`

```
bash scripts/10b_model_check.sh
```

### `06_selftest_tiny` (exit 0, 27.8 s, started 2027-01-01T15:15:10+0500)

Working directory: `<results>`

```
bash scripts/06_selftest_tiny.sh
```

### `11_prepare_plans` (exit 0, 48.0 s, started 2027-01-01T15:15:55+0500)

Working directory: `<results>`

```
bash scripts/20_prepare.sh
```

### `20_block1_variable` (exit 0, 498.0 s, started 2027-01-01T15:16:44+0500)

Working directory: `<tree>`

```
<python> -B <results>/wrapper/kp.py -- run --work <results>/work --model gpt2 --stock-src <tree> --pilot-src <tree> --fixtures <tree>/software/tests/fixtures/generated --streams <tree>/experiments/pc_results_20261230/section4/streams.json --batch 16 --variant variable --block 1 --runner <scratch>/build/run_program_synth/Vtaccel_top
```

### `21_block1_prefetch` (exit 0, 506.3 s, started 2027-01-01T15:25:03+0500)

Working directory: `<tree>`

```
<python> -B <results>/wrapper/kp.py -- run --work <results>/work --model gpt2 --stock-src <tree> --pilot-src <tree> --fixtures <tree>/software/tests/fixtures/generated --streams <tree>/experiments/pc_results_20261230/section4/streams.json --batch 16 --variant prefetch --block 1 --runner <scratch>/build/run_program_synth/Vtaccel_top
```

### `22_block3_variable` (exit 0, 803.3 s, started 2027-01-01T15:33:31+0500)

Working directory: `<tree>`

```
<python> -B <results>/wrapper/kp.py -- run --work <results>/work --model gpt2 --stock-src <tree> --pilot-src <tree> --fixtures <tree>/software/tests/fixtures/generated --streams <tree>/experiments/pc_results_20261230/section4/streams.json --batch 16 --variant variable --block 3 --runner <scratch>/build/run_program_synth/Vtaccel_top
```

### `23_block3_prefetch` (exit 0, 712.0 s, started 2027-01-01T15:46:55+0500)

Working directory: `<tree>`

```
<python> -B <results>/wrapper/kp.py -- run --work <results>/work --model gpt2 --stock-src <tree> --pilot-src <tree> --fixtures <tree>/software/tests/fixtures/generated --streams <tree>/experiments/pc_results_20261230/section4/streams.json --batch 16 --variant prefetch --block 3 --runner <scratch>/build/run_program_synth/Vtaccel_top
```

### `24b_early_verify` (exit 1, 9.1 s, started 2027-01-01T15:58:48+0500)

Working directory: `<results>`

```
bash scripts/31_verify.sh early_blocks_1_3
```

### `24_block2_variable` (exit 0, 623.0 s, started 2027-01-01T15:58:58+0500)

Working directory: `<tree>`

```
<python> -B <results>/wrapper/kp.py -- run --work <results>/work --model gpt2 --stock-src <tree> --pilot-src <tree> --fixtures <tree>/software/tests/fixtures/generated --streams <tree>/experiments/pc_results_20261230/section4/streams.json --batch 16 --variant variable --block 2 --runner <scratch>/build/run_program_synth/Vtaccel_top
```

### `25_block2_prefetch` (exit 0, 694.6 s, started 2027-01-01T16:09:22+0500)

Working directory: `<tree>`

```
<python> -B <results>/wrapper/kp.py -- run --work <results>/work --model gpt2 --stock-src <tree> --pilot-src <tree> --fixtures <tree>/software/tests/fixtures/generated --streams <tree>/experiments/pc_results_20261230/section4/streams.json --batch 16 --variant prefetch --block 2 --runner <scratch>/build/run_program_synth/Vtaccel_top
```

### `26_block0_variable` (exit 0, 1,004.8 s, started 2027-01-01T16:20:58+0500)

Working directory: `<tree>`

```
<python> -B <results>/wrapper/kp.py -- run --work <results>/work --model gpt2 --stock-src <tree> --pilot-src <tree> --fixtures <tree>/software/tests/fixtures/generated --streams <tree>/experiments/pc_results_20261230/section4/streams.json --batch 16 --variant variable --block 0 --runner <scratch>/build/run_program_synth/Vtaccel_top
```

### `27_block0_prefetch` (exit 0, 884.0 s, started 2027-01-01T16:37:44+0500)

Working directory: `<tree>`

```
<python> -B <results>/wrapper/kp.py -- run --work <results>/work --model gpt2 --stock-src <tree> --pilot-src <tree> --fixtures <tree>/software/tests/fixtures/generated --streams <tree>/experiments/pc_results_20261230/section4/streams.json --batch 16 --variant prefetch --block 0 --runner <scratch>/build/run_program_synth/Vtaccel_top
```

### `28_block0_array_on` (exit 0, 1,264.2 s, started 2027-01-01T16:52:29+0500)

Working directory: `<tree>`

```
<python> -B <results>/wrapper/kp.py -- run --work <results>/work --model gpt2 --stock-src <tree> --pilot-src <tree> --fixtures <tree>/software/tests/fixtures/generated --streams <tree>/experiments/pc_results_20261230/section4/streams.json --batch 16 --variant array --block 0 --runner <scratch>/build/run_program_synth/Vtaccel_top --runner-role on
```

### `29_verify` (exit 0, 21.2 s, started 2027-01-01T17:13:34+0500)

Working directory: `<results>`

```
bash scripts/31_verify.sh final
```

### `30_reverify_from_records` (exit 0, 18.4 s, started 2027-01-01T17:16:48+0500)

Working directory: `<results>`

```
<python> -I -B wrapper/kp_verify.py --work work --earlier <varattn-results>/work --memory work/final/simulator_memory.json --runner-sha256 276076f6a5115f7c8a88433adefa1e49e2ed611dc81c7ead72c10c780e3bf326 --out <scratch>/reverify
```

## Steps outside the supervisor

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
