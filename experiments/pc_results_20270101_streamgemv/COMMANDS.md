# Exact commands

Machine paths are replaced by placeholders in the packaged copy (`<repo>`, `<scratch>`, `<tree>` for the detached
worktree of the commit under test, `<results>`, `<pc-results-20261230>`, `<varattn-results>`,
`<prefetch-results>`, `<python>`); `scripts/env.sh` defines them. Every heavy job ran under `scripts/sup.py`, one at
a time: it pins the job to one idle performance core, samples memory and disk, stops the job at 8,000,000,000
bytes (all experiments of this project on the PC counted) and writes `runs/<job>.json` and `logs/<job>.log`.

## Stage scripts, in the order they ran

| Script | What it does |
|---|---|
| `scripts/00_setup.sh` | check that the pulled `origin/main` is the commit under test, add one detached worktree at it, record trees, checksums of the two earlier result folders and the storage in use before the start |
| `scripts/01_weights.sh` | download the public GPT-2 124M weights (pinned revision), convert to the pinned checkpoint, verify its SHA-256 |
| `scripts/02_build.sh` | build the simulator from the worktree: `run_program_synth`, 1 GiB simulated DRAM, `GEMV_ENABLE=1` and `STREAM_GEMV_ENABLE=1` given explicitly, assertions on, one build worker; record its identity |
| `scripts/02c_build_off.sh` | a second, 16 MiB build with the streaming unit at its default (off), used only by the repository's own test of the disabled unit |
| `scripts/05_repo_tests.sh` | the commit's own tests against these simulators: reference manifest, streaming tests, vector / compiler / contract tests, decode bench, assertion scenarios and canary |
| `scripts/06_selftest_tiny.sh`, `06b_selftest_verify.sh` | wrapper and verifier end to end on the driver's small synthetic model (both schedules, both memory speeds, stock program), then five negative controls |
| `scripts/04_replay_earlier.py` | the program image kept by the variable-attention validation, run directly on the new simulator and compared with the kept run |
| `scripts/10_model.sh` | the archived driver's model setup in the new tree (rotation, calibration), compared with the record kept by the key-prefetch validation; the checkpoint is deleted afterwards |
| `scripts/20_prepare.sh` | compile the baseline, streaming and stock plans at batch 1 through the wrapper with one data address; compare the stock plan with the first package's |
| `scripts/11_reference.sh` | the batch-1 software history (512 positions) with the stock program; compare its digests with the first package's record |
| `scripts/07_host.sh` | tool versions, revisions and identities |
| `scripts/40_chain.sh` | the whole comparison, one job at a time (see the jobs below) |
| `scripts/30_block.sh` | one block of one schedule on the hardware through the wrapper; the beat interval and the positions whose run files are kept are parameters |
| `scripts/31_verify.sh` | the driver's summary, the memory table, then `wrapper/sg_verify.py` |
| `scripts/35_simulator_memory.py`, `36_memory_table.py` | simulator peak memory per run, sampled from outside, and its table |
| `scripts/60_replay_kept.py` | both kept program images of position 511 run again from the kept folder on the kept simulator |
| `scripts/90_final_state.sh` | state of the checkout, scratch, storage and earlier results after the cleanup |
| `scripts/80_report.py`, `81_commands.py`, `70_package.py` | the report, this file, the package and its ZIP |

## Supervised jobs

### `01_weights` (exit 0, 26.7 s, started 2027-01-01T18:52:14+0500)

Working directory: `<results>`

```
bash scripts/01_weights.sh
```

### `02_build` (exit 0, 65.0 s, started 2027-01-01T18:52:55+0500)

Working directory: `<results>`

```
bash scripts/02_build.sh
```

### `03_build_off` (exit 0, 66.2 s, started 2027-01-01T18:54:45+0500)

Working directory: `<results>`

```
bash scripts/02c_build_off.sh
```

### `04_repo_tests` (exit 0, 144.0 s, started 2027-01-01T18:56:01+0500)

Working directory: `<results>`

```
bash scripts/05_repo_tests.sh
```

### `05_selftest_tiny` (exit 1, 12.7 s, started 2027-01-01T19:02:00+0500)

Working directory: `<results>`

```
bash scripts/06_selftest_tiny.sh
```

### `05b_selftest_verify` (exit 1, 0.5 s, started 2027-01-01T19:02:40+0500)

Working directory: `<results>`

```
bash scripts/06b_selftest_verify.sh
```

### `05c_selftest_verify` (exit 1, 0.5 s, started 2027-01-01T19:02:50+0500)

Working directory: `<results>`

```
bash scripts/06b_selftest_verify.sh
```

### `05d_selftest_verify` (exit 1, 1.0 s, started 2027-01-01T19:03:09+0500)

Working directory: `<results>`

```
bash scripts/06b_selftest_verify.sh
```

### `05e_selftest_verify` (exit 0, 1.0 s, started 2027-01-01T19:03:26+0500)

Working directory: `<results>`

```
bash scripts/06b_selftest_verify.sh
```

### `06_replay_earlier` (exit 0, 227.2 s, started 2027-01-01T19:03:50+0500)

Working directory: `<results>`

```
<python> -I -B scripts/04_replay_earlier.py <varattn-results>/kept_replay/b16_variable_p63 <scratch>/build/run_program_synth/Vtaccel_top <results>/replay_earlier <scratch>/replay
```

### `10_model` (exit 0, 13.8 s, started 2027-01-01T19:07:45+0500)

Working directory: `<results>`

```
bash scripts/10_model.sh
```

### `11_prepare_plans` (exit 0, 15.2 s, started 2027-01-01T19:08:39+0500)

Working directory: `<results>`

```
bash scripts/20_prepare.sh
```

### `12_reference_b1` (exit 0, 661.0 s, started 2027-01-01T19:09:02+0500)

Working directory: `<results>`

```
bash scripts/11_reference.sh
```

### `20_block1_baseline` (exit 0, 277.1 s, started 2027-01-01T19:20:17+0500)

Working directory: `<tree>`

```
<python> -B <results>/wrapper/sg.py -- run --work <results>/work --model gpt2 --stock-src <tree> --pilot-src <tree> --fixtures <tree>/software/tests/fixtures/generated --streams <tree>/experiments/pc_results_20261230/section4/streams.json --batch 1 --variant baseline --block 1 --runner <scratch>/build/run_program_synth/Vtaccel_top
```

### `21_block1_stream` (exit 0, 190.1 s, started 2027-01-01T19:24:55+0500)

Working directory: `<tree>`

```
<python> -B <results>/wrapper/sg.py -- run --work <results>/work --model gpt2 --stock-src <tree> --pilot-src <tree> --fixtures <tree>/software/tests/fixtures/generated --streams <tree>/experiments/pc_results_20261230/section4/streams.json --batch 1 --variant stream --block 1 --runner <scratch>/build/run_program_synth/Vtaccel_top
```

### `22_block3_baseline` (exit 0, 297.5 s, started 2027-01-01T19:28:06+0500)

Working directory: `<tree>`

```
<python> -B <results>/wrapper/sg.py -- run --work <results>/work --model gpt2 --stock-src <tree> --pilot-src <tree> --fixtures <tree>/software/tests/fixtures/generated --streams <tree>/experiments/pc_results_20261230/section4/streams.json --batch 1 --variant baseline --block 3 --runner <scratch>/build/run_program_synth/Vtaccel_top
```

### `23_block3_stream` (exit 0, 210.4 s, started 2027-01-01T19:33:04+0500)

Working directory: `<tree>`

```
<python> -B <results>/wrapper/sg.py -- run --work <results>/work --model gpt2 --stock-src <tree> --pilot-src <tree> --fixtures <tree>/software/tests/fixtures/generated --streams <tree>/experiments/pc_results_20261230/section4/streams.json --batch 1 --variant stream --block 3 --runner <scratch>/build/run_program_synth/Vtaccel_top
```

### `24a_early_verify` (exit 1, 1.0 s, started 2027-01-01T19:36:36+0500)

Working directory: `<results>`

```
bash scripts/31_verify.sh early_blocks_1_3
```

### `24_block2_baseline` (exit 0, 282.1 s, started 2027-01-01T19:36:38+0500)

Working directory: `<tree>`

```
<python> -B <results>/wrapper/sg.py -- run --work <results>/work --model gpt2 --stock-src <tree> --pilot-src <tree> --fixtures <tree>/software/tests/fixtures/generated --streams <tree>/experiments/pc_results_20261230/section4/streams.json --batch 1 --variant baseline --block 2 --runner <scratch>/build/run_program_synth/Vtaccel_top
```

### `25_block2_stream` (exit 0, 197.7 s, started 2027-01-01T19:41:21+0500)

Working directory: `<tree>`

```
<python> -B <results>/wrapper/sg.py -- run --work <results>/work --model gpt2 --stock-src <tree> --pilot-src <tree> --fixtures <tree>/software/tests/fixtures/generated --streams <tree>/experiments/pc_results_20261230/section4/streams.json --batch 1 --variant stream --block 2 --runner <scratch>/build/run_program_synth/Vtaccel_top
```

### `26_block0_baseline` (exit 0, 402.3 s, started 2027-01-01T19:44:40+0500)

Working directory: `<tree>`

```
<python> -B <results>/wrapper/sg.py -- run --work <results>/work --model gpt2 --stock-src <tree> --pilot-src <tree> --fixtures <tree>/software/tests/fixtures/generated --streams <tree>/experiments/pc_results_20261230/section4/streams.json --batch 1 --variant baseline --block 0 --runner <scratch>/build/run_program_synth/Vtaccel_top
```

### `27_block0_stream` (exit 0, 322.4 s, started 2027-01-01T19:51:23+0500)

Working directory: `<tree>`

```
<python> -B <results>/wrapper/sg.py -- run --work <results>/work --model gpt2 --stock-src <tree> --pilot-src <tree> --fixtures <tree>/software/tests/fixtures/generated --streams <tree>/experiments/pc_results_20261230/section4/streams.json --batch 1 --variant stream --block 0 --runner <scratch>/build/run_program_synth/Vtaccel_top
```

### `28_block1_baseline_interval4` (exit 0, 821.2 s, started 2027-01-01T19:56:47+0500)

Working directory: `<tree>`

```
<python> -B <results>/wrapper/sg.py -- run --work <results>/work_i4 --model gpt2 --stock-src <tree> --pilot-src <tree> --fixtures <tree>/software/tests/fixtures/generated --streams <tree>/experiments/pc_results_20261230/section4/streams.json --batch 1 --variant baseline --block 1 --runner <scratch>/build/run_program_synth/Vtaccel_top
```

### `29_block1_stream_interval4` (exit 0, 774.0 s, started 2027-01-01T20:10:29+0500)

Working directory: `<tree>`

```
<python> -B <results>/wrapper/sg.py -- run --work <results>/work_i4 --model gpt2 --stock-src <tree> --pilot-src <tree> --fixtures <tree>/software/tests/fixtures/generated --streams <tree>/experiments/pc_results_20261230/section4/streams.json --batch 1 --variant stream --block 1 --runner <scratch>/build/run_program_synth/Vtaccel_top
```

### `30_block3_baseline_interval4` (exit 0, 882.9 s, started 2027-01-01T20:23:24+0500)

Working directory: `<tree>`

```
<python> -B <results>/wrapper/sg.py -- run --work <results>/work_i4 --model gpt2 --stock-src <tree> --pilot-src <tree> --fixtures <tree>/software/tests/fixtures/generated --streams <tree>/experiments/pc_results_20261230/section4/streams.json --batch 1 --variant baseline --block 3 --runner <scratch>/build/run_program_synth/Vtaccel_top
```

### `31_block3_stream_interval4` (exit 0, 832.2 s, started 2027-01-01T20:38:08+0500)

Working directory: `<tree>`

```
<python> -B <results>/wrapper/sg.py -- run --work <results>/work_i4 --model gpt2 --stock-src <tree> --pilot-src <tree> --fixtures <tree>/software/tests/fixtures/generated --streams <tree>/experiments/pc_results_20261230/section4/streams.json --batch 1 --variant stream --block 3 --runner <scratch>/build/run_program_synth/Vtaccel_top
```

### `32_block0_array_on` (exit 0, 461.0 s, started 2027-01-01T20:52:01+0500)

Working directory: `<tree>`

```
<python> -B <results>/wrapper/sg.py -- run --work <results>/work --model gpt2 --stock-src <tree> --pilot-src <tree> --fixtures <tree>/software/tests/fixtures/generated --streams <tree>/experiments/pc_results_20261230/section4/streams.json --batch 1 --variant array --block 0 --runner <scratch>/build/run_program_synth/Vtaccel_top --runner-role on
```

### `33_block1_array_on` (exit 0, 323.6 s, started 2027-01-01T20:59:43+0500)

Working directory: `<tree>`

```
<python> -B <results>/wrapper/sg.py -- run --work <results>/work --model gpt2 --stock-src <tree> --pilot-src <tree> --fixtures <tree>/software/tests/fixtures/generated --streams <tree>/experiments/pc_results_20261230/section4/streams.json --batch 1 --variant array --block 1 --runner <scratch>/build/run_program_synth/Vtaccel_top --runner-role on
```

### `34_block2_array_on` (exit 0, 321.6 s, started 2027-01-01T21:05:08+0500)

Working directory: `<tree>`

```
<python> -B <results>/wrapper/sg.py -- run --work <results>/work --model gpt2 --stock-src <tree> --pilot-src <tree> --fixtures <tree>/software/tests/fixtures/generated --streams <tree>/experiments/pc_results_20261230/section4/streams.json --batch 1 --variant array --block 2 --runner <scratch>/build/run_program_synth/Vtaccel_top --runner-role on
```

### `35_block3_array_on` (exit 0, 321.7 s, started 2027-01-01T21:10:30+0500)

Working directory: `<tree>`

```
<python> -B <results>/wrapper/sg.py -- run --work <results>/work --model gpt2 --stock-src <tree> --pilot-src <tree> --fixtures <tree>/software/tests/fixtures/generated --streams <tree>/experiments/pc_results_20261230/section4/streams.json --batch 1 --variant array --block 3 --runner <scratch>/build/run_program_synth/Vtaccel_top --runner-role on
```

### `39_verify` (exit 0, 2.1 s, started 2027-01-01T21:15:53+0500)

Working directory: `<results>`

```
bash scripts/31_verify.sh final
```

### `50_replay_kept` (exit 0, 239.8 s, started 2027-01-01T21:16:15+0500)

Working directory: `<results>`

```
python3 -I -B scripts/60_replay_kept.py <results>/kept_replay <scratch>/replay_kept
```

### `60_selftest_tiny_final` (exit 0, 15.9 s, started 2027-01-01T21:26:44+0500)

Working directory: `<results>`

```
bash scripts/06_selftest_tiny.sh
```

### `61_selftest_verify_final` (exit 0, 1.1 s, started 2027-01-01T21:29:57+0500)

Working directory: `<results>`

```
bash scripts/06b_selftest_verify.sh
```

### `62_reverify_from_records` (exit 0, 2.1 s, started 2027-01-01T21:31:28+0500)

Working directory: `<results>`

```
<python> -I -B <results>/wrapper/sg_verify.py --work <results>/work --work-i4 <results>/work_i4 --memory <results>/verify/final/simulator_memory.json --archived-steps <pc-results-20261230>/section4/summary/steps.csv --runner-sha256 c0b47c2b944c71ea9f2727e97a4122b12bd7b49803ac4b4637315d9ac74786b1 --out <scratch>/reverify
```

The block jobs were started by `scripts/40_chain.sh` through `scripts/30_block.sh JOB BLOCK VARIANT [ROLE] [INTERVAL]
[KEEP]`, which sets `SG_BEAT_INTERVAL` (1 or 4), the record folder (`work` for 1, `work_i4` for 4) and, for block 3
at one cycle per beat, `SG_KEEP_DIR` and `SG_KEEP_POSITIONS=511`. The wrapper passes `--fast-beats --beat-interval N`
to the simulator; the command of every simulator run is in its step record (`command`) and, for the kept pair, in
`command.json`.

Jobs `05_selftest_tiny` to `05d_selftest_verify` ended with a non-zero exit at the verification step of the tooling
self-test: two checks of the verifier were wrong (they assumed every WBUF write is a weight load, and a vector
dispatch count for the stock program), and the control script had two mistakes of its own (a logits index outside
the small model's row, and a wrong list of expected failure names). Each was corrected and the step repeated under
a new job name; `05e_selftest_verify` passed on the records of `05_selftest_tiny`. After the model runs the whole
self-test was made again with the final verifier (`60_selftest_tiny_final`, `61_selftest_verify_final`), because one
check had been added to the verifier after `05e`.

`24a_early_verify` ended with exit 1 by design: it verified blocks 1 and 3 before blocks 2 and 0 had run, and its
only failed checks are the two that require all nine positions.

## Steps outside the supervisor

Light steps, run from the results folder after `source scripts/env.sh`. They are written here with the variables
of `scripts/env.sh`; deletions were typed with the literal paths.

```
git -C "$REPO" pull --ff-only origin main      # main became the commit under test
bash scripts/00_setup.sh                       # one detached worktree; writes setup/source.txt and the earlier folders' checksum lists
bash scripts/07_host.sh                        # before the chain and after it
# memory sampler for the simulator runs of the chain, then the chain itself (jobs 20 to 39)
python3 -I -B scripts/35_simulator_memory.py "$RUNNER" "$PKG/logs/simulator_memory.jsonl" "$SCRATCH/sampler.stop" > logs/sampler.log 2>&1 &
bash scripts/40_chain.sh > logs/40_chain.log 2>&1
touch "$SCRATCH/sampler.stop"                  # after the last simulator run
# assertion messages compiled into the simulator binary -> setup/runner_assertions.txt
strings -a "$RUNNER" | grep -c 'Assertion failed'
strings -a "$RUNNER" | grep 'Assertion failed' | grep -oE 'u_taccel_sva\.[A-Za-z0-9_]+' | sort -u
```

## After the runs

```
cp "$RUNNER" "$PKG/kept_replay/Vtaccel_top"    # the simulator that made the kept pair
# job 50_replay_kept (above): both kept images again, from the kept folder
bash scripts/07_host.sh
# jobs 60_selftest_tiny_final and 61_selftest_verify_final (above): the self-test again with the final verifier
mkdir selftest/final; cp "$SCRATCH/tinytest/verify/comparison.json" selftest/final/tiny_comparison.json   # and steps.csv, the five negative_*/verify.log
# cleanup of what can be made again
git -C "$REPO" worktree remove "$SRC"
git -C "$REPO" worktree prune
rm -rf "$SCRATCH"                              # simulator builds, self-test work folders, temporary files, trial reports
rm -f "$EXP/model/payload_ptq.pt"              # rotated weights; digest in records/model/setup.json
# job 62_reverify_from_records (above), then: cmp of its comparison.json and steps.csv with the final ones -> host/reverify.txt
rm -rf "$SCRATCH"                              # its output
bash scripts/90_final_state.sh                 # writes host/final_state.txt (run again after the wording of its ZIP line and of the report was corrected; the last one is kept)
python3 -I -B scripts/80_report.py "$PKG" "$PKG/verify/final/verify"
python3 -I -B scripts/81_commands.py "$PKG"
python3 -I -B scripts/70_package.py "$PKG/verify/final/verify" "$PKG/verify/final/summary" "$PKG/verify/early_blocks_1_3"
rm -rf "$SCRATCH"                              # the staging folder of the package
```

## Repeating on the PC

The comparison can be made again from the kept records without the model, the worktree or a simulator; job
`62_reverify_from_records` did so after the cleanup, and its `comparison.json` and `steps.csv` were byte-identical
to the final ones (2 s, 0.6 GiB of memory):

```
<python> -I -B wrapper/sg_verify.py --work work --work-i4 work_i4 \
    --memory verify/final/simulator_memory.json \
    --archived-steps <pc-results-20261230>/section4/summary/steps.csv \
    --runner-sha256 <sha256 of the simulator, in setup/runner.txt> --out <new folder>
```

The kept pair of position 511 can be run again with `scripts/60_replay_kept.py kept_replay <scratch folder>`; see
`kept_replay/README.md`. Running other positions again needs the checkpoint (`scripts/01_weights.sh`), the model
setup (`scripts/10_model.sh`) and the worktree again.
