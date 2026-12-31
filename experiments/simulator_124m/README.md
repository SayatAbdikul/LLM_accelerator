# Opt-in simulator tests on trained GPT-2 124M

Two tests that run the trained GPT-2 124M model on the Verilator program runner
and require the same hardware results as the archived run in
`experiments/pc_results_20261230`. They exist to check a simulator build (for
example `400229d`, which reduces Verilator and replay memory use and adds the
optional Clang PGO build) against the simulator before it. They take about an
hour of machine time and several GB of disk, so nothing here runs in CI:
`sim124m.py` is not a pytest module, the workflow never names `experiments/`,
and each test starts only from the commands below.

The harness changes no RTL, ISA, model, reference value or threshold. It calls
the existing tools and keeps their checks:

- `software/tools/w8a16_quality_gate.py` and
  `software/tools/w8a16_rtl_quality_gate.py` (Test 1), with the flags of the
  archived `scripts/02a_quality.sh` and `scripts/02b_replay.sh`;
- the archived version 3 driver
  `experiments/pc_results_20261230/section4/driver/s4.py` (Test 2), unchanged,
  with the logic of the archived scripts 04c to 04g.

## Inputs

| Input | Where | Check |
|---|---|---|
| Source tree | `--src` (default: this checkout) | tracked `rtl/` and `software/` equal revision `400229d` |
| Checkpoint | `software/tests/fixtures/generated/gpt2_converted_nanogpt.pt` in the source tree (a link is fine) | SHA-256 `e30b0d78…5fb8`, the tracked pin |
| Runner | `--runner`, with `Vtaccel_top__verFiles.dat` next to it | 1 GiB DRAM, assertions, fetch buffer, synthesizable helper and SFU; Test 2 also needs `GEMV_ENABLE=1'b1` given explicitly |
| Driver, token streams, step table | `experiments/pc_results_20261230/section4` | driver SHA-256 `09d3f7bc…2ae6` |
| Original batch-16 data address | `section4/records/plan/bases.json` of the full local results package (`--records`) | must be the largest default over all original batch-16 plans (3,577,312) |

The full results package is not in the repository. Without its
`plan/bases.json` Test 2 stops and names the missing file. To recover the
address, compile every original batch-16 schedule with the driver's `compile`
command and run its `bases` command, as the archived `scripts/04e_gpt2_plan.sh`
did. The address is never derived from the vector plan alone.

Build the runner from the source tree into its own directory:

```sh
make -C rtl/verilator -j1 BUILD_DIR="$BUILD" DRAM_SIZE_124M=1073741824 \
  VERILATOR="verilator -GGEMV_ENABLE=\"1'b1\"" run_program_synth
RUNNER="$BUILD/run_program_synth/Vtaccel_top"
```

The harness checks free disk space before the replay and nothing else about
the host. Run it under your own supervisor if memory, disk or time are limited.

## Test 1: three-step quality replay

```sh
python experiments/simulator_124m/sim124m.py replay --work "$WORK" --runner "$RUNNER" \
  [--baseline-report "$ARCHIVE/section2/rtl-replay/report.json"]
```

1. Builds the software quality export in `$WORK/quality` (`weight_only_int8_quarot`,
   257 evaluation tokens, 5% perplexity limit, three exported steps), or reuses
   a passed one. The software gate scores 256 targets.
2. Runs the replay tool into `$WORK/rtl-replay` with the runner's default
   memory model (latency 2, no `--fast-beats`, no `--beat-interval`) and the
   tool's 1,200 second limit per step. The hardware replay covers three targets.
3. Requires a passed report and, from the retained program files and dumps:
   an empty cache at step 0, the complete cache of each step as the input of
   the next (two hardware-to-hardware links), logits and complete KV cache
   equal to the golden model's at every step, and the cycle counts
   32,378,793, 34,166,338 and 34,166,625.
4. With `--baseline-report` (the report of an earlier replay of the same
   export, from the archive or from the previous simulator), also requires
   equal program and dump digests and equal counters at every step.

The replay keeps three program files and three dumps (about 2.24 GB). Keep them
until the command has finished; `$WORK/replay.json` then holds their digests.
`--software-only` stops after step 1.

## Test 2: batch-16 vector decode at position 511

```sh
python experiments/simulator_124m/sim124m.py vector --work "$WORK" --runner "$RUNNER" \
  --records "$ARCHIVE/section4/records"
```

1. Driver `setup` and `check-setup`: the rotated and calibrated model must be
   the one Test 1's export compiled (same scale digest and program digests).
2. Driver `compile --batch 16 --variant vector` at the 512-key window, and the
   original batch-16 data address from `--records`.
3. Driver `reference --batch 16`: the batch-16 software history, including the
   complete cache after 510 tokens (about half an hour).
4. Driver `run --batch 16 --variant vector --block 3`: position 510 from that
   checkpoint, then position 511 from the hardware's own cache, with
   `--fast-beats --beat-interval 1`. The driver's comparison with the software
   model, including its GELU diagnostic, is unchanged.
5. Requires at position 511: program SHA-256 `6ec644e9…3e61`,
   43,172,550 cycles, 2,304 vector dispatches and 5,677,056 vector busy cycles.
   The driver's `summary` table for both positions must equal the archived
   `summary/steps.csv` in every column except the two host times. When
   `--records` also holds the archived plan, reference and block records, each
   must equal this run's record: for the block that is the digest of the whole
   data image and every counter of both positions, leaving out host times, host
   memory and the runner's identity.

The program file, data dump and runner summary of position 511 stay in
`$WORK/vector/p511`. `--software-only` stops after step 3.

### Across simulator builds

```sh
python experiments/simulator_124m/sim124m.py time --work "$WORK" --samples 3 \
  --runner parent-gcc="$PARENT_RUNNER" --runner new-gcc="$RUNNER" \
  --runner new-clang="$CLANG_RUNNER" --runner new-clang-pgo="$PGO_RUNNER"
```

Runs the saved position-511 program on every runner, in alternating order,
after checking its digest and that it holds the hardware cache of position 510.
Each run must give a data dump byte-identical to the kept one and equal values
for every counter in the runner's summary. There is no tolerance: the GELU
diagnostic applies to hardware against software, never to one simulator build
against another. A differing dump stays on disk and the first differing byte
is reported with its region. Wall time, CPU time and peak memory of each run go
to `$WORK/time.json`, with the median per runner. These are host simulation
speeds; the simulated cycle count is the same for every build.

With `--program FILE` the same comparison runs on any program file, for example
the tiny program from `software/tools/rtl_cosim.py --out`, with the first run
as the reference.

For the PGO runner follow the main README (`run_program_synth_pgo`), pass the
same `DRAM_SIZE_124M` and `VERILATOR` settings, and train on a small separate
program. Compare it with a regular Clang build (`CXX=clang++ LINK=clang++`).
The PGO target also compiles the runner's own file with `-O2` where a regular
build uses `-Os`; a Clang build with `OPT_FAST=-O2` added separates that from
the profile.

Pin the command to one core when comparing times (`taskset -c N` on Linux).
On a machine that runs other jobs, single runs of one build can differ by 10%
and more, so take several samples and read the fastest run next to the median.

## Results

Each command writes `$WORK/<command>.json` with `"passed"`, the values it
compared and, on failure, the first failing check. The tools' own reports stay
next to it. Model files and dumps are local scratch and are not for publishing.
