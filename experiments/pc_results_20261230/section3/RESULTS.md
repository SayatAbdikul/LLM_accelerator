# Section 3 — the 32 missing synthetic comparisons (this PC only)

Revision `71e8bf0732335ce825c149748fe2af4c5ba78b12`. All numbers are RTL simulation (Verilator 5.037) of the small
synthetic fixtures. This aggregate is separate from the Mac's and must not be concatenated with it: the runner
binaries differ, and (see "Software prefix" below) so do the input caches.

## Status

| Step | Run name | Result |
|---|---|---|
| Preparation, attempt 1 | `03a_small_prepare` | Failed: GNU patch 2.7.6 rejected one hunk of `pilot.patch` with `-F 0` (`attempt1/README.txt`) |
| Preparation, attempt 2, fresh directory | `03a2_small_prepare` | Passed: three separate 16 MiB runners, 237 tests passed / 0 skipped, software matrix 48 points |
| 32 comparison jobs + report | `03b_small_jobs` | Passed: 32 of 32 jobs exit 0; 5,228 s on one efficiency core |
| README's two snapshot checks, NumPy 2.5.4 and 2.2.6 | `03c_rounding` | `check_rounding.py` exit 0; `check_long_rounding.py --all` exit 1 under both versions (nothing to isolate, see below) |
| Same checks with NumPy's AVX2 kernels off | `03e_exp_path` | All steps exit 0; the Mac's five differences appear |
| Full-batch control at 1,024 keys | `03f_fullbatch_control` | Passed: hardware equals the companion in all 8 runs |

The README's example comparison sweep was skipped, as instructed.

## Counts (all as required)

`attempt2/report/report.json`: 32 groups, 126 RTL rows, software matrix 48 points, audit 30 matching points and
120 checked modern-model runs. `summary.csv` has 32 unique groups. Each group came from its own job directory and
one report was made from the 32 completed `results.json` files; nothing was concatenated across runner builds.

Runner SHA-256: array (vector unit off) `cc977037…e64d`, vector (unit on) `37e44bf9…699b`,
active-row pilot `bd7b06aa…f320` (`attempt2/runners/`).

## Results

Full table: `attempt2/groups_table.txt`; raw counters per run: `attempt2/jobs/*/results.json`;
`attempt2/report/summary.csv`.

Cycles per decode step, array cycles divided by the other schedule's (above 1 = the other schedule is faster):

| Family | Keys | Batches | Array / vector | Array / active rows | Active rows / combined |
|---|---|---|---|---|---|
| Llama, Qwen2 | 256 | 2–32 | 1.296–1.297 | 1.417–1.419 | 1.083 |
| Llama, Qwen2 | 512 | 2–32 | 1.433–1.435 | 1.449–1.451 | 1.116 |
| Llama, Qwen2 | 1,024 | 2–32 | 1.000 (fallback, control) | 1.476–1.477 | 1.000 (fallback) |
| GPT-2 small fixture | 256 | 32 | 1.168 | 1.086 | not run by this tool |
| GPT-2 small fixture | 512 | 32 | 1.203 | 1.102 | not run by this tool |

- Llama and Qwen2 give identical cycle counts at every point (same shapes).
- Losses for the vector unit: none in these 32 groups where it ran. Against the active-row array schedule alone the
  vector schedule is slower at 256 keys (active/vector 0.914) and about equal at 512 keys (0.989).
- **Vector fallback control (reported separately):** in the 10 groups at 1,024 keys (Llama and Qwen2, batches 2–32)
  the vector request compiled to the array program: 0 vector dispatches, cycles equal to the array run's. These are
  not vector measurements.
- The pilot's idle vector hardware is present in the active-row runs; these runs do not represent a physically
  smaller active-only design.

## Stock simulator versus the serial-softmax companion

**On this PC, with default NumPy kernels, there is no difference.** The software matrix shows 0 points where the
stock simulator's output differs from the companion's, under NumPy 2.5.4 (the campaign interpreter) and again
under NumPy 2.2.6 (the Mac's version). Both runs give byte-identical histories and identical matrix rows. The 120
modern-model RTL runs were required to equal the companion (`--row-reference`) and did; since the stock output is
the same bytes here, the hardware matched both references in all 30 modern points. This is a change from the Mac.

**Why the Mac differs, reproduced here.** The stock simulator's masked softmax calls `numpy.exp` on float32 rows
(`taccel/golden_model/simulator.py`, `_exec_masked_softmax_fp32`). On this CPU NumPy uses its AVX2+FMA3 vector
kernel for that. A CPU without AVX2 (Apple silicon, for example; I have not seen the Mac) cannot use it. Switching
the AVX2 kernels off with NumPy's
`NPY_DISABLE_CPU_FEATURES` setting (nothing else changed; `scripts/03e_exp_path.sh`) gives, under both NumPy
versions, exactly the pattern the Mac reported:

| Point | Stock vs companion: bytes | cache bytes | logit words | top-1 changed |
|---|---|---|---|---|
| Llama, 128 keys, batch 8 / 16 / 32 | 269 | 0 | 245 | 0 |
| Llama, 1,024 keys, batch 16 | 288 | 6 | 250 | 0 |
| Llama, 1,024 keys, batch 32 | 563 | 6 | 502 | 0 |

The six cache bytes at 1,024 keys are all in stream 11, layer 1, position 1023, each differing by one integer
unit (key head 0 lanes 3 and 10, key head 1 lanes 7 and 13, value head 0 lane 5, value head 1 lane 3);
batch 32 adds logit-only differences in stream 26. Largest logit difference 0.0103. The other 43 points show no
difference. So the difference follows the exponential routine NumPy picks for the CPU, not the NumPy version.

**Which reference matched the hardware:** the serial-softmax companion, every time.

- Isolated replays (`check_rounding.py`, `check_long_rounding.py --all`, 16 MiB array runner): against the
  companion 0 of 132 snapshots and 0 output bytes differ; against the stock simulator 21 snapshots and 269 bytes
  (128 keys, stream 5) and 87 snapshots and 288 bytes (1,024 keys, stream 11) differ. The first differing value is
  a masked-softmax output one FP16 unit apart.
- Full batch (`03f_fullbatch_control`): Llama at 1,024 keys, batches 16 and 32, four runs each (array, vector
  request, active rows, combined), with prefix and references computed through the non-AVX2 path. All eight
  hardware outputs equal the companion and differ from the stock simulator. Cycle counts are identical to the
  default-kernel runs (2,679,368 / 1,815,368 at batch 16; 5,360,441 / 3,632,441 at batch 32).
- Even with the AVX2 kernel, where the final bytes agree, the stock simulator is not bit-exact inside the step:
  the isolated 128-key replay shows 2 of 132 intermediate snapshots differing from the hardware (0 against the
  companion).

**Why `check_long_rounding.py --all` exits 1 with default kernels:** it isolates the stream in which the stock and
companion caches differ, and here there is none (`ValueError: Revisit isolated replay for batch 16 with affected
streams []`). It is a reproducer for a difference this configuration does not have, not a failed comparison. With
the AVX2 kernels off it exits 0.

## Software prefix differs between the two exp paths

The software histories (the shared prefix the hardware inputs are cut from) are produced by the stock simulator, so
they depend on the same exponential routine: 21 of the 24 history files differ between the two paths, and the
input image differs at all 48 matrix points. The 32 groups above were run with this PC's default (AVX2) prefix.
If the Mac's prefix follows the other path, its inputs are not byte-identical to these. Cycle counts did not change
between the two prefixes in the two groups rerun for the control. I could not compare digests with the Mac: no Mac
digests are tracked in the repository.

Evidence: `attempt2/exp_path/` (both NumPy versions: matrix, snapshot reports, history digests, control results),
`attempt2/np226/`, `attempt2/rounding.json`, `attempt2/rounding.tsv`, logs `logs/03c_rounding.log`,
`logs/03e_exp_path.log`, `logs/03f_fullbatch_control.log`.

## Other observations

- Dense FP32 diagnostic at batch 1 (synthetic tokens, not a quality metric): top-1 equal at all 8 points,
  largest absolute logit difference 0.022.
- Context lengths 2,048 and 4,096 are recorded as unsupported by the software matrix ("Choose a cache capacity
  within the model context and 1..1024").
- Simulation speed on one efficiency core of this PC: about 27,000 cycles/s (16 MiB runners).
