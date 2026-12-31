# Section 2: W8A16 quality gate and three-step RTL replay (PC)

Revision `71e8bf0` (worktree `current`), default 1 GiB runner
(SHA-256 `82541a9cbc53e93059b7711c35d01aeef01b0561584b42eb13fbcff0a57711a8`), checkpoint SHA-256
`e30b0d78…5fb8` (the tracked pin). Defaults and thresholds of both tools are unchanged.

## Status

| Job | Result | Wall time | Peak RSS | Notes |
|---|---|---|---|---|
| `02a_quality` | passed (exit 0) | 822 s | 3.84 GB | software gate, 256 targets |
| `02b_replay` | **failed** (exit 1, 1 s) | – | – | stopped by this package's own storage estimate before any RTL step; the estimate counted `static_data.bin` and the golden cache files once per step. Nothing was simulated. |
| `02b_replay_try2` | passed (exit 0) | 867 s | 3.17 GB | corrected estimate (2.30 GB), same limit; fresh output directory |
| scratch diagnostic | complete | – | – | `driver/replay_scratch_diff.py` → `replay_scratch_diff.json` |

Estimate from the export manifest before the replay: three steps, each a 373 MB program image plus a 372 MB data
dump, 2.30 GB transient in all. Measured: 2.24 GB.

## Software gate: 256 teacher-forced targets (golden simulator, not RTL)

`w8a16_quality_gate.py --ptq-preset weight_only_int8_quarot --max-fp32-ppl-increase-percent 5
--max-eval-tokens 257 --rtl-export-steps 3`

| Quantity | Compiled W8A16 | FP32 | Reference |
|---|---|---|---|
| Perplexity (256 targets) | 55.8703 | 53.6938 | 55.8703 |
| Top-1 equals target | 86 of 256 | 91 of 256 | 86 of 256 |

- Perplexity increase over FP32: **+4.054 %** (threshold 5 %): pass.
- Compiled against the tool's reference: logits identical, 256 of 256 top-1 agreement.
- Compiled against FP32: 232 of 256 top-1 agreement; per-step NLL difference mean +0.0397, range −1.896 to +4.065.
- No nonfinite logits; violations: none.
- `scales_sha256` `6cbefff561b16db9c1628f72c27adda3e72d2ae2f2b5373dbbf02454d67b8f4a`; program hashes: prefill
  `1f44edb4…`, decode `9ddca475…`, shared data `0be56dbe…` (full values in `quality/report.json`).

Details: `quality_metrics.json` (recomputed from the stored logits), `quality/report.json`.

## RTL replay: three hardware steps (not the 256 software targets)

`w8a16_rtl_quality_gate.py --quality … --runner rtl/verilator/build/run_program_synth/Vtaccel_top`
Memory model: runner defaults (latency 2, no fast-beats or beat-interval override).

| Position | Input token | Target | Cycles | `golden_logits_exact` | `golden_kv_exact` | Differing KV bytes | Input cache | Output cache |
|---|---|---|---|---|---|---|---|---|
| 0 | 796 | 5199 | 32,378,793 | true | true | 0 | all zero | `9e703c0224df…` |
| 1 | 5199 | 347 | 34,166,338 | true | true | 0 | `9e703c0224df…` (= step 0 output) | `210682fbec6a…` |
| 2 | 347 | 2852 | 34,166,625 | true | true | 0 | `210682fbec6a…` (= step 1 output) | `9e059c24e202…` |

- Continuity: each hardware output cache is the next step's input (`whole_kv_carry_links` = 2; one all-zero start).
- `identities_unchanged`, `pinned_files_unchanged`, `source_sets_unchanged`: all true.
- Three-target quality in the replay report: compiled = reference perplexity 1360.19, FP32 1371.08
  (increase −0.79 %), minimum cosine 1.0, top-5 overlap 5 of 5, violations none. Three targets are far too few to
  say anything about model quality; that statement rests on the 256 software targets above.

## What the replay does not compare: DRAM scratch

The replay tool compares logits and the complete cache, and checks that memory outside the program's stores is
unchanged. It does not compare the intermediate tensors the program spills to DRAM. `driver/replay_scratch_diff.py`
compares the whole hardware data image with the golden simulator's for the same three programs:

| Position | Differing bytes | In weights, logits, cache | In scratch | GELU output words differing (of 36,864) | Largest distance |
|---|---|---|---|---|---|
| 0 | 588 | 0 | 588 | 440 | 3 FP16 units |
| 1 | 58 | 0 | 58 | 42 | 2 |
| 2 | 155 | 0 | 155 | 123 | 2 |

- Every differing byte lies in a named scratch tensor: the 12 GELU output tensors, and the tensor spilled after
  each (`blockN_fc2`), nothing else. LayerNorm, attention, both residual sums and the logits tensor are identical.
- The hardware GELU differs from the software model's by at most 3 FP16 units. That is the band the repository
  documents for this operation (`software/tools/rtl_cosim.py`, `_OPCODE_ULP_BAND = {0x1B: 3}`, freeze section 7).
  The differing values are tiny (253 of 440 are FP16 subnormals at position 0; largest absolute difference 6.1e-5).
- The `fc2` tensor differences are not computed values. A single-row program stores sixteen buffer rows per
  tensor, and the fifteen unused rows still hold copies of earlier GELU outputs. The row that carries the `fc2`
  result is identical: in every differing `fc2` tensor the first differing word is past the first row (word 770
  or later; a row is 768 words).
- Check: the golden simulator was run again with the live output words of each of the 36 GELU instructions
  replaced by the hardware's values (nothing else changed). It then reproduces the **complete hardware data image
  bit for bit** at all three positions. Two controls were rejected as they should be: an image with one changed
  bit in an `fc2` tensor, and one with a GELU value moved outside the band.

So for these three steps the hardware agrees exactly with the software model on logits and cache, and differs
only inside the documented GELU band on intermediate values that the int8 quantization of the next layer absorbs.
The section 1 test's "first tensor divergence at `block0_fc2`" has the same origin: its capture of the `fc2`
buffer includes 256 words that still hold GELU output (`../section1/RESULTS.md`).

`replay_scratch_diff_first_pass.json` is the earlier version of the diagnostic (tensor attribution only), kept
for the record. The six large replay files (three program images, three data dumps) were deleted after this
diagnostic; their digests are in `rtl-replay/all_files.sha256`.
