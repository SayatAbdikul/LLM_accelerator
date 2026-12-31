# Section 1: GPT-2 124M RTL co-simulation (PC)

Both revisions, default 1 GiB runner each (`make -C rtl/verilator -j1 run_program_synth DRAM_SIZE_124M=1073741824`),
token IDs `[464, 3290, 318]`, test
`software/tests/test_compare_rtl_golden.py::test_rtl_cosim_gpt2_124m_logits_metric` with `PYTEST_124M=1`.

| | `stock` (66c599e) | `current` (71e8bf0) |
|---|---|---|
| Runner SHA-256 | `d705b72b4e5511bdbee05c9879f84c4c636ef7c0f978772f6b70fe93e714ee6c` | `82541a9cbc53e93059b7711c35d01aeef01b0561584b42eb13fbcff0a57711a8` |
| Test result | **1 passed**, 0 skipped (2471.6 s, efficiency core) | **1 passed**, 0 skipped (542.1 s, performance core) |
| Peak RSS of the job | 4.29 GiB | 4.29 GiB |
| Printed measurement block | identical to `current`, byte for byte | 60 lines |

A pass here means the programs ran to completion with finite outputs. It does not certify exact agreement, and
two logits steps say nothing about model quality.

## Checkpoint

- `model.safetensors`: 548,105,171 bytes, SHA-256 matches `config.provenance.json` (`01a_fetch_weights`).
- Conversion as written **fails on Linux**: the converter's output differs from the tracked pin (got
  `85526acc…`, pin `e30b0d78…`), with torch 2.15.0 and with torch 2.11.0 alike. Cause and evidence are in the
  package README ("the checkpoint pin cannot be reproduced by the converter on Linux") and `idcheck/`. No pin was
  edited.
- The file used is byte for byte the pinned checkpoint (SHA-256
  `e30b0d787e3fa85669b8594801f61a03291455cade9899aa89131c24e6fc5fb8`, equal to `checkpoint_sha256` in both
  tracked `.pt.json` files; `01d_verify_checkpoint`), linked into each worktree's fixture location.

## What the test printed (same in both revisions)

Files: `124m_stock.measurement.txt`, `124m_current.measurement.txt`, full pytest output beside them.

- First per-tensor divergence: node `block0_fc2`, pc 6065, event 0, class "non-transcendental/exact", band 0,
  row 0, column 529, 2 FP16 units (golden −2.7418e-06, RTL −2.8610e-06).
- Logits metric, two steps:

| Step | Input → target | Argmax golden / RTL | NLL golden | NLL RTL | Cosine |
|---|---|---|---|---|---|
| 0 (prefill) | 464 → 3290 | 198 / 198 | 9.399082899093628 | 9.399082899093628 | 1.0 |
| 1 (decode) | 3290 → 318 | 338 / 338 | 2.380519390106201 | 2.380519390106201 | 0.9999998807907104 |

  Perplexity golden = RTL = 361.3334; largest NLL difference 0; no nonfinite values; `quality_eligible` true.

## What the test computes but does not print

`driver/detail_124m.py` repeats the same co-simulation call and keeps the capture counts, cycle counts and a
per-tensor survey (`124m_stock.detail.json`, `124m_current.detail.json`; a second pass with the logits rows and
every differing element: `124m_*.detail_logits.json`). Both revisions give the same survey and cycle counts.

| Program | Trace events | RTL captures | Cycles | Captures that differ | of those: GELU (band 3) | of those: `fc2` (band 0) |
|---|---|---|---|---|---|---|
| prefill (token 464) | 976 | 976 | 32,376,014 | 19 of 976 | 11, largest 3 units | 8, largest 2 units |
| decode step 0 (token 3290) | 976 | 976 | 32,249,152 | 12 of 976 | 9, largest 1 unit | 3, largest 1 unit |

- **Logits rows are bit-identical** between the golden simulator and the RTL at both steps, in both revisions
  (50,257 FP16 words each; SHA-256 `6621c302…` and `037543eb…`). The cosine of 0.99999988 at step 1 is float32 rounding in the
  metric (one unit below 1.0), not a difference.
- All other captures (LayerNorm, attention, residual sums, `fc1`, every other node) are identical.

## Diagnosis of the "exact class" divergence

The 8 + 3 over-band captures are all `blockN_fc2`. They are not differences in the `fc2` result:

- The trace manifest takes the `fc2` capture from buffer ABUF at offset 0, 768 words, after pc 6065. The program
  computes `fc2` in two column chunks (512 and 256 columns) that reuse the start of the buffer and are stored to
  DRAM one after the other; the full row is only put back together by the load that follows the capture
  (pc 6068). At the capture, words 0 to 511 hold the two chunks' results and words 512 to 767 still hold what an
  earlier instruction left there: output of the preceding GELU.
- Every differing element of every `fc2` capture (34 elements in the 11 captures, listed in
  `124m_stock.detail_logits.json`) is at a column of 512 or more (519 to 765) and is a small negative number in
  both models, which is what GELU produces for negative inputs. Columns 0 to 511 are identical in all of them.
- The hardware GELU differs from the golden GELU by up to 3 FP16 units, inside the band the repository documents
  (`_OPCODE_ULP_BAND = {0x1B: 3}`, freeze section 7). The capture compares those leftover GELU words under the
  `fc2` node's band of 0.
- Section 2 confirms the mechanism on complete memory images for three other steps: with the hardware's GELU
  outputs substituted, the golden simulator reproduces the hardware image bit for bit, and the row that carries
  the `fc2` result is identical (`../section2/RESULTS.md`).

So on this checkpoint the RTL and the golden model agree exactly on logits, and on every captured tensor except
GELU outputs, which differ within the documented band. The test's "first divergence" message points at leftover
buffer contents, not at a defect in an exact-class operation. Nothing was changed in the repository.

## Failed attempts (kept)

| Job | Why |
|---|---|
| `01b_convert_torch215`, `01b_convert_torch211` | converter output hash differs from the pin on Linux (see above) |
| `01f_detail_current`, `01f_detail_stock` | ran on efficiency cores while the machine was busy; the repository's co-simulation gives each RTL program 1,800 s, and one 32-million-cycle program did not finish in that time. Rerun on a performance core (about 115,000 cycles/s) as `01f_detail_*_try2`: passed. |

The `stock` test run itself (`01e_124m_stock`) also ran on an efficiency core, earlier, and stayed inside the same
limit (about 1,200 s per program). Its wall time is not comparable with the `current` run's.
