# Small Llama and Qwen2 decoders

The [compiler](../taccel/compiler/modern_decoder.py) produces self-contained
W8A16 programs. The same hardware runs the prompt and continuation. Each
program includes its instructions, weights, input cache and output space.
The host selects token IDs and supplies the previous cache. The hardware
computes every layer, including the final projection to vocabulary scores.

## Supported models

| Feature | Llama | Qwen2 |
|---|---|---|
| Input | Token embedding | Token embedding |
| Attention | Full causal, grouped queries | Full causal, grouped queries |
| Query, key and value projections | No bias | Separate biases |
| Position encoding | Split-half rotary | Split-half rotary |
| Normalization | RMSNorm with model epsilon | RMSNorm with model epsilon |
| Feed-forward | SiLU gate times up projection, then down projection | Same |
| Output projection | Tied or independent | Tied or independent |

Use a dense model with standard rotary frequencies. The frontend checks
tensor names, dimensions, finite values, activation type and embedding ties.
It rejects sliding windows, scaled rotary variants and incompatible weights.
The [independent floating-point implementation](../taccel/runtime/modern_reference.py)
uses full causal attention. It has no dependency on the instruction simulator.

### Local inputs

Run from the repository root with `PYTHONPATH=software`. For a compatible
local Transformers model, use the following call. The loader accepts an
in-memory configuration and a state dictionary. It performs no downloads.

```python
from taccel.compiler.frontend import load_frontend
from taccel.compiler.modern_decoder import ModernDecoder

model = load_frontend(net.config.model_type, net.config, net.state_dict())
decoder = ModernDecoder(model, capacity=64)
```

The registry returns a validated `ModernModel` for `llama` and `qwen2`.
It preserves the existing graph interfaces for nanoGPT and DeiT.

### Prompt and continuation

This example uses the software instruction simulator and a local fixture.
The input is a rectangular array of integer token IDs. Every stream advances
by the same number of tokens. Each output contains one row of logits per
input token, in batch, position, vocabulary order.

```python
from taccel.compiler.frontend.modern import tiny_modern_model
from taccel.compiler.modern_decoder import ModernDecoder
from taccel.compiler.options import CompilerOptions
from tools.verify_modern_decoder import golden

decoder = ModernDecoder(tiny_modern_model("qwen2"), capacity=64)
prompt = decoder.compile([[5, 9, 3], [6, 1, 7]])
logits, history = prompt.outputs(golden(prompt))
step = decoder.compile([[12], [13]], cache=history,
                       options=CompilerOptions(qkt_vector=True))
next_logits, history = step.outputs(golden(step))
```

The `binary` attribute is a `ProgramBinary`. To run on the hardware simulator,
write `program.binary.to_bytes()` and dump the complete data section at
`program.binary.data_base`. Pass the resulting bytes to `program.outputs`.
This checks the immutable data, logit finiteness, prior cache and unused tail.
A cache includes the model identifier, batch size and current position. A
different packed model, batch, capacity or cache scale requires a new history.

## How it runs

1. The compiler packs weights in matrix order. It quantizes each output
   channel separately and stores half-precision scales and bias values.
   Output strips fit in the weight buffer. Vocabulary padding is removed
   when the host reads logits.
2. Each stream runs one position at a time. The core normalizes the input,
   computes query, key and value projections, and rotates the query and key.
   The compiler stores a table of half-precision sine and cosine coefficients.
   The core applies them at the absolute token position.
3. The core writes one key and value per physical cache head. For example,
   query heads 0 and 1 read cache head 0. Query heads 2 and 3 read cache head 1.
   The two-head cache uses half the space of four independent heads. Each
   stream has its own padded tail. The causal mask excludes later positions.
4. By default, the array computes all matrix products. On a one-token
   continuation, `qkt_vector=True` permits [MATMUL.V](isa_spec.md#vector-matmul)
   for eligible query–key operations. The original key order stays intact
   in memory. The array path transposes keys during loading or uses a
   separate transpose copy. The attention–value product stays on the array.
5. The core projects the attention result, adds the residual, normalizes
   again and computes the gated feed-forward layer. The final RMSNorm
   and output projection produce logits for each position.

The [row instructions](isa_spec.md#single-row-decoder-operations) use the
special-function unit. They share the existing exponential, square root and
divider pipelines. The new controller walks one element at a time. The
schedule prioritizes verification and reuses scratch buffers across heads.

The matrix engine multiplies signed 8-bit inputs into 32-bit accumulators.
Activations use dynamic per-row scales. Cache entries use a fixed INT8 scale
of 1/64 by default. Set `kv_scale` when constructing the decoder to use a
different positive scale. Calibration on trained weights is a separate step.

## Limits

- Hidden, head and feed-forward widths are multiples of 16. A normalization
  or gating row fits at most 1,024 elements. The padded vocabulary limit
  is 16,384. A key or value tile must fit the 256 KiB weight buffer.
- Cache capacity is at most 1,024 positions and cannot exceed the model
  limit. Vector execution supports widths 16, 32 and 64 through 960 padded
  keys. Other widths require an activation buffer staging area and a
  transpose with at most 63 tiles. The allocation must fit alongside scratch.
- The compiler unrolls the token sequence. Program size increases with
  batch size, prompt length and layer count. Select a simulator with enough
  memory for instructions and data. The small examples use 16 MiB.
- The local fixtures use two layers, four query heads, two cache heads,
  head width 16, hidden width 64, feed-forward width 128 and vocabulary 256.
  Their deterministic weights exercise all operations. They cannot establish
  trained-model quality, large-model throughput or physical clock frequency.

## Reproduce the checks

Use the project Python environment with NumPy, PyTorch, Transformers and
pytest. Run one command at a time. The output directories must be new.

```sh
set -eu
work=$(mktemp -d)
export PYTHONPATH=software PYTHONDONTWRITEBYTECODE=1 HF_HUB_OFFLINE=1
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
make -j1 -C rtl/verilator BUILD_DIR="$work/build" DRAM_SIZE_124M=16777216 test_decode run_program_synth
export TACCEL_VECTOR_RUNNER="$work/build/run_program_synth/Vtaccel_top"
python -m pytest -q --verification-profile required software/tests/test_modern*.py
python software/tools/verify_modern_decoder.py "$TACCEL_VECTOR_RUNNER" "$work/llama" llama
python software/tools/verify_modern_decoder.py "$TACCEL_VECTOR_RUNNER" "$work/qwen2" qwen2 --keep
python software/tools/verify_modern_decoder.py "$TACCEL_VECTOR_RUNNER" "$work/llama-b2" llama --batch 2 --prompt 15 --checkpoint
python software/tools/verify_modern_decoder.py "$TACCEL_VECTOR_RUNNER" "$work/qwen2-b2" qwen2 --batch 2 --prompt 15 --checkpoint
```

The default hardware check runs a three-token prompt and two decode steps.
`--checkpoint` generates the prompt cache in the software simulator instead.
Each decode schedule uses its own previous hardware output. The comparison
checks the full data section against the quantized software simulator. It
also reports the minimum cosine similarity and maximum logit error against
the independent floating-point model. The 0.99 cosine check applies to the
generated fixtures only. `--keep` retains the last vector replay.
