"""Lever I-b: CHUNKED multi-token prefill (TTFT).

The prefill stream used to be decode-shaped — ONE token per pass. Since
`M_pad = pad_dim(P)`, a 1-token pass still occupies a full 16-row systolic m-tile
and WASTES 15/16 of the mesh. A P=16 chunk fills it. Same effect that makes
batched decode ~6x better per token than b1 (docs/lever_h_b32.md), applied to
prompt processing.

The prefill stream of a `prefill_tokens=P` bundle is the DECODE graph with P query
rows: it reads the KV cache and writes its P rows at a RUNTIME-PATCHED base, so
`run_prefill_chunk` re-runs it per chunk and walks a prompt of ANY length at the
same ABUF cost as a 1-token decode.

The correctness contract is exact: chunking a prompt must produce BYTE-IDENTICAL
logits to the sequential path `prefill(t0) + decode(t1..t_{L-1})` — matmuls are
row-independent, LN/softmax are per-row, KV quant scales are static.
"""
import importlib.util
import json
import subprocess
from pathlib import Path

import numpy as np
import pytest

from taccel.assembler.assembler import ProgramBinary
from taccel.runtime.host_runner import BundlePatcher, HostRunner
from taccel.runtime.tiny_fixture import build_stage3_tiny_decoder_bundle

RTL_SYNTH_BINARY = (
    Path(__file__).resolve().parents[2]
    / "rtl" / "verilator" / "build" / "run_program_synth" / "Vtaccel_top"
)
TOOL_PATH = Path(__file__).resolve().parents[1] / "tools" / "train_tiny_fixture.py"

SMOKE = 120         # decode window must cover the longest prompt + generated tokens
VOCAB = 33          # the tiny fixture's real vocab


def _load_tool():
    spec = importlib.util.spec_from_file_location("train_tiny_fixture", TOOL_PATH)
    tool = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(tool)
    return tool


def _build_payload(tmp_path):
    pytest.importorskip("torch")
    tool = _load_tool()
    ckpt = tmp_path / "nanogpt_shakespeare_char_d128_l2.pt"
    tool.write_fixture(ckpt, ckpt.with_suffix(ckpt.suffix + ".json"))
    import torch
    return torch.load(ckpt, map_location="cpu")


def _prompt(p):
    return [(7 * i + 3) % VOCAB for i in range(p)]


def test_prefill_tokens_requires_single_stream():
    # Multi-token prefill is a TTFT lever on the single-stream path. The batched
    # bundle already reuses its batched decode graph for the prefill slot.
    with pytest.raises(ValueError):
        build_stage3_tiny_decoder_bundle({}, batch=16, prefill_tokens=16)


@pytest.mark.parametrize("P", [16, 32])
def test_prefill_graph_is_multi_token(tmp_path, P):
    payload = _build_payload(tmp_path)
    tiny = build_stage3_tiny_decoder_bundle(
        payload, smoke_decode_steps=SMOKE, batch=1, prefill_tokens=P)
    bundle = tiny.build.bundle

    # One runtime embedding patch site per prompt row (vs 1 for a 1-token prefill).
    sites = [s for s in bundle.runtime_patch_sites
             if s.kind == "token_embed" and s.stream == "prefill"]
    assert len(sites) == P
    # The decode stream is untouched: still ONE query row.
    dec = [s for s in bundle.runtime_patch_sites
           if s.kind == "token_embed" and s.stream == "decode"]
    assert len(dec) == 1


@pytest.mark.parametrize("L,P", [(16, 16), (64, 16), (96, 16), (64, 32)])
def test_chunked_prefill_is_byte_identical_to_sequential(tmp_path, L, P):
    """The whole point: L/P chunked passes == L sequential decode-shaped passes,
    for ANY prompt length L."""
    payload = _build_payload(tmp_path)
    prompt = _prompt(L)

    seq = build_stage3_tiny_decoder_bundle(payload, smoke_decode_steps=SMOKE, batch=1)
    rs = HostRunner(seq.build.bundle, logits_dtype=np.float16)
    c0 = rs.simulator.state.cycle_count
    logits_seq = rs.run_prefill([prompt[0]])
    for i in range(1, L):
        logits_seq = rs.run_decode_step(prompt[i], i)
    cyc_seq = rs.simulator.state.cycle_count - c0

    dense = build_stage3_tiny_decoder_bundle(
        payload, smoke_decode_steps=SMOKE, batch=1, prefill_tokens=P)
    rd = HostRunner(dense.build.bundle, logits_dtype=np.float16)
    c0 = rd.simulator.state.cycle_count
    for c in range(0, L, P):
        # The chunk stores one logits row per position now (spec-dec's verify
        # primitive); the LAST row is the chunk's next-token distribution, which
        # is what the sequential path's final decode step produces.
        logits_dense = rd.run_prefill_chunk_rows(prompt[c:c + P], c)[-1]
    cyc_dense = rd.simulator.state.cycle_count - c0

    assert np.array_equal(np.asarray(logits_seq)[:VOCAB],
                          np.asarray(logits_dense)[:VOCAB]), \
        "chunked prefill logits differ from the sequential path"

    # The KV cache the dense pass wrote must let the decode CONTINUE correctly:
    # generate a few tokens from each and require the same sequence.
    def _gen(runner, logits, n=3):
        out, tok = [], int(np.argmax(np.asarray(logits)[:VOCAB]))
        for g in range(n):
            out.append(tok)
            lg = runner.run_decode_step(tok, L + g)
            tok = int(np.argmax(np.asarray(lg)[:VOCAB]))
        return out

    assert _gen(rs, logits_seq) == _gen(rd, logits_dense), \
        "decode diverges after the chunked prefill (KV cache not written correctly)"

    # TTFT: chunked prefill must be materially cheaper than L sequential passes.
    assert cyc_dense < cyc_seq / 2, f"no TTFT win: {cyc_seq} -> {cyc_dense}"


def _golden_prefill_chunk(payload, prompt):
    """Golden run of one dense prefill chunk: (tiny bundle, flat FP16 logits)."""
    tiny = build_stage3_tiny_decoder_bundle(
        payload, smoke_decode_steps=SMOKE, batch=1, prefill_tokens=len(prompt))
    runner = HostRunner(tiny.build.bundle, logits_dtype=np.float16)
    return tiny, runner.run_prefill_chunk(prompt, 0)


@pytest.mark.rtl
@pytest.mark.parametrize("weight_scale", [
    pytest.param(0.0, id="zero_weights"), pytest.param(0.2, id="nonzero_weights")])
def test_multi_token_prefill_rtl_matches_golden_bytes(tmp_path, weight_scale):
    """Bit-exact contract: mode-1 synth RTL == Python golden on DENSE PREFILL
    program (byte-identical logits region).

    `zero_weights` is the default fixture (all-zero transformer weights).
    `nonzero_weights` runs the same 16-row chunk on seeded `0.2 * randn`
    weights, where row r attends over r+1 real keys and every row's logits
    depend on the weights (checked below against the zero-weight result).

    This tiny finite conformance workload does not establish full-model quality.
    """
    if not RTL_SYNTH_BINARY.exists():
        pytest.skip(f"synth RTL binary not built: {RTL_SYNTH_BINARY}")
    from tools.benchmark_support import check_runner_freshness, decoder_logits_metrics, validate_runner_summary
    check_runner_freshness(Path(__file__).resolve().parents[2], RTL_SYNTH_BINARY)
    P = 16
    zero_payload = _build_payload(tmp_path)
    payload = (zero_payload if weight_scale == 0.0
               else _load_tool()._make_checkpoint_payload(weight_scale=weight_scale))
    prompt = _prompt(P)

    # Python golden: compare the full byte view of the FP16 logits region.
    tiny, golden_fp16 = _golden_prefill_chunk(payload, prompt)
    bundle = tiny.build.bundle
    assert tiny.config.vocab_size == VOCAB
    rows = golden_fp16.reshape(P, -1)[:, :VOCAB]
    assert np.isfinite(rows).all()
    if weight_scale != 0.0:
        # Non-vacuity: every prompt row's logits differ from what the
        # zero-weight fixture gives for the same prompt.
        _, zero_fp16 = _golden_prefill_chunk(zero_payload, prompt)
        zero_rows = zero_fp16.reshape(P, -1)[:, :VOCAB]
        unchanged = [r for r in range(P) if np.array_equal(rows[r], zero_rows[r])]
        assert unchanged == [], f"prompt rows {unchanged} are unaffected by the weights"
    golden = golden_fp16.view(np.uint8)

    # RTL: patch the same sites, extract the standalone PREFILL program, run it
    # on a fresh image and dump the logits region. Symmetric with the golden run.
    patcher = BundlePatcher(bundle)
    patcher._patch_embeddings("prefill", prompt, list(range(P)))
    patcher._patch_kv_bases(0, stream="prefill")
    patcher._patch_attention_context("prefill", 0, P)
    image = bundle.materialize(reset_runtime=False)
    data_base = int(bundle.data_base)
    prefill_only = bytes(image[int(bundle.prefill_instrs_offset):int(bundle.decode_instrs_offset)])
    pb = ProgramBinary(
        instructions=prefill_only, data=bytes(image[data_base:]), entry_point=0,
        insn_count=len(prefill_only) // 8, data_base=data_base,
        input_offset=0, pos_embed_patch_dram_offset=0, pos_embed_cls_dram_offset=0,
        cls_token_dram_offset=0, trace_manifest={}, compiler_manifest={},
    )
    td = tmp_path / "rtl"
    td.mkdir()
    (td / "p.bin").write_bytes(pb.to_bytes())
    off, size = int(bundle.prefill_logits_offset), int(bundle.logits_size)
    argv = [str(RTL_SYNTH_BINARY), "--program", str(td / "p.bin"),
            "--json-out", str(td / "s.json"), "--fast-beats", "--max-cycles", "40000000",
            "--dram-dump-offset", str(off), "--dram-dump-size", str(size),
            "--dram-dump-out", str(td / "dram.bin")]
    cp = subprocess.run(argv, capture_output=True, text=True, timeout=1800)
    assert cp.returncode == 0, cp.stderr[-800:]
    assert (td / "s.json").exists(), f"RTL run failed: {cp.stderr[-800:]}"
    summ = json.loads((td / "s.json").read_text())
    validate_runner_summary(summ)
    raw = (td / "dram.bin").read_bytes()
    assert len(raw) == golden.size == size
    metrics = decoder_logits_metrics(raw, rows=P, vocab_size=int(tiny.config.vocab_size),
                                     row_bytes=int(bundle.logits_row_bytes))
    assert metrics["all_finite"], metrics
    rtl = np.frombuffer(raw, dtype=np.uint8)

    assert np.array_equal(golden, rtl), (
        f"RTL != golden on the chunked prefill: "
        f"{int(np.sum(golden != rtl))}/{golden.shape[0]} bytes differ"
    )
