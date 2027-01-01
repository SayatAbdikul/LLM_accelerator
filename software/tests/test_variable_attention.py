"""Decode at tile boundaries with a fixed KV layout and one reusable program."""
from collections import Counter

import numpy as np
import pytest

from taccel.compiler.emit import kv as kv_emitter
from taccel.compiler.options import CompilerOptions
from taccel.golden_model.simulator import Simulator
from taccel.isa.encoding import decode
from taccel.isa.instructions import ConfigTileInsn, MatmulInsn
from taccel.runtime.host_runner import BundlePatcher, HostRunner
from taccel.runtime.tiny_fixture import build_stage3_tiny_decoder_bundle
from tools.optimization_matrix import Step, build_program, inspect_output
from tools.train_tiny_fixture import _make_checkpoint_payload


CAPACITY = 33  # The last tile contains only one allocated key.


@pytest.fixture(scope="module", params=[(1, False), (16, False), (32, False), (16, True)],
                ids=["per_head", "packed16", "packed32", "prefetch16"])
def decoders(request):
    batch, prefetch = request.param
    payload = _make_checkpoint_payload(n_layer=1, n_head=4, d_model=64,
                                       block_size=CAPACITY, weight_scale=.08)
    pair = tuple(build_stage3_tiny_decoder_bundle(
        payload, batch=batch, smoke_decode_steps=CAPACITY - 1, calibration_scales={},
        compiler_options=CompilerOptions(qkt_vector=True, variable_attention=variable,
                                         key_prefetch=prefetch),
    ) for variable in (False, True))
    if prefetch:
        for tiny in pair:
            events = tiny.build.decode_codegen.optimization_events
            assert sum(e["prefetched_heads"] for e in events if e["kind"] == "key_prefetch") == 3 * batch
    return pair


def _vector_tiles(program):
    """Read the actual tile widths from the serialized runtime stream."""
    tiles = []
    config = None
    for pc in range(0, len(program.instructions), 8):
        op = decode(program.instructions[pc:pc + 8])
        if isinstance(op, ConfigTileInsn):
            config = op
        elif isinstance(op, MatmulInsn) and op.vector:
            assert config is not None and config.m_exact == 1
            tiles.append(config.N + 1)
    return tiles


def test_repatch_across_tile_boundaries(decoders):
    fixed, variable = decoders
    batch = fixed.n_streams
    assert fixed.build.kv_layout == variable.build.kv_layout
    assert fixed.build.kv_layout.max_seq_len == CAPACITY
    prefill = Step("start", "prefill", 0, batch, True)
    baseline, _ = build_program(fixed, prefill)
    candidate, _ = build_program(variable, prefill)
    assert candidate.to_bytes() == baseline.to_bytes()

    # Reuse both bundles. The patch must recover the full dimensions after
    # running with fewer keys, including the final partial tile.
    for live in (1, 15, 16, 17, 31, 32, 33, 16, 33):
        step = Step("decode", "decode", live - 1, batch, True)
        baseline, layout = build_program(fixed, step)
        candidate, new_layout = build_program(variable, step)
        assert layout == new_layout
        assert baseline.data == candidate.data
        assert _vector_tiles(baseline) == [3] * (4 * batch)
        assert _vector_tiles(candidate) == [(live + 15) // 16] * (4 * batch)
        if live == 17:
            # Inspect the encoded stream. The AV reduction and both cache
            # transfers must shrink, including prefetched values.
            fields = Counter()
            for site in variable.build.bundle.attention_sites:
                offset = site.pc * 8
                insn = decode(candidate.instructions[offset:offset + 8])
                fields[site.field, getattr(insn, site.field)] += 1
            heads = 4 * batch
            assert fields == {("K", 1): heads, ("N", 1): (2 if batch == 1 else 3) * heads,
                              ("xfer_len", 32): 2 * heads, ("xfer_len", 4): heads}
        if live == CAPACITY:
            assert baseline.to_bytes() == candidate.to_bytes()


def test_reset_then_repeat_short_window(decoders):
    _, variable = decoders
    step = Step("decode", "decode", 2, variable.n_streams, True)
    before, _ = build_program(variable, step)
    variable.build.bundle.reset_runtime_images()
    after, _ = build_program(variable, step)
    assert _vector_tiles(after) == [1] * (4 * variable.n_streams)
    assert before.to_bytes() == after.to_bytes()


def test_missing_direct_key_load_keeps_whole_schedule_fixed(monkeypatch):
    # Force one array head alongside three otherwise eligible vector heads.
    direct = kv_emitter.direct_vector_key

    def skip_first(cg, node, consumer):
        return node.attrs["head"] != 0 and direct(cg, node, consumer)

    monkeypatch.setattr(kv_emitter, "direct_vector_key", skip_first)
    payload = _make_checkpoint_payload(n_layer=1, n_head=4, d_model=64, block_size=CAPACITY)
    tiny = build_stage3_tiny_decoder_bundle(
        payload, smoke_decode_steps=CAPACITY - 1, calibration_scales={},
        compiler_options=CompilerOptions(qkt_vector=True, variable_attention=True),
    )
    event = tiny.build.decode_codegen.optimization_events[-1]
    assert event["kind"] == "variable_attention" and not event["enabled"]
    program, _ = build_program(tiny, Step("decode", "decode", 1, 1, True))
    assert _vector_tiles(program) == [3] * 3


def test_decode_rejects_keys_in_padding(decoders):
    _, variable = decoders
    # The final 16-key tile has room for 48 keys but only 33 are allocated.
    patcher = BundlePatcher(variable.build.bundle)
    with pytest.raises(ValueError):
        patcher._patch_decode_attention_context(CAPACITY)


def test_host_continues_across_a_tile_boundary(decoders):
    def sequence(tiny):
        bundle = tiny.build.bundle
        host = HostRunner(bundle, logits_dtype=np.float16)
        outputs = []
        for pos in range(18):
            tokens = [(pos + 7 * i) % tiny.config.vocab_size for i in range(tiny.n_streams)]
            row = host.run_prefill(tokens) if pos == 0 else host.run_decode_step_batch(tokens, pos)
            outputs.append(row.tobytes())
        base = bundle.kv_cache_base
        return outputs, bytes(host.simulator.state.dram[base:base + bundle.kv_cache_size_bytes])

    fixed, variable = decoders
    assert sequence(variable) == sequence(fixed)


def _execute(tiny, live, cache, *, poison=False):
    step = Step("decode", "decode", live - 1, tiny.n_streams, True)
    program, layout = build_program(tiny, step, cache)
    sim = Simulator()
    sim.load_program(program)
    if poison:
        sim.state.abuf[:] = b"\x35" * len(sim.state.abuf)
        sim.state.wbuf[:] = b"\x5a" * len(sim.state.wbuf)
        sim.state.accum.fill(0x13579)
    sim.run()
    assert sim.state.halted
    start = layout["data_base"]
    raw = bytes(sim.state.dram[start:start + layout["data_bytes"]])
    metrics, kv = inspect_output(raw, layout, tiny.build.bundle.shared_data)
    return metrics["logits"]["sha256"], kv


def test_masked_keys_and_unwritten_scratch_do_not_affect_decode(decoders):
    fixed, variable = decoders
    layout = fixed.build.kv_layout
    # Give every head and stream independent nonzero history. Unwritten
    # positions also contain data, as they can after a speculative rollback.
    rng = np.random.default_rng(143)
    cache = rng.integers(-24, 25, layout.kv_cache_size, dtype=np.int8).tobytes()

    def rows(kv):
        return np.frombuffer(kv, dtype=np.int8).reshape(-1, CAPACITY, layout.d_head)

    for live in (15, 16, 17, 31, 32, 33):
        logits, expected = _execute(fixed, live, cache)
        assert _execute(variable, live, cache, poison=True) == (logits, expected)
        before, after = rows(cache), rows(expected)
        np.testing.assert_array_equal(after[:, :live - 1], before[:, :live - 1])
        np.testing.assert_array_equal(after[:, live:], before[:, live:])
        assert np.any(after[:, live - 1] != before[:, live - 1])
        if live == 17:
            # Change both the masked part of the active tile and the unused
            # final tile. Neither may contribute to attention.
            clean = before.copy()
            clean[:, live:] = 0
            clean_logits, clean_kv = _execute(variable, live, clean.tobytes())
            assert clean_logits == logits
            np.testing.assert_array_equal(rows(clean_kv)[:, :live], after[:, :live])
        cache = expected
