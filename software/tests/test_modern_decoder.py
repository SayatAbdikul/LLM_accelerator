"""Check compiler data layout, continuation, attention sharing and numerical quality."""
from dataclasses import replace

import numpy as np
import pytest

from taccel.assembler.assembler import ProgramBinary
from taccel.compiler.frontend.modern import load_modern_model, tiny_modern_model
from taccel.compiler.kv_cache import build_kv_cache_layout
from taccel.compiler.modern_decoder import ModernDecoder
from taccel.compiler.options import CompilerOptions
from taccel.golden_model.simulator import Simulator
from taccel.isa.encoding import decode
from taccel.isa.instructions import MatmulInsn, RmsNormInsn, RopeInsn, SwiGluInsn
from taccel.isa.opcodes import Opcode
from taccel.runtime.modern_reference import reference_logits


VECTOR = CompilerOptions(qkt_vector=True)


def execute(program):
    # Decode the serialized binary. Nonzero SRAM makes uninitialized reads visible.
    b = ProgramBinary.from_bytes(program.binary.to_bytes())
    sim = Simulator()
    sim.state.abuf[:] = b"\x35" * len(sim.state.abuf)
    sim.state.wbuf[:] = b"\xa5" * len(sim.state.wbuf)
    sim.state.accum.fill(0x13579)
    sim.load_program(b)
    sim.run()
    assert sim.state.halted
    return program.outputs(bytes(sim.state.dram[b.data_base:b.data_base + len(b.data)]))


def words(program):
    code = program.binary.instructions
    return [decode(code[i:i+8]) for i in range(0, len(code), 8)]


def assert_close_to_float(model, ids, actual):
    dense = reference_logits(model, ids)
    y = actual.astype(np.float32)
    cos = (dense*y).sum(-1) / (np.linalg.norm(dense, axis=-1) * np.linalg.norm(y, axis=-1))
    assert np.all(cos > 0.99)
    assert np.isfinite(y).all()


@pytest.mark.parametrize("family", ["llama", "qwen2"])
def test_grouped_cache_and_token_boundary(family):
    model = tiny_modern_model(family)
    ids = np.random.default_rng(46).integers(0, 256, size=(2, 17))
    decoder = ModernDecoder(model, capacity=17)
    combined = decoder.compile(ids, options=VECTOR)
    logits, final = execute(combined)
    assert combined.vector_ops == 0
    assert_close_to_float(model, ids, logits)
    # Logical position 16 starts a second tile. Padding is per KV stream.
    kv = combined.layout
    assert (kv.n_head, kv.n_streams, kv.max_seq_len, kv.stream_span) == (2, 2, 17, 32*16)
    assert len(final.data) == 2 * 2 * 2 * 2 * 32 * 16
    for entry in kv.entries:
        base = entry.byte_offset
        assert any(final.data[base:base + 17*16])
        assert not any(final.data[base + 17*16:base + entry.span_bytes])

    prefix = decoder.compile(ids[:, :15])
    before, history = execute(prefix)
    assert before.tobytes() == logits[:, :15].tobytes()
    for pos in (15, 16):
        p = decoder.compile(ids[:, pos:pos+1], cache=history, options=VECTOR)
        assert p.vector_ops == 16
        last, history = execute(p)
        assert last.tobytes() == logits[:, pos:pos+1].tobytes()
    assert history == final
    with pytest.raises(ValueError, match="capacity"):
        decoder.compile([[3], [7]], cache=history)


@pytest.mark.parametrize("family", ["llama", "qwen2"])
def test_instruction_coverage_and_independent_streams(family):
    model = tiny_modern_model(family)
    decoder = ModernDecoder(model, capacity=7)
    ids = [[5, 8], [49, 88]]
    p = decoder.compile(ids)
    logits, cache = execute(p)
    for i, row in enumerate(ids):
        one, indiv = execute(decoder.compile([row]))
        assert logits[i].tobytes() == one.tobytes()
        assert np.frombuffer(cache.data, "u1").reshape(-1, 2, 256)[:, i].tobytes() == indiv.data
    batch = decoder.compile([[90], [52]], cache=cache, options=VECTOR)
    insns = words(batch)
    assert sum(isinstance(x, RmsNormInsn) for x in insns) == 2*(2*2 + 1)
    assert sum(isinstance(x, RopeInsn) for x in insns) == 2*2*(4 + 2)
    assert sum(isinstance(x, SwiGluInsn) for x in insns) == 2*2
    assert sum(isinstance(x, MatmulInsn) and x.vector for x in insns) == 2*2*4
    assert sum(x.opcode == Opcode.STORE for x in insns) == 2*(2*2*2 + 1)
    # Alter only future positions. The softmax must mask them, even when
    # stale bytes are nonzero in both the key and the value tiles.
    future = bytearray(cache.data)
    for entry in p.layout.entries:
        start = entry.byte_offset + 3*16
        future[start:start + 13*16] = b"\x7f" * (13*16)
    noisy = decoder.compile([[90], [52]], cache=replace(cache, data=bytes(future)), options=VECTOR)
    expected = execute(batch)[0].tobytes()
    assert execute(noisy)[0].tobytes() == expected
    empty = decoder.compile([[90], [52]], cache=replace(cache, data=bytes(len(future))))
    assert execute(empty)[0].tobytes() != expected


@pytest.mark.parametrize("case", ["width", "logits", "pages"])
def test_other_shapes_and_relocation(case):
    model = tiny_modern_model("llama")
    c = model.config
    if case == "width":
        c = replace(c, n_head=2, n_kv_head=1, d_head=48, d_model=96)
    else:
        c = replace(c, vocab_size=259 if case == "logits" else 8193)
    rng = np.random.default_rng(35)
    weights = {}
    # Build a fresh checkpoint independently of the emitter's tile sizes.
    for name, value in model.weights.items():
        if value.ndim == 1:
            weights[name] = np.ones(c.d_model, np.float32)
            continue
        shape = (c.d_model, c.d_model)
        if name in ("model.embed_tokens.weight", "lm_head.weight"):
            shape = (c.vocab_size, c.d_model)
        elif name.endswith(("k_proj.weight", "v_proj.weight")):
            shape = (c.n_kv_head * c.d_head, c.d_model)
        elif name.endswith(("gate_proj.weight", "up_proj.weight")):
            shape = (c.mlp_dim, c.d_model)
        elif name.endswith("down_proj.weight"):
            shape = (c.d_model, c.mlp_dim)
        weights[name] = rng.normal(0, 0.03, shape).astype(np.float32)
    model = load_modern_model(c, weights)
    decoder = ModernDecoder(model, capacity=3)
    ids = [[0, c.vocab_size - 1, 1]]
    full = decoder.compile(ids)
    y, kv = execute(full)
    assert_close_to_float(model, ids, y)
    assert y.shape == (1, 3, c.vocab_size)
    if case == "pages":
        assert len(full.binary.data) > (1 << 20)
    pre = execute(decoder.compile([[0, c.vocab_size - 1]]))[1]
    p = decoder.compile([[1]], cache=pre, options=VECTOR)
    assert p.vector_ops == (0 if case == "width" else 8)
    last, history = execute(p)
    assert y[:, -1:].tobytes() == last.tobytes() and kv == history


def test_history_is_bound_to_model_geometry_and_scale():
    model = tiny_modern_model("qwen2")
    d = ModernDecoder(model, capacity=6)
    _, cache = execute(d.compile([[1, 2]]))
    for decoder in (ModernDecoder(tiny_modern_model("qwen2", seed=7), capacity=6),
                    ModernDecoder(model, capacity=7),
                    ModernDecoder(model, capacity=6, kv_scale=1/32)):
        with pytest.raises(ValueError, match="History"):
            decoder.compile([[0]], cache=cache)
    with pytest.raises(ValueError, match="History"):
        d.compile([[0], [1]], cache=cache)
    with pytest.raises(ValueError, match="History"):
        d.compile([[0]], cache=replace(cache, data=cache.data[:-1]))
    for ids in ([], [1], [[]], [[-1]], [[256]], [[1.0]], [[True]]):
        with pytest.raises(ValueError, match="token"):
            d.compile(ids)


def test_kv_banks_count_physical_heads_only():
    c = replace(tiny_modern_model("llama").config, n_layer=3, max_seq_len=960,
                d_head=64, d_model=256)
    layout = build_kv_cache_layout(c, n_streams=16, pad_streams=True)
    assert len(layout.entries) == 3*2*2*16 and len(layout.banks) > 1
    for i, e in enumerate(layout.entries):
        assert layout.bank_symbols[e.base_symbol] + e.dram_off_units*16 == i * 960 * 64


def test_runtime_rejects_corrupt_store_ranges():
    d = ModernDecoder(tiny_modern_model("llama"))
    p = d.compile([[5]])
    for offset, error in [(0, "Read-only"), (p.cache_offset + 16, "cache write")]:
        corrupted = bytearray(p.binary.data)
        corrupted[offset] ^= 1
        with pytest.raises(ValueError, match=error):
            p.outputs(bytes(corrupted))
    with pytest.raises(ValueError, match="Incomplete"):
        p.outputs(p.binary.data[:-1])
